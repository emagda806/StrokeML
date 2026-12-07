"""Zapytania do bazy danych PostgreSQL.

Tabelę tworzy kontener bazy przy pierwszym uruchomieniu (skrypt w app/db/init). Zapisane oceny
traktowane są jak dokumentacja medyczna, dlatego obowiązują następujące zasady, wymuszane
także przez wyzwalacz w bazie:
- zapisanej oceny nie można edytować ani usunąć,
- anulowanie zmienia tylko status na 'entered-in-error' i zapisuje powód,
- poprawka jest nowym rekordem ze statusem 'amended', który wskazuje poprzednią ocenę (supersedes_id).
Nazwy statusów pochodzą ze standardu FHIR.
"""

import logging
import os
import time

# psycopg to biblioteka do łączenia się z PostgreSQL z poziomu Pythona.
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

log = logging.getLogger("strokeml.db")


def connect():
    """Nowe połączenie z bazą.

    Dane połączenia pochodzą ze zmiennych środowiskowych ustawianych w docker-compose.yml.
    Wartości domyślne pozwalają uruchomić aplikację lokalnie bez dodatkowej konfiguracji.
    dict_row zwraca wiersze jako słowniki (kolumna: wartość), a autocommit zapisuje każde
    polecenie od razu, bez osobnego zatwierdzania.
    """
    return psycopg.connect(
        host=os.environ.get("DB_HOST", "localhost"),
        port=os.environ.get("DB_PORT", "5432"),
        user=os.environ.get("DB_USER", "strokeml"),
        password=os.environ.get("DB_PASSWORD", "strokeml"),
        dbname=os.environ.get("DB_NAME", "strokeml"),
        row_factory=dict_row,
        autocommit=True,
        connect_timeout=5,
    )


def wait_for_db(timeout: int = 60):
    """Czeka, aż baza będzie gotowa.

    Oba kontenery startują jednocześnie, a baza potrzebuje kilku sekund na uruchomienie.
    Funkcja co 2 sekundy próbuje odczytać tabelę ocen. Po upływie limitu czasu zgłasza błąd.
    """
    deadline = time.time() + timeout
    while True:
        try:
            with connect() as conn:
                conn.execute("SELECT 1 FROM assessments LIMIT 1")
            return
        except psycopg.Error as e:
            if time.time() > deadline:
                raise RuntimeError("Nie udało się połączyć z bazą danych") from e
            log.info("Czekam na bazę danych...")
            time.sleep(2)


# Wspólna część zapytań o pojedynczą ocenę. Podzapytanie superseded_by wyszukuje ocenę, która
# poprawia daną ocenę (jeśli taka istnieje). Zapis ::text zamienia identyfikator UUID na tekst.
_SELECT = """SELECT a.id::text, a.created_at, a.status, a.supersedes_id::text, a.patient_ref,
                    a.model_version, a.app_version, a.inputs, a.outputs, a.status_reason,
                    (SELECT b.id::text FROM assessments b WHERE b.supersedes_id = a.id) AS superseded_by
             FROM assessments a"""


def save_assessment(patient_ref: str | None, inputs: dict, outputs: dict, versions: dict,
                    supersedes_id: str | None = None) -> dict:
    """Zapisuje nową ocenę i zwraca ją w postaci zapisanej w bazie.

    Dane wejściowe i wyniki zapisywane są w formacie JSON (Jsonb), ponieważ mają zagnieżdżoną
    strukturę, np. listę wkładów cech. Wersje modelu i aplikacji pozwalają później ustalić,
    którym modelem policzono wynik. Transakcja (conn.transaction) sprawia, że sprawdzenie
    poprawianej oceny i zapis nowej wykonują się w całości albo wcale.
    """
    with connect() as conn, conn.transaction():
        # Poprawić można tylko ocenę ważną i jeszcze niepoprawioną.
        if supersedes_id:
            parent = conn.execute(_SELECT + " WHERE a.id = %s", (supersedes_id,)).fetchone()
            if not parent:
                raise LookupError("Nie znaleziono oceny do poprawienia")
            if parent["status"] == "entered-in-error" or parent["superseded_by"]:
                raise ValueError("Tej oceny nie można już poprawić – jest anulowana albo została poprawiona.")
        # Znaki %s to miejsca na wartości. Biblioteka wstawia je bezpiecznie, co chroni przed
        # wstrzyknięciem kodu SQL (ang. SQL injection). RETURNING id zwraca identyfikator nowej oceny.
        new_id = conn.execute(
            """INSERT INTO assessments (status, supersedes_id, patient_ref, model_version, app_version, inputs, outputs)
               VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            ("amended" if supersedes_id else "final", supersedes_id, patient_ref, versions["model"], versions["app"],
             Jsonb(inputs), Jsonb(outputs))).fetchone()["id"]
        return conn.execute(_SELECT + " WHERE a.id = %s", (new_id,)).fetchone()


def list_assessments(limit: int = 100) -> list[dict]:
    """Lista ostatnich ocen do tabeli historii, od najnowszej.

    Z danych JSON pobierane są tylko pola potrzebne w tabeli. Operator -> zwraca fragment JSON,
    a ->> wartość jako tekst, którą ::float lub ::bool zamienia na liczbę lub wartość logiczną.
    Najważniejszy czynnik to pierwszy element listy wkładów (contributions), posortowanej według wpływu.
    """
    with connect() as conn:
        return conn.execute(
            """SELECT a.id::text, a.created_at, a.status, a.status_reason, a.patient_ref,
                      a.inputs->'model_input'->>'gender' AS gender, (a.inputs->'model_input'->>'age')::float AS age,
                      (a.outputs->>'probability')::float AS probability, (a.outputs->>'high_risk')::bool AS high_risk,
                      a.outputs->'contributions'->0->>'label' AS top_factor,
                      a.outputs->'contributions'->0->>'value' AS top_factor_value,
                      EXISTS (SELECT 1 FROM assessments b WHERE b.supersedes_id = a.id) AS superseded
               FROM assessments a ORDER BY a.created_at DESC LIMIT %s""", (limit,)).fetchall()


def get_assessment(assessment_id: str) -> dict | None:
    """Jedna ocena według identyfikatora albo None, gdy jej nie ma."""
    with connect() as conn:
        return conn.execute(_SELECT + " WHERE a.id = %s", (assessment_id,)).fetchone()


def cancel_assessment(assessment_id: str, reason: str) -> bool:
    """Anulowanie oceny: status 'entered-in-error' i powód.

    Zwraca False, gdy ocena była już anulowana. Warunek status <> 'entered-in-error'
    sprawia, że zapytanie nie zmienia wtedy żadnego wiersza (rowcount wynosi 0).
    """
    with connect() as conn:
        return bool(conn.execute(
            """UPDATE assessments SET status = 'entered-in-error', status_reason = %s
               WHERE id = %s AND status <> 'entered-in-error'""",
            (reason, assessment_id)).rowcount)
