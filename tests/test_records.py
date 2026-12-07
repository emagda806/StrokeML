"""Zapis ocen: paczka FHIR i niezmienność rekordów w bazie.

Testy bazy łączą się z kontenerem PostgreSQL (docker compose w app/, port 5433) i są pomijane, gdy baza nie działa.
Każdy test bazy działa w transakcji wycofywanej na końcu, więc nie zostawia rekordów.

FHIR (Fast Healthcare Interoperability Resources) to standard wymiany danych medycznych. Testy sprawdzają, że ocena
eksportowana jest jako paczka zasobów z kodami LOINC, SNOMED CT i ICD-10, którą system szpitalny może odczytać.
Testy bazy sprawdzają, że zapisanej oceny nie da się zmienić ani usunąć, a poprawka i anulowanie zostawiają ślad.
"""

import os
from datetime import datetime, timezone

import pytest

from app.backend import fhir
from app.backend.form import PatientForm
from strokeml.predict import StrokeModel

# Przykładowy pacjent z formularza, ten sam co przycisk „Wczytaj przykładowego pacjenta” w aplikacji.
EXAMPLE = {"gender": "Male", "age": 67, "hypertension": False, "heart_disease": True,
           "smoking_status": "formerly smoked", "glucose": 229, "glucose_unit": "mg/dL",
           "bmi_mode": "measured", "height_cm": 175, "weight_kg": 112}


@pytest.fixture(scope="module")
def record():
    # Rekord oceny w takiej postaci, w jakiej zwraca go baza: dane wpisane, dane modelu i wynik z wyjaśnieniem SHAP.
    form = PatientForm(**EXAMPLE)
    patient = form.to_model_input()
    return {"id": "00000000-0000-4000-8000-000000000001", "created_at": datetime(2026, 12, 4, 10, 0, tzinfo=timezone.utc),
            "status": "final", "supersedes_id": None, "patient_ref": "P-0423",
            "model_version": "XGBoost | test", "app_version": "0.1.0",
            "inputs": {"entered": form.model_dump(), "patient": patient}, "outputs": StrokeModel().assess(patient)}


def by_type(bundle, rtype):
    # Zasoby jednego typu z paczki, np. wszystkie obserwacje (Observation).
    return [e["resource"] for e in bundle["entry"] if e["resource"]["resourceType"] == rtype]


def test_bundle_is_transaction_with_expected_resources(record):
    # Paczka typu transaction: system odbierający zapisuje wszystkie zasoby naraz albo żadnego.
    # Zawiera pacjenta, ocenę ryzyka i dwie choroby (nadciśnienie i chorobę serca).
    b = fhir.bundle(record)
    assert b["resourceType"] == "Bundle" and b["type"] == "transaction"
    assert all(e["request"]["method"] == "POST" and e["fullUrl"].startswith("urn:uuid:") for e in b["entry"])
    assert len(by_type(b, "Patient")) == 1 and len(by_type(b, "RiskAssessment")) == 1
    assert len(by_type(b, "Condition")) == 2


def test_observations_use_loinc_codes_and_converted_values(record):
    # Każdy pomiar ma kod LOINC, np. 39156-5 to BMI, a 1558-6 to glukoza na czczo. Wartości są w jednostkach modelu.
    obs = {o["code"]["coding"][0]["code"]: o for o in by_type(fhir.bundle(record), "Observation")}
    assert set(obs) == {"30525-0", "8302-2", "29463-7", "39156-5", "1558-6", "72166-2"}
    assert obs["1558-6"]["valueQuantity"]["value"] == 229 and obs["1558-6"]["valueQuantity"]["code"] == "mg/dL"
    assert obs["39156-5"]["valueQuantity"]["value"] == pytest.approx(112 / 1.75**2, abs=0.05)
    assert obs["72166-2"]["valueCodeableConcept"]["coding"][0]["code"] == "8517006"   # były palacz


def test_conditions_present_and_absent(record):
    # Brak choroby też jest zapisany („refuted”). Brak zapisu nie znaczyłby, że lekarz o chorobę zapytał.
    cond = {c["code"]["coding"][0]["code"]: c["verificationStatus"]["coding"][0]["code"]
            for c in by_type(fhir.bundle(record), "Condition")}
    assert cond == {"I10": "refuted", "I51.9": "confirmed"}


def test_risk_assessment_points_to_all_inputs(record):
    # Ocena ryzyka wskazuje wszystkie dane, na których się opiera, i pacjenta, którego dotyczy.
    b = fhir.bundle(record)
    risk = by_type(b, "RiskAssessment")[0]
    urls = {e["fullUrl"] for e in b["entry"] if e["resource"]["resourceType"] in ("Observation", "Condition")}
    assert {r["reference"] for r in risk["basis"]} == urls
    patient_url = next(e["fullUrl"] for e in b["entry"] if e["resource"]["resourceType"] == "Patient")
    assert risk["subject"]["reference"] == patient_url
    assert risk["status"] == "final"
    assert risk["prediction"][0]["probabilityDecimal"] == round(record["outputs"]["probability"], 4)
    assert risk["identifier"][0]["value"] == record["id"]


def test_patient_without_ref_has_no_identifier(record):
    # Bez identyfikatora pacjent nie dostaje pustego pola identyfikatora.
    patient = by_type(fhir.bundle({**record, "patient_ref": None}), "Patient")[0]
    assert "identifier" not in patient and patient["gender"] == "male"


# ---------------- baza ----------------

@pytest.fixture
def conn():
    # Połączenie z bazą z kontenera. Gdy baza nie działa, testy bazy są pomijane zamiast kończyć się błędem.
    global psycopg, Jsonb
    psycopg = pytest.importorskip("psycopg")
    from psycopg.types.json import Jsonb
    try:
        c = psycopg.connect(host="localhost", port=os.environ.get("DB_PORT", "5433"),
                            user="strokeml", password="strokeml", dbname="strokeml", connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("baza danych nie działa (cd app && docker compose up -d db)")
    yield c
    c.rollback()
    c.close()


def insert(conn, status="final", supersedes=None):
    return conn.execute(
        """INSERT INTO assessments (status, supersedes_id, model_version, app_version, inputs, outputs)
           VALUES (%s, %s, 'test', 'test', %s, %s) RETURNING id""",
        (status, supersedes, Jsonb({}), Jsonb({}))).fetchone()[0]


def expect_db_error(conn, sql, params=()):
    # Zapytanie musi zostać odrzucone przez bazę. Osobna transakcja sprawia, że po błędzie test może działać dalej.
    with pytest.raises(psycopg.errors.Error):
        with conn.transaction():
            conn.execute(sql, params)


def test_records_cannot_be_edited_or_deleted(conn):
    # Zapisanej oceny nie da się zmienić ani usunąć. Pilnuje tego wyzwalacz w bazie, a nie tylko aplikacja.
    rid = insert(conn)
    expect_db_error(conn, "UPDATE assessments SET outputs = '{\"probability\": 0.5}' WHERE id = %s", (rid,))
    expect_db_error(conn, "UPDATE assessments SET patient_ref = 'X' WHERE id = %s", (rid,))
    expect_db_error(conn, "DELETE FROM assessments WHERE id = %s", (rid,))


def test_only_status_change_to_entered_in_error(conn):
    # Jedyna dozwolona zmiana to anulowanie z podaniem powodu. Anulowanej oceny nie da się przywrócić.
    rid = insert(conn)
    expect_db_error(conn, "UPDATE assessments SET status = 'amended' WHERE id = %s", (rid,))
    expect_db_error(conn, "UPDATE assessments SET status = 'entered-in-error' WHERE id = %s", (rid,))  # bez powodu
    conn.execute("UPDATE assessments SET status = 'entered-in-error', status_reason = 'pomyłka' WHERE id = %s", (rid,))
    expect_db_error(conn, "UPDATE assessments SET status = 'final' WHERE id = %s", (rid,))


def test_correction_rules(conn):
    # Poprawka musi wskazywać ocenę, którą poprawia, a jedna ocena może mieć najwyżej jedną poprawkę.
    rid = insert(conn)
    expect_db_error(conn, "INSERT INTO assessments (status, model_version, app_version, inputs, outputs) "
                          "VALUES ('amended', 't', 't', '{}', '{}')")          # poprawka bez poprzednika
    insert(conn, "amended", rid)
    expect_db_error(conn, "INSERT INTO assessments (status, supersedes_id, model_version, app_version, inputs, outputs) "
                          "VALUES ('amended', %s, 't', 't', '{}', '{}')", (rid,))  # druga poprawka tej samej oceny


def test_cancelled_bundle_has_status_and_reason(record):
    # Anulowana ocena w eksporcie FHIR ma status entered-in-error i powód anulowania.
    risk = by_type(fhir.bundle({**record, "status": "entered-in-error", "status_reason": "Ocena zapisana przez pomyłkę"}),
                   "RiskAssessment")[0]
    assert risk["status"] == "entered-in-error"
    assert any("Ocena zapisana przez pomyłkę" in n["text"] for n in risk["note"])
