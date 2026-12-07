"""API kalkulatora ryzyka udaru mózgu.

API (ang. Application Programming Interface) to zestaw adresów, pod które przeglądarka wysyła
dane i od których otrzymuje odpowiedzi w formacie JSON. Udostępnia ono ocenę ryzyka pacjenta
z wyjaśnieniem SHAP, historię ocen oraz eksport do standardu FHIR. Ten sam serwer udostępnia
też pliki interfejsu (HTML, CSS i JavaScript).

Kalkulator ma być częścią systemu szpitalnego. Logowanie, uprawnienia i rejestr dostępu
zapewnia system nadrzędny, dlatego nie zostały tu zaimplementowane.
"""

import hashlib
import logging
import uuid
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# FastAPI to biblioteka do budowy API w Pythonie. Sama sprawdza dane wejściowe na podstawie
# klas pydantic i zamienia odpowiedzi na JSON.
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from strokeml import config
from strokeml.predict import StrokeModel

from . import db, fhir
from .form import MODEL_KEYS, PatientForm, form_config

logging.basicConfig(level=logging.INFO)
# Folder z plikami interfejsu (app/frontend).
FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
# Wczytany model i wersje, wspólne dla wszystkich zapytań. Model jest wczytywany raz, przy starcie serwera.
state: dict = {}


def model_version(model: StrokeModel) -> str:
    """Opis wersji modelu: nazwa, data treningu i skrót pliku modelu.

    Skrót SHA-256 zmienia się przy każdej zmianie pliku, dlatego jednoznacznie wskazuje model,
    którym policzono zapisaną ocenę.
    """
    digest = hashlib.sha256(Path(config.MODEL_PATH).read_bytes()).hexdigest()[:12]
    return f"{model.name} | trening {model.card.get('trained_at', '?')} | sha256:{digest}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Czynności wykonywane przy starcie serwera: wczytanie modelu, ustalenie wersji i oczekiwanie na bazę.

    Kod przed yield wykonuje się przy starcie, a po yield przy zatrzymaniu serwera.
    """
    model = StrokeModel()
    # Wersja aplikacji pochodzi z pliku pyproject.toml. Gdy pakiet nie jest zainstalowany, przyjmuje wartość "dev".
    try:
        app_version = version("strokeml")
    except PackageNotFoundError:
        app_version = "dev"
    state.update(model=model, versions={"model": model_version(model), "app": app_version})
    db.wait_for_db()
    yield


app = FastAPI(title="Kalkulator ryzyka udaru mózgu", lifespan=lifespan)


@app.middleware("http")
async def no_stale_frontend(request: Request, call_next):
    """Wyłączenie przechowywania nieaktualnych plików interfejsu w przeglądarce.

    Funkcja pośrednicząca (ang. middleware) działa przy każdym zapytaniu. Nagłówek no-cache sprawia,
    że przeglądarka przy każdym wczytaniu sprawdza, czy plik się zmienił. Bez tego po aktualizacji
    mogłaby połączyć nowy plik HTML ze starym app.js lub styles.css. Czcionki się nie zmieniają,
    dlatego zostały pominięte.
    """
    response = await call_next(request)
    if not request.url.path.startswith("/api/") and not request.url.path.startswith("/fonts/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


# Klasy pydantic opisują dane, które przeglądarka wysyła do API. Field ustala dodatkowe warunki, np. długość tekstu.
class CancelRequest(BaseModel):
    # Powód anulowania, np. „ocena zapisana dla niewłaściwego pacjenta”.
    reason: str = Field(min_length=1, max_length=200)


class AssessmentRequest(BaseModel):
    # Pseudonim pacjenta jest opcjonalny.
    patient_ref: str | None = Field(default=None, max_length=100)
    patient: PatientForm
    # Identyfikator poprawianej oceny. Poprawka jest zapisywana jako nowy rekord ze statusem 'amended'.
    supersedes_id: str | None = None


def view(record: dict) -> dict:
    """Ocena z bazy w postaci potrzebnej interfejsowi.

    Dane i wynik są pokazywane dokładnie tak, jak zostały zapisane, a nie liczone od nowa.
    Gdyby model się zmienił, historia nadal pokazywałaby wynik, który widział lekarz.
    """
    return {"id": record["id"], "created_at": record["created_at"], "status": record["status"],
            "status_reason": record["status_reason"],
            "supersedes_id": record["supersedes_id"], "superseded_by": record["superseded_by"],
            "patient_ref": record["patient_ref"], "model_version": record["model_version"],
            "app_version": record["app_version"], "patient": record["inputs"]["patient"],
            "result": record["outputs"]}


# Dekorator @app.get lub @app.post przypisuje funkcję do adresu i metody HTTP.
# GET służy do odczytu danych, a POST do wysyłania danych.

@app.get("/api/health")
def health():
    """Sprawdzenie, czy serwer działa, oraz wersje modelu i aplikacji."""
    return {"status": "ok", **state["versions"]}


@app.get("/api/form-config")
def get_form_config():
    """Granice wartości dla formularza: twarde granice i zakres danych treningowych."""
    return {**form_config(state["model"].card.get("feature_ranges", {})), "versions": state["versions"]}


@app.post("/api/predict")
def predict(form: PatientForm):
    """Wynik bez zapisu w bazie, wyświetlany na bieżąco podczas wypełniania formularza."""
    patient = form.to_model_input()
    return {"patient": patient, "result": state["model"].assess(patient)}


@app.post("/api/assessments")
def create_assessment(req: AssessmentRequest):
    """Zapis oceny w bazie.

    Zapisywane są dane w trzech postaciach: tak, jak wpisał je lekarz (z jednostkami i sposobem
    podania BMI), tak, jak otrzymał je model, oraz w postaci potrzebnej do odtworzenia formularza.
    Zapisywany jest też pełny wynik i wersje modelu oraz aplikacji.
    """
    patient = req.patient.to_model_input()
    result = state["model"].assess(patient)
    inputs = {"entered": req.patient.model_dump(),
              "model_input": {k: patient[k] for k in MODEL_KEYS},
              "patient": patient}
    # Błędy z bazy zamieniane są na kody HTTP: 404 – nie znaleziono oceny, 409 – konflikt,
    # np. próba poprawienia oceny już anulowanej.
    try:
        record = db.save_assessment(req.patient_ref, inputs, result, state["versions"], req.supersedes_id)
    except LookupError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(409, str(e))
    return view(record)


@app.get("/api/assessments")
def list_assessments(limit: int = 100):
    """Historia ocen. Liczba rekordów jest ograniczona do 500."""
    return db.list_assessments(min(limit, 500))


def _get(assessment_id: str) -> dict:
    """Jedna ocena z bazy albo błąd 404.

    Identyfikator jest najpierw sprawdzany jako UUID, ponieważ baza zgłosiłaby błąd
    dla tekstu w innym formacie.
    """
    try:
        uuid.UUID(assessment_id)
    except ValueError:
        raise HTTPException(404, "Nie znaleziono oceny")
    record = db.get_assessment(assessment_id)
    if record is None:
        raise HTTPException(404, "Nie znaleziono oceny")
    return record


@app.get("/api/assessments/{assessment_id}")
def get_assessment(assessment_id: str):
    """Jedna zapisana ocena. Fragment {assessment_id} w adresie jest przekazywany jako parametr funkcji."""
    return view(_get(assessment_id))


@app.post("/api/assessments/{assessment_id}/cancel")
def cancel_assessment(assessment_id: str, req: CancelRequest):
    """Anulowanie oceny, np. zapisanej dla niewłaściwego pacjenta.

    Rekord pozostaje w bazie i otrzymuje status 'entered-in-error' oraz powód anulowania.
    """
    _get(assessment_id)
    reason = req.reason.strip()
    if not reason:
        raise HTTPException(422, "Podaj powód anulowania")
    if not db.cancel_assessment(assessment_id, reason):
        raise HTTPException(409, "Ocena jest już anulowana")
    return view(_get(assessment_id))


@app.get("/api/assessments/{assessment_id}/fhir")
def export_fhir(assessment_id: str):
    """Ocena jako paczka FHIR R4 (Patient, Observation, Condition i RiskAssessment).

    Nagłówek Content-Disposition sprawia, że przeglądarka zapisuje odpowiedź jako plik.
    """
    return JSONResponse(fhir.bundle(_get(assessment_id)), media_type="application/fhir+json",
                        headers={"Content-Disposition": f'attachment; filename="ocena-{assessment_id}.fhir.json"'})


# Pozostałe adresy obsługują pliki interfejsu. html=True sprawia, że adres / zwraca index.html.
# Ta linia musi być na końcu, ponieważ adres / obejmuje wszystkie adresy niepasujące do API.
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
