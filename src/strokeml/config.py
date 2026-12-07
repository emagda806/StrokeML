"""Stałe projektu: ścieżki, nazwy kolumn i parametry pipeline'u.

Wartości są takie same jak w notatnikach 02_preprocessing i 03_modeling.
Ścieżki można nadpisać zmiennymi środowiskowymi (używa tego obraz Dockera).
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = Path(os.environ.get("STROKEML_DATA", ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"))
MODEL_PATH = Path(os.environ.get("STROKEML_MODEL", ROOT / "models" / "strokeml_model.joblib"))

RANDOM_STATE = 42
TEST_SIZE = 0.2
# BMI poza tym zakresem to najpewniej błąd wpisu (np. 97,6 u 17-latka) -> traktujemy jako brak i uzupełniamy (notatnik 01)
BMI_PLAUSIBLE = (12, 70)
MIN_RECALL = 0.80      # próg decyzyjny dobieramy tak, żeby czułość była co najmniej taka
N_ITER = 25            # liczba kombinacji hiperparametrów w RandomizedSearchCV
CV_FOLDS = 5
# Przy remisie (różnica CV PR AUC mniejsza niż TIE_TOLERANCE) wybieramy XGBoost: wartości SHAP liczone są
# dokładnie i w skali log-odds, więc po kalibracji Platta nadal sumują się do wyniku pacjenta.
PREFERRED_ALGORITHM = "XGBoost"
TIE_TOLERANCE = 0.01

TARGET = "stroke"

NUM_COLS = ["age", "avg_glucose_level", "bmi"]
BIN_COLS = ["hypertension", "heart_disease"]
# zmienne tekstowe z dwiema wartościami -> 1 oznacza podaną wartość
BIN_TEXT_COLS = {"gender": "Male"}
CAT_COLS = ["smoking_status"]
# Usunięte z modelu: model budujemy na danych, które lekarz realnie uzyska w gabinecie (wywiad, pomiary).
# Rodzaj pracy, stan cywilny i miejsce zamieszkania nie są częścią wywiadu klinicznego, a bez nich model
# działa tak samo (porównanie: python -m strokeml.ablation).
DROPPED_COLS = ["id", "work_type", "ever_married", "Residence_type"]

# kolejność kolumn wejściowych modelu (po czyszczeniu, przed kodowaniem)
FEATURE_COLS = [
    "gender", "age", "hypertension", "heart_disease",
    "avg_glucose_level", "bmi", "smoking_status",
]
# Braki danych (notatnik 01): BMI uzupełniamy regresją z pozostałych cech, bez flagi braku - brak BMI w danych
# wiąże się z udarem (test Little'a odrzuca MCAR), a w gabinecie BMI zawsze da się zmierzyć, więc flaga uczyłaby
# model zależności, której w praktyce nie ma. Palenie "Unknown" uzupełniamy: dzieci do 12 lat -> "never smoked",
# pozostali -> losowanie z rozkładu znanych odpowiedzi w tej samej grupie wieku i płci.
SMOKING_UNKNOWN = "Unknown"
CHILD_MAX_AGE = 12
AGE_BANDS = [0, 12, 18, 30, 40, 50, 60, 70, 120]
# wiedza kliniczna wpisana w model (XGBoost): ryzyko nie maleje, gdy rośnie wiek, glukoza lub BMI,
# ani gdy pacjent ma nadciśnienie lub chorobę serca (notatnik 03)
MONOTONE = {"age": 1, "avg_glucose_level": 1, "bmi": 1, "hypertension": 1, "heart_disease": 1}

# dopuszczalne wartości zmiennych kategorycznych (jak w zbiorze danych)
CATEGORIES = {
    "gender": ["Female", "Male"],
    "smoking_status": ["formerly smoked", "never smoked", "smokes"],   # "Unknown" tylko w danych treningowych
}
