"""Zamiana danych z formularza lekarza na dane wejściowe modelu.

Jest to jedyne miejsce, w którym dane wpisane w formularzu są zamieniane na słownik pacjenta
w postaci oczekiwanej przez model (funkcja `strokeml.features.patient_to_frame`). Formularz
pozwala wpisać glukozę w dwóch jednostkach oraz podać BMI na dwa sposoby. Model oczekuje
natomiast zawsze tych samych pól:

    gender            "Female" lub "Male"
    age               wiek w latach
    hypertension      0 lub 1
    heart_disease     0 lub 1
    avg_glucose_level glukoza w mg/dL (jednostka danych treningowych)
    bmi               BMI w kg/m²
    smoking_status    "never smoked", "formerly smoked" lub "smokes"

Status palenia zawsze można ustalić w wywiadzie, dlatego formularz nie ma opcji „brak danych”.
Postać danych wejściowych modelu się nie zmienia. Formularz jedynie ułatwia ich wpisanie.
"""

# Literal ogranicza pole do kilku dozwolonych wartości.
from typing import Literal

# Biblioteka pydantic sprawdza dane przesłane z przeglądarki. Każde pole klasy ma określony typ,
# a nieprawidłowe dane powodują błąd walidacji, który API odsyła do formularza.
from pydantic import BaseModel, Field, model_validator

from strokeml import config

# Przelicznik glukozy: 1 mmol/L odpowiada 18,016 mg/dL.
MGDL_PER_MMOLL = 18.016

# Twarde granice dla wartości niemożliwych fizjologicznie albo wynikających z błędu wpisu.
# Wartość spoza granicy powoduje błąd walidacji i wynik nie jest liczony.
HARD_LIMITS = {
    "age": (0, 120),
    "height_cm": (40, 250),
    "weight_kg": (1, 350),
    # Ten sam zakres co w danych treningowych, w których wartości spoza niego uznano za błędy.
    "bmi": config.BMI_PLAUSIBLE,
    "glucose_mgdl": (20, 600),
}

# Klucze przekazywane do modelu. Ich zgodność z danymi treningowymi sprawdza test tests/test_form_mapping.py.
MODEL_KEYS = ["gender", "age", "hypertension", "heart_disease", "avg_glucose_level", "bmi", "smoking_status"]
# Pola liczbowe, które przeglądarka przesyła jako tekst.
NUMERIC_FIELDS = ("age", "glucose", "height_cm", "weight_kg", "bmi")


def to_number(value) -> float | None:
    """Zamienia tekst z pola formularza na liczbę.

    Akceptowany jest przecinek i kropka jako separator dziesiętny, ponieważ w Polsce zwykle
    używa się przecinka. Spacje są usuwane, a puste pole daje wartość None (brak danych).
    """
    if value is None or isinstance(value, (int, float)):
        return value
    text = str(value).strip().replace(" ", "").replace(",", ".")
    return float(text) if text else None


class PatientForm(BaseModel):
    """Dane pacjenta w postaci, w jakiej wpisał je lekarz."""

    gender: Literal["Female", "Male"]
    age: float
    hypertension: bool
    heart_disease: bool
    smoking_status: Literal["never smoked", "formerly smoked", "smokes"]
    # Zbiór opisuje tę cechę tylko jako średni poziom glukozy we krwi, bez rodzaju pomiaru. Rozkład wartości
    # (mediana 92 mg/dL, 61% poniżej 100 mg/dL) najbardziej odpowiada glukozie na czczo, dlatego o nią prosi formularz.
    glucose: float
    glucose_unit: Literal["mg/dL", "mmol/L"] = "mg/dL"
    # BMI jest liczone ze wzrostu i masy ciała ("measured") albo wpisane bezpośrednio ("direct").
    bmi_mode: Literal["measured", "direct"] = "measured"
    # Pola BMI mogą być puste, ponieważ wymagane są tylko te, które odpowiadają wybranemu sposobowi.
    height_cm: float | None = None
    weight_kg: float | None = None
    bmi: float | None = None

    # Walidator "before" działa przed sprawdzeniem typów. Zamienia tekst z pól liczbowych na liczby,
    # dzięki czemu wartość "27,5" jest poprawna.
    @model_validator(mode="before")
    @classmethod
    def _parse_numbers(cls, data):
        if isinstance(data, dict):
            data = {k: (to_number(v) if k in NUMERIC_FIELDS else v) for k, v in data.items()}
        return data

    # Walidator "after" działa po sprawdzeniu typów i porównuje wartości z twardymi granicami.
    # Wzrost i masa ciała są wymagane tylko wtedy, gdy BMI ma zostać z nich obliczone.
    @model_validator(mode="after")
    def _check(self):
        def within(name, value, label):
            lo, hi = HARD_LIMITS[name]
            if value is None or not lo <= value <= hi:
                raise ValueError(f"{label}: wartość spoza zakresu {lo}–{hi}")

        within("age", self.age, "Wiek")
        within("glucose_mgdl", self.glucose_mgdl, "Glukoza [mg/dL]")
        if self.bmi_mode == "measured":
            within("height_cm", self.height_cm, "Wzrost")
            within("weight_kg", self.weight_kg, "Waga")
        within("bmi", self.bmi_value, "BMI")
        return self

    # Właściwość (@property) jest obliczana przy każdym odczycie, jak pole tylko do odczytu.
    # Glukoza w mmol/L jest przeliczana na mg/dL, ponieważ w tej jednostce są dane treningowe.
    @property
    def glucose_mgdl(self) -> float:
        value = self.glucose * MGDL_PER_MMOLL if self.glucose_unit == "mmol/L" else self.glucose
        return round(value, 2)

    # BMI to masa ciała w kilogramach podzielona przez kwadrat wzrostu w metrach.
    # Zaokrąglenie do jednego miejsca po przecinku odpowiada dokładności danych treningowych.
    @property
    def bmi_value(self) -> float | None:
        if self.bmi_mode == "direct":
            return None if self.bmi is None else round(self.bmi, 1)
        if not self.height_cm or not self.weight_kg:
            return None
        return round(self.weight_kg / (self.height_cm / 100) ** 2, 1)

    def to_model_input(self) -> dict:
        """Słownik pacjenta w postaci oczekiwanej przez model oraz pola do wyświetlenia.

        Pola dodatkowe zachowują wartości w jednostkach wpisanych przez lekarza.
        Są potrzebne w historii ocen, ale model z nich nie korzysta.
        """
        patient = {
            "gender": self.gender,
            "age": self.age,
            "hypertension": self.hypertension,
            "heart_disease": self.heart_disease,
            "avg_glucose_level": self.glucose_mgdl,
            "bmi": self.bmi_value,
            "smoking_status": self.smoking_status,
        }
        # Pola tylko do wyświetlania i historii ocen.
        patient["glucose_entered"] = {"value": self.glucose, "unit": self.glucose_unit}
        patient["bmi_mode"] = self.bmi_mode
        patient["height_cm"] = self.height_cm if self.bmi_mode == "measured" else None
        patient["weight_kg"] = self.weight_kg if self.bmi_mode == "measured" else None
        return patient


def form_config(training_ranges: dict) -> dict:
    """Granice przekazywane do przeglądarki.

    Twarde granice powodują błąd. Zakres danych treningowych powoduje tylko ostrzeżenie,
    ponieważ poza nim model ma mało przykładów i jego wynik jest mniej pewny.
    Granice glukozy przeliczono także na mmol/L.
    """
    hard = dict(HARD_LIMITS)
    hard["glucose_mmoll"] = tuple(round(v / MGDL_PER_MMOLL, 1) for v in HARD_LIMITS["glucose_mgdl"])
    return {"hard": hard, "training": training_ranges, "mgdl_per_mmoll": MGDL_PER_MMOLL}
