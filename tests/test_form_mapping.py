"""Formularz lekarza -> wejście modelu: kształt i kodowanie muszą być takie jak w kontrakcie modelu.

Lekarz wpisuje dane po swojemu: wzrost i masę ciała zamiast BMI, glukozę w mmol/l albo mg/dl, liczby z przecinkiem.
Model zna tylko format danych treningowych. Testy sprawdzają, że po zamianie formularz daje dokładnie te same dane
modelu, a wartości niemożliwe lub brakujące są odrzucane, zanim dotrą do modelu.
"""

import pandas as pd
import pytest
from pydantic import ValidationError

from app.backend.form import MGDL_PER_MMOLL, MODEL_KEYS, PatientForm
from strokeml import config
from strokeml.features import patient_to_frame

# Pacjent zapisany dokładnie w formacie modelu. Jest wzorcem, z którym porównywany jest wynik zamiany formularza.
REFERENCE = {"gender": "Male", "age": 67.0, "hypertension": False, "heart_disease": True,
             "avg_glucose_level": 228.69, "bmi": 36.6, "smoking_status": "formerly smoked"}

# Ten sam pacjent wpisany tak jak w formularzu: tekst z przecinkiem dziesiętnym, wzrost i masa ciała zamiast BMI.
FORM = {"gender": "Male", "age": "67", "hypertension": False, "heart_disease": True,
        "smoking_status": "formerly smoked", "glucose": "228,69", "glucose_unit": "mg/dL",
        "bmi_mode": "measured", "height_cm": "175", "weight_kg": "112"}


def model_frame(form: dict) -> pd.DataFrame:
    # Cała droga danych: walidacja formularza, zamiana na format modelu i wiersz w formacie danych treningowych.
    return patient_to_frame(PatientForm(**form).to_model_input())


def test_payload_has_model_keys_and_same_frame_as_reference():
    # Formularz daje te same kolumny i te same wartości co pacjent zapisany w formacie modelu.
    patient = PatientForm(**FORM).to_model_input()
    assert set(MODEL_KEYS) <= set(patient)
    frame = model_frame(FORM)
    assert list(frame.columns) == config.FEATURE_COLS
    pd.testing.assert_frame_equal(frame, patient_to_frame(REFERENCE))


def test_bmi_from_height_and_weight():
    # BMI = masa ciała / wzrost², zaokrąglone do jednego miejsca po przecinku. Wzrost i masa są zachowane do opisu wyniku.
    patient = PatientForm(**FORM).to_model_input()
    assert patient["bmi"] == round(112 / 1.75 ** 2, 1) == 36.6
    assert (patient["height_cm"], patient["weight_kg"]) == (175, 112)


def test_bmi_entered_directly_ignores_height_and_weight():
    # Przy BMI wpisanym ręcznie wzrost i masa ciała nie są brane pod uwagę, nawet jeśli zostały w formularzu.
    patient = PatientForm(**{**FORM, "bmi_mode": "direct", "bmi": "27,4"}).to_model_input()
    assert patient["bmi"] == 27.4
    assert patient["height_cm"] is None and patient["weight_kg"] is None


def test_glucose_mmol_converted_to_mgdl():
    # Model uczył się na glukozie w mg/dl, dlatego wartość w mmol/l jest przeliczana. Jednostka wpisana przez lekarza
    # jest zapamiętana, żeby opis wyniku pokazał glukozę tak, jak ją wpisał.
    mmol = 228.69 / MGDL_PER_MMOLL  # 12,69 mmol/L
    patient = PatientForm(**{**FORM, "glucose": f"{mmol:.4f}", "glucose_unit": "mmol/L"}).to_model_input()
    assert patient["avg_glucose_level"] == pytest.approx(228.69, abs=0.01)
    assert patient["glucose_entered"]["unit"] == "mmol/L"
    assert PatientForm(**{**FORM, "glucose": "5,5", "glucose_unit": "mmol/L"}).glucose_mgdl == pytest.approx(99.09, abs=0.01)


def test_decimal_comma_and_dot_are_equivalent():
    # W Polsce częściej pisze się przecinek dziesiętny, ale kropka też musi działać i dawać ten sam wynik.
    a = model_frame({**FORM, "age": "67,5", "glucose": "100,5"})
    b = model_frame({**FORM, "age": "67.5", "glucose": "100.5"})
    pd.testing.assert_frame_equal(a, b)


def test_smoking_must_be_known():
    # „Unknown” było tylko w danych treningowych. W gabinecie status palenia da się ustalić z wywiadu.
    with pytest.raises(ValidationError):
        PatientForm(**{**FORM, "smoking_status": "Unknown"})


# Każda zmiana psuje formularz w inny sposób: wartość spoza zakresu możliwego, brak wartości, nieznana kategoria
# albo tekst zamiast liczby. W każdym przypadku walidacja musi zgłosić błąd.
@pytest.mark.parametrize("change", [
    {"age": "130"}, {"glucose": "5"}, {"glucose": "60", "glucose_unit": "mmol/L"},
    {"height_cm": "17"}, {"weight_kg": None}, {"bmi_mode": "direct", "bmi": "80"}, {"bmi_mode": "direct", "bmi": None},
    {"gender": None}, {"smoking_status": "never"}, {"age": "abc"},
])
def test_impossible_or_missing_values_are_rejected(change):
    with pytest.raises(ValidationError):
        PatientForm(**{**FORM, **change})
