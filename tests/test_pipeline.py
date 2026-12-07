"""Testy pipeline'u: czyszczenie danych, uzupełnianie braków, podział danych, dane pacjenta z aplikacji i ocena ryzyka.

Testy sprawdzają założenia opisane w pracy. Gdyby zmiana kodu je naruszyła, np. flaga braku BMI wróciła do danych
albo zbiór testowy przestał być stratyfikowany, test kończy się błędem.
"""

import math

import numpy as np
import pytest

from strokeml import config, data
from strokeml.features import patient_to_frame

# Przykładowy pacjent: 67-letni mężczyzna z chorobą serca, wysoką glukozą i BMI 36,6, palił w przeszłości.
PATIENT = {
    "gender": "Male", "age": 67, "hypertension": 0, "heart_disease": 1,
    "avg_glucose_level": 228.69, "bmi": 36.6,
    "smoking_status": "formerly smoked",
}


def test_clean_drops_id_other_and_implausible_bmi():
    # Czyszczenie usuwa id i cechy spoza wywiadu, rekord „Other” oraz zamienia nieprawdopodobne BMI na brak.
    # Liczba braków po czyszczeniu to braki z danych plus wartości nieprawdopodobne.
    raw = data.load_raw()
    df = data.clean(raw)
    assert not set(config.DROPPED_COLS) & set(df.columns)
    assert (df.gender != "Other").all()
    lo, hi = config.BMI_PLAUSIBLE
    assert df.bmi.dropna().between(lo, hi).all()
    assert "bmi_missing" not in df.columns
    implausible = ((raw.bmi < lo) | (raw.bmi > hi)).sum()
    assert df.bmi.isna().sum() == raw[raw.gender != "Other"].bmi.isna().sum() + implausible


def test_imputer_fills_bmi_and_unknown_smoking():
    # Po uzupełnieniu nie ma braków BMI ani kategorii Unknown, a dzieci do 12 lat mają „never smoked”.
    from strokeml.features import MissingDataImputer, encode_binary
    X_train, *_ = data.split(data.clean(data.load_raw()))
    X_train = encode_binary(X_train)
    filled = MissingDataImputer().fit_transform(X_train)
    assert filled.bmi.notna().all()
    assert set(filled.smoking_status) == {"never smoked", "formerly smoked", "smokes"}
    children = (X_train.age <= config.CHILD_MAX_AGE) & (X_train.smoking_status == "Unknown")
    assert (filled.smoking_status[children] == "never smoked").all()
    # Znane wartości zostają bez zmian. Dwa uruchomienia dają ten sam wynik, ponieważ losowanie ma stałe ziarno.
    known = X_train.smoking_status != "Unknown"
    assert (filled.smoking_status[known] == X_train.smoking_status[known]).all()
    assert filled.equals(MissingDataImputer().fit_transform(X_train))


def test_split_is_stratified():
    # Zbiór testowy to 20% danych, a odsetek udarów jest w obu zbiorach prawie taki sam (stratyfikacja).
    X_train, X_test, y_train, y_test = data.split(data.clean(data.load_raw()))
    assert len(X_test) == pytest.approx(0.2 * (len(X_train) + len(X_test)), abs=1)
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.002)


def test_patient_to_frame_encodes_like_training_data():
    # Pacjent z aplikacji ma te same kolumny, w tej samej kolejności i z tym samym kodowaniem co dane treningowe
    # (płeć „Male” jako 1). Inaczej model dostałby dane w innym formacie niż te, na których się uczył.
    row = patient_to_frame(PATIENT).iloc[0]
    assert list(patient_to_frame(PATIENT).columns) == config.FEATURE_COLS
    assert row.gender == 1


def test_patient_missing_or_implausible_bmi():
    # Brak BMI jest dopuszczalny i zamieniany na NaN. Wartość nieprawdopodobna jest odrzucana, a nie uzupełniana.
    assert np.isnan(patient_to_frame({**PATIENT, "bmi": None}).iloc[0].bmi)
    with pytest.raises(ValueError):
        patient_to_frame({**PATIENT, "bmi": 97.6})


def test_patient_rejects_unknown_category():
    # Wartość spoza listy jest odrzucana, zamiast trafić do modelu jako kategoria, której model nie zna.
    with pytest.raises(ValueError):
        patient_to_frame({**PATIENT, "smoking_status": "vapes"})
    with pytest.raises(ValueError):  # "Unknown" było tylko w danych treningowych
        patient_to_frame({**PATIENT, "smoking_status": "Unknown"})


# Test wymaga zapisanego modelu. Bez niego jest pomijany, a nie kończy się błędem.
@pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="brak wytrenowanego modelu (python -m strokeml.train)")
def test_assessment_is_calibrated_and_shap_adds_up():
    from strokeml import modeling
    from strokeml.predict import StrokeModel

    model = StrokeModel()
    result = model.assess(PATIENT)
    raw = model.pipeline.predict_proba(patient_to_frame(PATIENT))[0, 1]
    # ryzyko = kalibracja(surowy wynik modelu)
    assert result["probability"] == pytest.approx(float(modeling.calibrate(raw, model.calibration)), abs=1e-5)
    # wartość bazowa + suma wkładów = skalibrowane log-odds (własność SHAP zachowana po kalibracji)
    assert result["output"] == pytest.approx(math.log(result["probability"] / (1 - result["probability"])), abs=1e-6)
    assert len(result["contributions"]) == 7  # jedna pozycja na zmienną oryginalną
    assert result["high_risk"] == (result["probability"] >= result["threshold"])
