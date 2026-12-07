"""Ocena ryzyka dla jednego pacjenta + wyjaśnienie SHAP (używane przez aplikację).

Aplikacja nie trenuje modelu. Wczytuje plik zapisany przez python -m strokeml.train i dla każdego pacjenta
z formularza liczy ryzyko oraz wkład każdej cechy. Dzięki temu wynik w aplikacji jest taki sam jak w pracy.
"""

import math
from pathlib import Path

import joblib

from . import config, explain
from .features import patient_to_frame


class StrokeModel:
    """Model końcowy wczytany z pliku. Plik jest wczytywany raz, przy starcie aplikacji, a nie przy każdej ocenie."""

    def __init__(self, path: Path = config.MODEL_PATH):
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.threshold = bundle["threshold"]          # próg na skalibrowanym ryzyku
        self.calibration = bundle["calibration"]      # {"a", "b"}: ryzyko = sigmoid(a * log-odds modelu + b)
        self.prevalence = bundle["prevalence_train"]
        self.name = bundle["name"]
        # Opis modelu bez samego pipeline'u: metryki, próg, wersje bibliotek. Aplikacja pokazuje z niego m.in. wersję modelu.
        self.card = {k: v for k, v in bundle.items() if k != "pipeline"}

    def assess(self, patient: dict) -> dict:
        """Skalibrowane ryzyko udaru, decyzja względem progu i wkład każdej zmiennej (SHAP).

        `patient` ma klucze jak kolumny zbioru danych, np. {"gender": "Male", "age": 67, ...};
        `bmi` może być None (brak pomiaru).

        Kalibracja Platta jest liniowa w skali log-odds, więc wkłady SHAP po kalibracji
        to po prostu a * SHAP, a wartość bazowa to a * baza + b. Suma nadal się zgadza.
        """
        a, b = self.calibration["a"], self.calibration["b"]
        # Dane pacjenta jako jeden wiersz w tym samym formacie co dane treningowe.
        X = patient_to_frame(patient)
        values, raw_base = explain.shap_values(self.pipeline, X)
        # Kolumny palenia po kodowaniu one-hot są sumowane do jednej cechy. iloc[0] wybiera jedynego pacjenta.
        grouped = explain.group(values).iloc[0]

        # Lista cech od największego wpływu, w wartościach bezwzględnych. Taką kolejność ma karta wyniku.

        contributions = sorted(
            ({"feature": f,
              "label": explain.GROUP_LABELS[f],
              "value": explain.display_value(f, patient),
              "shap": a * float(v)} for f, v in grouped.items()),
            key=lambda c: abs(c["shap"]), reverse=True,
        )
        base_value = a * raw_base + b
        output = base_value + sum(c["shap"] for c in contributions)   # skalibrowane log-odds
        # Ryzyko liczone z sumy wkładów, a nie osobno z modelu. Wynik i jego wyjaśnienie są wtedy na pewno zgodne.
        # Test test_assessment_is_calibrated_and_shap_adds_up sprawdza, że to ta sama wartość co z modelu.
        probability = 1 / (1 + math.exp(-output))
        return {
            "probability": probability,
            "threshold": self.threshold,
            "prevalence": self.prevalence,
            "high_risk": probability >= self.threshold,
            "base_value": base_value,
            "output": output,
            # Próg w skali log-odds, w tej samej skali co base_value i output.
            "threshold_output": math.log(self.threshold / (1 - self.threshold)),
            "contributions": contributions,
            "model": self.name,
        }
