"""Kodowanie zmiennych i preprocessing (notatnik 02_preprocessing).

Te same funkcje przygotowują dane treningowe i dane nowego pacjenta w aplikacji,
więc pacjent jest przetwarzany dokładnie tak samo jak dane, na których uczył się model.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def encode_binary(X: pd.DataFrame) -> pd.DataFrame:
    """Zamienia zmienne tekstowe z dwiema wartościami na 0/1 (np. gender: Male -> 1)."""
    # Płeć zamieniana jest na wartości 0 i 1 przed uzupełnianiem braków. Jest jednym z predyktorów BMI,
    # a IterativeImputer przyjmuje wyłącznie liczby. Kodowanie wydzielono do osobnej funkcji, ponieważ
    # w ten sam sposób kodowane są dane treningowe i dane pacjenta w aplikacji.
    X = X.copy()
    for col, positive in config.BIN_TEXT_COLS.items():
        # Kolumny już zakodowane pozostają bez zmian, dlatego funkcję można wywołać ponownie.
        if X[col].dtype == object:
            X[col] = (X[col] == positive).astype(int)
    return X


class MissingDataImputer(BaseEstimator, TransformerMixin):
    """Uzupełnia braki danych (pierwszy krok pipeline'u, dopasowywany tylko na danych treningowych).

    - palenie "Unknown": dzieci do 12 lat -> "never smoked"; pozostali -> losowanie z rozkładu znanych
      odpowiedzi w tej samej grupie wieku i płci (stałe ziarno, więc wynik jest powtarzalny),
    - BMI: regresja z wieku, płci, glukozy, nadciśnienia i choroby serca (IterativeImputer).

    W aplikacji pacjent ma zawsze podane BMI i status palenia, więc ten krok niczego wtedy nie zmienia.

    Klasa jest zgodna z biblioteką scikit-learn (BaseEstimator i TransformerMixin), dlatego może być krokiem
    procesu (ang. pipeline). W walidacji krzyżowej jest wtedy dopasowywana osobno na każdej części treningowej,
    co zapobiega wyciekowi danych.
    """

    # Predyktorami BMI są cechy, które zawsze są znane i nie mają braków. Pominięto wystąpienie udaru.
    # Jest to zmienna przewidywana przez model i nie jest znana dla nowego pacjenta.
    BMI_PREDICTORS = ["age", "avg_glucose_level", "hypertension", "heart_disease", "gender"]

    def __init__(self, random_state: int = config.RANDOM_STATE):
        # Zgodnie z konwencją scikit-learn __init__ tylko zapisuje parametry i nie wykonuje obliczeń.
        # W walidacji krzyżowej funkcja clone() tworzy na ich podstawie nowy obiekt.
        self.random_state = random_state

    def _band(self, X: pd.DataFrame) -> pd.Series:
        # Oznaczenie grupy wieku i płci, np. "(60.0, 70.0]|1". Grupy wieku są takie same jak w analizie eksploracyjnej.
        band = pd.cut(X.age, config.AGE_BANDS, include_lowest=True).astype(str)
        return band + "|" + X.gender.astype(str) if "gender" in X else band   # bez płci: wariant kontrolny eliminacji cech

    def _bmi_cols(self, X: pd.DataFrame) -> list[str]:
        return [c for c in self.BMI_PREDICTORS if c in X] + ["bmi"]

    def fit(self, X: pd.DataFrame, y=None):
        # Nazwy wartości wyznaczonych na danych treningowych kończą się znakiem "_" (konwencja scikit-learn).
        # Zmienna celu nie jest wykorzystywana. Parametr y pozostawiono, ponieważ pipeline przekazuje go każdemu krokowi.
        known = X[X.smoking_status != config.SMOKING_UNKNOWN]
        # Rozkład w całym zbiorze jest wykorzystywany, gdy danej grupy nie było wśród znanych odpowiedzi.
        self.smoking_overall_ = known.smoking_status.value_counts(normalize=True)
        self.smoking_by_band_ = {b: g.smoking_status.value_counts(normalize=True)
                                 for b, g in known.groupby(self._band(known))}
        # Braki występują tylko w BMI, dlatego IterativeImputer działa tu jak regresja liniowa BMI względem
        # predyktorów (domyślnie BayesianRidge). BMI jest ostatnią kolumną, dlatego w transform wybierana jest [:, -1].
        self.bmi_imputer_ = IterativeImputer(random_state=self.random_state).fit(X[self._bmi_cols(X)])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        unknown = X.smoking_status == config.SMOKING_UNKNOWN
        if unknown.any():
            # Generator jest tworzony przy każdym wywołaniu ze stałym ziarnem, dlatego wyniki są powtarzalne.
            rng = np.random.default_rng(self.random_state)
            bands = self._band(X)
            for i in X.index[unknown]:
                if X.at[i, "age"] <= config.CHILD_MAX_AGE:
                    X.at[i, "smoking_status"] = "never smoked"
                else:
                    # Losowanie, w przeciwieństwie do najczęstszej odpowiedzi, zachowuje proporcje palących w grupie.
                    p = self.smoking_by_band_.get(bands[i], self.smoking_overall_)
                    X.at[i, "smoking_status"] = rng.choice(p.index.to_numpy(), p=p.to_numpy())
        # W aplikacji BMI jest zawsze podane, dlatego regresja jest tam pomijana.
        if X.bmi.isna().any():
            X["bmi"] = self.bmi_imputer_.transform(X[self._bmi_cols(X)])[:, -1]
        return X

    def set_output(self, *, transform=None):
        # Pipeline wywołuje tę metodę dla każdego kroku. Ten krok zawsze zwraca DataFrame, dlatego nic nie zmienia.
        return self


def build_preprocessor() -> ColumnTransformer:
    """Standaryzacja liczbowych, 0/1 bez zmian, one-hot dla kategorycznych (braki uzupełnia wcześniej MissingDataImputer)."""
    # Jeden obiekt przekształca wszystkie grupy kolumn. Jest dopasowywany na zbiorze treningowym i zapisywany
    # razem z modelem, dlatego dane pacjenta w aplikacji są skalowane tymi samymi średnimi i odchyleniami.
    preprocessor = ColumnTransformer(
        transformers=[
            # Standaryzację zastosowano ze względu na regresję logistyczną z regularyzacją L2.
            # Na wynik modeli opartych na drzewach decyzyjnych nie wpływa.
            ("num", StandardScaler(), config.NUM_COLS),
            # Zmienne binarne pozostają bez zmian, więc przy wyjaśnieniu SHAP wartość 1 nadal oznacza "tak"
            ("bin", "passthrough", config.BIN_COLS + list(config.BIN_TEXT_COLS)),
            # Pozostawiono wszystkie kategorie, dlatego każdy status palenia ma osobną wartość SHAP.
            # Nieznana kategoria otrzymuje same zera. Wynik jest zwykłą tabelą, ponieważ ma być DataFrame.
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.CAT_COLS),
        ],
        # Nazwy bez przedrostków, np. "age" zamiast "num__age". Etykiety SHAP są czytelne,
        # a ograniczenia monotoniczności w XGBoost można określić za pomocą nazw cech.
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")   # wynik jako DataFrame z nazwami kolumn
    return preprocessor


def patient_to_frame(patient: dict) -> pd.DataFrame:
    """Dane jednego pacjenta (wartości jak w zbiorze danych) -> wiersz wejściowy modelu.

    Stosuje te same kroki co dane treningowe (kodowanie zmiennych binarnych). BMI spoza
    config.BMI_PLAUSIBLE jest odrzucane - w danych treningowych takie wartości uznaliśmy za błędy.
    `bmi=None` (brak pomiaru) uzupełnia pipeline.
    """
    for col, allowed in config.CATEGORIES.items():
        if patient[col] not in allowed:
            raise ValueError(f"Niedozwolona wartość {col}={patient[col]!r}, dozwolone: {allowed}")

    bmi = patient.get("bmi")
    lo, hi = config.BMI_PLAUSIBLE
    if bmi is not None and not lo <= float(bmi) <= hi:
        raise ValueError(f"BMI {bmi} poza zakresem {lo}-{hi}")
    row = {
        "gender": patient["gender"],
        "age": float(patient["age"]),
        "hypertension": int(patient["hypertension"]),
        "heart_disease": int(patient["heart_disease"]),
        "avg_glucose_level": float(patient["avg_glucose_level"]),
        "bmi": np.nan if bmi is None else float(bmi),
        "smoking_status": patient["smoking_status"],
    }
    return encode_binary(pd.DataFrame([row], columns=config.FEATURE_COLS))
