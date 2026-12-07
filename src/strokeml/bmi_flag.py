"""Porównanie modelu końcowego z wariantem z cechą bmi_missing (podrozdział 3.3 pracy).

Ten sam XGBoost (hiperparametry z pliku modelu) w 5-krotnej walidacji krzyżowej na zbiorze treningowym,
z cechą informującą o braku pomiaru BMI i bez niej. PR AUC liczone dla wszystkich pacjentów
oraz tylko dla pacjentów z podanym BMI.

Brak BMI wiąże się w danych z udarem (notatnik 01). Flaga mogłaby więc poprawić wynik, ale tylko dlatego,
że model uczyłby się sposobu zbierania danych, a nie zależności klinicznej. W gabinecie BMI zawsze da się zmierzyć,
więc flaga zawsze wynosiłaby 0. Wynik dla pacjentów z podanym BMI pokazuje, jak model działałby w praktyce.

Uruchomienie:  python -m strokeml.bmi_flag
"""

import joblib
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config, data, modeling
from .features import MissingDataImputer, encode_binary


class AddBmiMissing(BaseEstimator, TransformerMixin):
    """Dodaje kolumnę 0/1 z informacją o braku BMI (przed uzupełnieniem braków)."""

    # Krok niczego nie uczy się z danych, dlatego fit tylko zwraca obiekt. Metoda jest wymagana przez pipeline.
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["bmi_missing"] = X["bmi"].isna().astype(int)
        return X


def _pipeline(model, flag: bool) -> Pipeline:
    """Pipeline jak w modelu końcowym, opcjonalnie z flagą braku BMI.

    Flaga musi być dodana przed uzupełnieniem braków, ponieważ po nim BMI nie ma już braków.
    Preprocessor jest zbudowany tu od nowa, ponieważ flaga to dodatkowa kolumna binarna, której
    preprocessor modelu końcowego nie zna. clone(model) daje model z tymi samymi hiperparametrami,
    ale jeszcze nienauczony.
    """
    binary = config.BIN_COLS + list(config.BIN_TEXT_COLS) + (["bmi_missing"] if flag else [])
    prep = ColumnTransformer([("num", StandardScaler(), config.NUM_COLS),
                              ("bin", "passthrough", binary),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.CAT_COLS)],
                             verbose_feature_names_out=False)
    prep.set_output(transform="pandas")
    steps = [("flag", AddBmiMissing())] if flag else []
    return Pipeline(steps + [("impute", MissingDataImputer()), ("prep", prep), ("model", clone(model))])


def main():
    X_train, _, y_train, _ = data.split(data.clean(data.load_raw()))
    X_train, y_train = encode_binary(X_train), y_train.values
    # Hiperparametry z modelu końcowego. Oba warianty różnią się wtedy tylko flagą, a nie strojeniem.
    model = joblib.load(config.MODEL_PATH)["pipeline"].named_steps["model"]
    # Pacjenci z podanym BMI. Tylko u nich wynik odpowiada sytuacji w gabinecie, gdzie flaga zawsze wynosi 0.
    has_bmi = X_train["bmi"].notna().values
    # Predykcje out-of-fold: każdy pacjent jest oceniany przez model, który go nie widział przy uczeniu.
    for flag in (False, True):
        p = cross_val_predict(_pipeline(model, flag), X_train, y_train, cv=modeling.cv_splitter(),
                              method="predict_proba")[:, 1]
        print(f"{'z bmi_missing' if flag else 'bez bmi_missing':16s} CV PR AUC: wszyscy {average_precision_score(y_train, p):.3f}, "
              f"z podanym BMI {average_precision_score(y_train[has_bmi], p[has_bmi]):.3f}")


if __name__ == "__main__":
    main()
