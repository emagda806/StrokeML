"""Modele, strojenie hiperparametrów, kalibracja, próg decyzyjny i metryki (notatnik 03_modeling).

Porównywane są trzy algorytmy: regresja logistyczna jako punkt odniesienia, Random Forest i XGBoost.
Każdy w dwóch wariantach radzenia sobie z nierównowagą klas: SMOTE (syntetyczne przypadki udaru)
albo wagi klas (błąd na pacjencie z udarem kosztuje model więcej).
"""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from scipy.stats import loguniform, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from . import config
from .features import MissingDataImputer, build_preprocessor

ALGORITHMS = ["LogReg", "RandomForest", "XGBoost"]
STRATEGIES = ["SMOTE", "wagi"]  # balansowanie: SMOTE albo wagi klas

# Zakresy hiperparametrów do strojenia. loguniform losuje wartości równomiernie w skali logarytmicznej,
# dlatego 0,001-0,01 jest sprawdzane tak samo często jak 10-100. Ma to znaczenie dla parametrów,
# których sensowne wartości różnią się o rzędy wielkości (C w regresji, learning_rate w XGBoost).
# Płytkie drzewa XGBoost (max_depth 2-6) ograniczają przeuczenie przy zaledwie ok. 200 przypadkach udaru.
PARAM_SPACES = {
    "LogReg": {
        "model__C": loguniform(1e-3, 1e2),
    },
    "RandomForest": {
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [3, 5, 8, 12, None],
        "model__min_samples_leaf": [1, 5, 10, 20, 50],
        "model__max_features": ["sqrt", 0.5],
    },
    "XGBoost": {
        "model__n_estimators": [100, 200, 400],
        "model__max_depth": [2, 3, 4, 6],
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4),
        "model__min_child_weight": [1, 5, 10],
    },
}

# SMOTENC musi wiedzieć, które kolumny są kategoryczne. Dla nich nie tworzy wartości pośrednich,
# np. nadciśnienia równego 0,4, tylko wybiera wartość jednego z sąsiadów.
SMOTE_CATEGORICAL = config.BIN_COLS + list(config.BIN_TEXT_COLS) + config.CAT_COLS


def cv_splitter() -> StratifiedKFold:
    # Walidacja krzyżowa z 5 częściami i stratyfikacją po udarze. Każda część ma ok. 5% udarów, tak jak cały zbiór.
    # Stałe ziarno daje ten sam podział przy każdym uruchomieniu, więc warianty są porównywane na tych samych danych.
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


def make_model(name: str, weighted: bool, pos_weight: float):
    """Model jednego algorytmu, z wagami klas albo bez nich (wariant SMOTE).

    pos_weight to stosunek liczby pacjentów bez udaru do liczby pacjentów z udarem (ok. 19,5).
    Przy wagach błąd na pacjencie z udarem kosztuje model tyle, co błąd na ok. 19 pacjentach bez udaru.
    XGBoost ma ograniczenia monotoniczności z pliku config.py. n_jobs=1 w samym modelu, ponieważ
    równolegle działają już kolejne warianty strojenia (n_jobs=-1 w RandomizedSearchCV).
    """
    if name == "LogReg":
        return LogisticRegression(max_iter=2000, class_weight="balanced" if weighted else None)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=1,
                                      class_weight="balanced_subsample" if weighted else None)
    if name == "XGBoost":
        return XGBClassifier(random_state=config.RANDOM_STATE, n_jobs=1, tree_method="hist", eval_metric="logloss",
                             scale_pos_weight=pos_weight if weighted else 1, monotone_constraints=config.MONOTONE)
    raise ValueError(f"Nieznany algorytm: {name}")


def make_pipeline(model, smote: bool) -> Pipeline:
    """Uzupełnienie braków (BMI, palenie) -> (opcjonalnie) SMOTENC -> preprocessing -> model.

    Imputacja i SMOTE są krokami pipeline'u, więc w walidacji krzyżowej dopasowują się tylko na foldach
    treningowych (brak przecieku danych). Przy predykcji krok SMOTE jest pomijany.
    """
    steps = [("impute", MissingDataImputer())]
    if smote:
        steps.append(("smote", SMOTENC(categorical_features=SMOTE_CATEGORICAL, random_state=config.RANDOM_STATE)))
    steps += [("prep", build_preprocessor()), ("model", model)]
    return Pipeline(steps)


def tune(name: str, strategy: str, X_train: pd.DataFrame, y_train: pd.Series) -> RandomizedSearchCV:
    """Strojenie hiperparametrów jednego wariantu (kryterium: PR AUC).

    RandomizedSearchCV sprawdza 25 losowych kombinacji zamiast wszystkich, co przy podobnym wyniku trwa
    znacznie krócej. Kryterium jest PR AUC, ponieważ przy ok. 5% udarów ROC AUC bywa wysokie nawet dla modelu,
    który słabo rozpoznaje udary. ROC AUC jest liczone pomocniczo. refit="pr_auc" oznacza, że po strojeniu
    najlepsza kombinacja jest trenowana ponownie na całym zbiorze treningowym.
    """
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    pipe = make_pipeline(make_model(name, weighted=(strategy == "wagi"), pos_weight=pos_weight),
                         smote=(strategy == "SMOTE"))
    search = RandomizedSearchCV(
        pipe, PARAM_SPACES[name], n_iter=config.N_ITER, cv=cv_splitter(),
        scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"}, refit="pr_auc",
        n_jobs=-1, random_state=config.RANDOM_STATE,
    )
    return search.fit(X_train, y_train)


def choose_threshold(y, proba, min_recall: float = config.MIN_RECALL) -> float:
    """Najwyższy próg, przy którym czułość wynosi co najmniej `min_recall`.

    W badaniu przesiewowym ważniejsze jest wychwycenie pacjentów z udarem niż uniknięcie fałszywych alarmów,
    dlatego próg wybierany jest pod czułość 80%. Spośród progów spełniających ten warunek wybierany jest najwyższy,
    ponieważ daje najmniej wyników pozytywnych u pacjentów bez udaru.
    """
    precision, recall, thresholds = precision_recall_curve(y, proba)
    ok = recall[:-1] >= min_recall
    return float(thresholds[ok].max())


def oof_predictions(estimator, X_train, y_train) -> np.ndarray:
    """Predykcje out-of-fold na zbiorze treningowym (każdy pacjent oceniony przez model, który go nie widział).

    Na tych predykcjach dopasowywana jest kalibracja i dobierany próg. Predykcje modelu na danych, na których
    się uczył, byłyby zbyt pewne. Zbiór testowy pozostaje nietknięty do końcowej oceny.
    """
    return cross_val_predict(estimator, X_train, y_train, cv=cv_splitter(), method="predict_proba", n_jobs=-1)[:, 1]


def logit(p):
    # Zamiana prawdopodobieństwa na log-odds. np.clip chroni przed logarytmem z zera dla p równego 0 lub 1.
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def fit_calibration(oof_proba, y) -> dict:
    """Kalibracja Platta: prawdziwe ryzyko = sigmoid(a * wynik_modelu_logodds + b).

    Dopasowana na predykcjach out-of-fold, więc nie używa zbioru testowego.
    Przekształcenie jest liniowe w skali log-odds, więc wartości SHAP po kalibracji to a * SHAP.
    """
    # Kalibracja Platta to regresja logistyczna z jedną zmienną. C=1e6 praktycznie wyłącza regularyzację,
    # która domyślnie ściągałaby współczynnik a w stronę zera.
    lr = LogisticRegression(C=1e6).fit(logit(oof_proba).reshape(-1, 1), y)
    return {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}


def calibrate(proba, calibration: dict):
    # Zastosowanie kalibracji: ten sam wzór co w fit_calibration, dla nowych predykcji.
    z = calibration["a"] * logit(np.asarray(proba)) + calibration["b"]
    return 1 / (1 + np.exp(-z))


def evaluate(y, proba, threshold: float) -> dict:
    """Metryki na zbiorze testowym. ROC AUC, PR AUC i Brier nie zależą od progu, pozostałe tak.

    Czułość to odsetek wykrytych udarów, swoistość to odsetek poprawnie rozpoznanych pacjentów bez udaru,
    a precyzja to odsetek udarów wśród wyników pozytywnych. Wynik Briera to średni błąd kwadratowy
    prawdopodobieństwa i mówi, na ile ryzyko z modelu zgadza się z rzeczywistością.
    """
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "recall": float(recall_score(y, pred)),
        "specificity": float(tn / (tn + fp)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred)),
        "brier": float(brier_score_loss(y, proba)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "prevalence": float(np.mean(y)),
        "n": int(len(y)),
    }
