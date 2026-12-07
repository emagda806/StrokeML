"""Wartości SHAP i ich czytelny opis (notatnik 04_shap).

Wartości SHAP są liczone algorytmem TreeSHAP wbudowanym w XGBoost (`pred_contribs=True`).
Wynik jest dokładny i taki sam jak z `shap.TreeExplainer`, który w obecnej wersji
nie obsługuje jeszcze modeli z XGBoost 3.x.

Wartości SHAP dla jednego pacjenta sumują się razem z wartością bazową do wyniku modelu w skali log-odds.
Dzięki temu można powiedzieć, o ile każda cecha podniosła albo obniżyła ryzyko tego pacjenta.
"""

import numpy as np
import pandas as pd
import xgboost as xgb

# Zmienna oryginalna, do której należy kolumna po preprocessingu. Palenie po kodowaniu one-hot to trzy kolumny.
# Lekarz pyta o palenie jako jedną cechę, dlatego ich wartości SHAP są sumowane. Suma jest poprawna,
# ponieważ wartości SHAP są addytywne.
def group_of(column: str) -> str:
    if column.startswith("smoking_status_"):
        return "smoking_status"
    return column


# Nazwy cech i wartości w formie wyświetlanej lekarzowi.
GROUP_LABELS = {
    "age": "Wiek",
    "avg_glucose_level": "Glukoza na czczo",
    "bmi": "BMI",
    "hypertension": "Nadciśnienie tętnicze",
    "heart_disease": "Choroba serca",
    "gender": "Płeć",
    "smoking_status": "Palenie",
}

VALUE_LABELS = {
    "gender": {"Male": "mężczyzna", "Female": "kobieta"},
    "smoking_status": {"formerly smoked": "palił(a) w przeszłości", "never smoked": "nigdy nie palił(a)",
                       "smokes": "pali obecnie"},
}


def transform(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Przepuszcza dane przez kroki pipeline'u poza modelem (SMOTE działa tylko przy treningu)."""
    for name, step in pipeline.steps[:-1]:
        if name != "smote":
            X = step.transform(X)
    return X


def shap_values(pipeline, X: pd.DataFrame):
    """Zwraca (wartości SHAP per kolumna, wartość bazowa) w skali log-odds."""
    model = pipeline.steps[-1][1]
    if not hasattr(model, "get_booster"):
        raise NotImplementedError("Wyjaśnienia SHAP są zaimplementowane dla modelu XGBoost.")
    X_prep = transform(pipeline, X)
    # Wynik ma jedną kolumnę więcej niż dane: ostatnia kolumna to wartość bazowa, czyli średni wynik modelu
    # w skali log-odds. Jest taka sama dla każdego pacjenta, dlatego wystarczy wziąć ją z pierwszego wiersza.
    contribs = model.get_booster().predict(xgb.DMatrix(X_prep), pred_contribs=True)
    values = pd.DataFrame(contribs[:, :-1], columns=X_prep.columns, index=X.index)
    return values, float(contribs[0, -1])


def group(values: pd.DataFrame) -> pd.DataFrame:
    """Sumuje wartości SHAP kolumn należących do tej samej zmiennej oryginalnej."""
    return values.T.groupby(group_of).sum().T


def global_importance(values: pd.DataFrame) -> list[dict]:
    """Średnia |SHAP| dla każdej zmiennej oryginalnej, posortowana malejąco.

    Wartość bezwzględna jest potrzebna, ponieważ wkłady dodatnie i ujemne u różnych pacjentów by się znosiły.
    share to udział cechy w sumie średnich |SHAP| wszystkich cech.
    """
    importance = group(values).abs().mean().sort_values(ascending=False)
    share = importance / importance.sum()
    return [{"feature": f, "label": GROUP_LABELS[f], "mean_abs_shap": float(v), "share": float(share[f])}
            for f, v in importance.items()]


def age_text(age: float) -> str:
    """Wiek z poprawną odmianą: "1 rok", "63 lata", "67 lat", "12 lat"; wiek ułamkowy (niemowlęta) - "0,5 roku"."""
    # Wiek ułamkowy występuje w danych u niemowląt. Liczby kończące się na 2-4 mają formę „lata”,
    # z wyjątkiem 12-14, które mają formę „lat”.
    if float(age) != int(age):
        return f"{age:g} roku".replace(".", ",")
    a = int(age)
    if a == 1:
        return "1 rok"
    return f"{a} lata" if a % 10 in (2, 3, 4) and a % 100 not in (12, 13, 14) else f"{a} lat"


def display_value(feature: str, patient: dict) -> str:
    """Wartość cechy pacjenta w formie dla lekarza (jednostki, tak/nie)."""
    value = patient.get(feature)
    if feature == "age":
        return age_text(value)
    if feature == "avg_glucose_level":
        entered = patient.get("glucose_entered")
        # w jednostce, którą wpisał lekarz; zapis jak w polskich wynikach laboratoryjnych (mg/dl, mmol/l)
        if entered and entered.get("unit") == "mmol/L":
            return f"{entered['value']:.1f} mmol/l".replace(".", ",")
        return f"{value:.0f} mg/dl"
    if feature == "bmi":
        if value is None:
            return "brak pomiaru"
        text = f"{value:.1f} kg/m²".replace(".", ",")
        if patient.get("height_cm") and patient.get("weight_kg"):  # aplikacja liczy BMI ze wzrostu i wagi
            text += f" · {patient['height_cm']:g} cm, {patient['weight_kg']:g} kg".replace(".", ",")
        return text
    if feature in ("hypertension", "heart_disease"):
        return "tak" if int(value) else "nie"
    return VALUE_LABELS[feature][value]
