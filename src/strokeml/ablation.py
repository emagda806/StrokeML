"""Czy model potrzebuje cech spoza wywiadu klinicznego? Eliminacja cech (ang. ablation analysis).

Użycie:  python -m strokeml.ablation

Rodzaj pracy, stan cywilny i miejsce zamieszkania nie należą do wywiadu klinicznego. Analiza sprawdza,
czy model bez nich działa gorzej. Najpierw usuwany jest rodzaj pracy, potem razem z nim stan cywilny
albo miejsce zamieszkania, a na końcu wszystkie trzy cechy.
Każdy wariant przechodzi ten sam proces co model końcowy (ten sam podział danych, strojenie
z wagami klas dla 3 algorytmów, kalibracja i próg dla XGBoost). Wynik: tabela w models/ablation.json.
"""

import json
import warnings

from . import config, data, modeling
from .features import encode_binary

# Pełny zestaw cech zbioru danych, z którego warianty usuwają wybrane cechy.
ALL_BIN_TEXT = {"gender": "Male", "ever_married": "Yes", "Residence_type": "Urban"}
ALL_FEATURES = ["gender", "age", "hypertension", "heart_disease", "ever_married", "work_type",
                "Residence_type", "avg_glucose_level", "bmi", "smoking_status"]
NON_CLINICAL = ["work_type", "ever_married", "Residence_type"]

# Nazwa wariantu i lista usuwanych cech. Wariant bez płci jest kontrolny: płeć należy do wywiadu,
# ale ma małą ważność SHAP, dlatego sprawdzono, czy jej usunięcie zmienia wynik.
VARIANTS = {
    "wszystkie cechy ze zbioru": [],
    "bez rodzaju pracy": ["work_type"],
    "bez rodzaju pracy i małżeństwa": ["work_type", "ever_married"],
    "bez rodzaju pracy i zamieszkania": ["work_type", "Residence_type"],
    "model końcowy (bez wszystkich trzech)": NON_CLINICAL,
    "model końcowy bez płci (kontrolnie)": NON_CLINICAL + ["gender"],
}


def configure(drop: list[str]):
    """Ustawia w config.py listy cech dla wariantu.

    Pozostałe moduły (data, features, modeling) czytają listy cech z config.py, dlatego zmiana w jednym
    miejscu wystarcza, żeby cały proces działał na innym zestawie cech.
    """
    config.DROPPED_COLS = ["id"] + drop
    config.BIN_TEXT_COLS = {k: v for k, v in ALL_BIN_TEXT.items() if k not in drop}
    config.CAT_COLS = [c for c in ["work_type", "smoking_status"] if c not in drop]
    config.FEATURE_COLS = [c for c in ALL_FEATURES if c not in drop]


def run() -> list[dict]:
    """Uruchamia wszystkie warianty i zapisuje tabelę wyników.

    Strojenie jest wykonywane dla trzech algorytmów, a kalibracja, próg i ocena na zbiorze testowym tylko dla
    XGBoost, czyli algorytmu modelu końcowego. Wynik CV PR AUC dla wszystkich trzech algorytmów pokazuje,
    czy wniosek nie zależy od wyboru algorytmu.
    """
    # Ostrzeżenia z procesów równoległych walidacji krzyżowej nie dotyczą wyników.
    warnings.filterwarnings("ignore")
    rows = []
    for name, drop in VARIANTS.items():
        configure(drop)
        X_train, X_test, y_train, y_test = data.split(data.clean(data.load_raw()))
        X_train, X_test = encode_binary(X_train), encode_binary(X_test)
        row = {"wariant": name}
        for algo in modeling.ALGORITHMS:
            search = modeling.tune(algo, "wagi", X_train, y_train)
            row[f"cv_pr_auc_{algo}"] = float(search.best_score_)
            if algo == "XGBoost":
                best = search.best_estimator_
                # Odchylenie standardowe PR AUC między częściami walidacji krzyżowej pokazuje, jakie różnice
                # między wariantami mieszczą się w przypadkowych wahaniach.
                row["cv_pr_auc_std_XGBoost"] = float(search.cv_results_["std_test_pr_auc"][search.best_index_])
                oof = modeling.oof_predictions(best, X_train, y_train)
                calibration = modeling.fit_calibration(oof, y_train)
                threshold = modeling.choose_threshold(y_train, modeling.calibrate(oof, calibration))
                proba = modeling.calibrate(best.predict_proba(X_test)[:, 1], calibration)
                m = modeling.evaluate(y_test, proba, threshold)
                row.update({f"test_{k}": m[k] for k in ["roc_auc", "pr_auc", "recall", "specificity", "precision", "brier"]})
        rows.append(row)
        print(" | ".join(f"{v:.3f}" if isinstance(v, float) else v for v in row.values()), flush=True)
    out = config.MODEL_PATH.parent / "ablation.json"
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print(f"Zapisano: {out}")
    return rows


if __name__ == "__main__":
    run()
