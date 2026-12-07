"""Cały pipeline jednym poleceniem: dane -> strojenie 6 wariantów -> wybór modelu -> próg -> ocena -> zapis.

Użycie (z katalogu głównego repozytorium):

    python -m strokeml.train                 # pełne porównanie 3 algorytmów x 2 sposoby balansowania
    python -m strokeml.train --only XGBoost:wagi   # tylko jeden wariant (szybciej)

Wynik: plik modelu (domyślnie models/strokeml_model.joblib) zawierający pipeline, próg decyzyjny,
metryki na zbiorze testowym, wyniki walidacji krzyżowej i globalną ważność cech (SHAP).
Logika i parametry są takie same jak w notatnikach 02-04.
Kolejność kroków chroni przed przeciekiem danych: model, kalibracja i próg są wybierane na zbiorze treningowym,
a zbiór testowy służy tylko do końcowej oceny.
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn
import xgboost

from . import config, data, explain, modeling
from .features import encode_binary


def run(out: Path = config.MODEL_PATH, only: str | None = None) -> dict:
    t0 = time.time()

    df = data.clean(data.load_raw())
    X_train, X_test, y_train, y_test = data.split(df)
    X_train, X_test = encode_binary(X_train), encode_binary(X_test)
    print(f"Dane: train={len(X_train)} (udary: {y_train.sum()}), test={len(X_test)} (udary: {y_test.sum()})")

    # Sześć wariantów: każdy algorytm z SMOTE i z wagami klas. Opcja --only ogranicza trening do jednego wariantu.
    variants = [tuple(only.split(":"))] if only else [(a, s) for a in modeling.ALGORITHMS for s in modeling.STRATEGIES]
    searches = {}
    for name, strategy in variants:
        searches[(name, strategy)] = modeling.tune(name, strategy, X_train, y_train)
        print(f"  {name:13s} {strategy:6s} CV PR AUC = {searches[(name, strategy)].best_score_:.3f}")

    # Wybór modelu na podstawie walidacji krzyżowej, ponieważ zbiór testowy służy tylko do końcowej oceny.
    # Reguła remisu: gdy XGBoost jest gorszy od najlepszego wariantu o mniej niż TIE_TOLERANCE (0,01 PR AUC),
    # wybierany jest XGBoost. Jego wartości SHAP są liczone dokładnie, a różnica w PR AUC mieści się w granicach
    # przypadkowych wahań między częściami walidacji krzyżowej.
    best_key = max(searches, key=lambda k: searches[k].best_score_)
    preferred = [k for k in searches if k[0] == config.PREFERRED_ALGORITHM]
    if preferred and best_key[0] != config.PREFERRED_ALGORITHM:
        alt = max(preferred, key=lambda k: searches[k].best_score_)
        if searches[best_key].best_score_ - searches[alt].best_score_ < config.TIE_TOLERANCE:
            print(f"Remis z {best_key} (różnica < {config.TIE_TOLERANCE}) - wybieramy {alt} ze względu na SHAP")
            best_key = alt
    best = searches[best_key].best_estimator_
    # Kalibracja i próg są dopasowane na predykcjach out-of-fold, czyli bez użycia zbioru testowego.
    oof = modeling.oof_predictions(best, X_train, y_train)
    calibration = modeling.fit_calibration(oof, y_train)
    # Próg na skalibrowanym ryzyku. Kalibracja zachowuje kolejność pacjentów, więc decyzje są te same co na surowym wyniku,
    # a próg można podać lekarzowi jako ryzyko w procentach (7,0%).
    threshold = modeling.choose_threshold(y_train, modeling.calibrate(oof, calibration))

    proba_raw = best.predict_proba(X_test)[:, 1]
    proba = modeling.calibrate(proba_raw, calibration)
    metrics = modeling.evaluate(y_test, proba, threshold)
    # Wynik Briera przed kalibracją pokazuje, ile daje kalibracja. Model z wagami klas zawyża ryzyko,
    # ponieważ w trakcie uczenia udar ważył tyle, jakby był znacznie częstszy.
    metrics["brier_uncalibrated"] = float(modeling.brier_score_loss(y_test, proba_raw))
    print(f"Wybrany model: {best_key[0]}, {best_key[1]} | kalibracja a={calibration['a']:.3f}, b={calibration['b']:.3f}"
          f" | próg ryzyka = {threshold:.3f}")
    print("Test: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items() if isinstance(v, float)))

    shap_test, base_value = explain.shap_values(best, X_test)
    # Wartość bazowa w skali skalibrowanej. Kalibracja jest liniowa w skali log-odds, więc wartości SHAP po kalibracji
    # to a * SHAP, a wartość bazowa to a * wartość_bazowa + b. Suma nadal daje wynik pacjenta.
    base_value = calibration["a"] * base_value + calibration["b"]

    # Zapisywany jest cały pipeline (uzupełnianie braków, kodowanie, model) razem z progiem, kalibracją i opisem.
    # Aplikacja wczytuje jeden plik i liczy wynik dokładnie tak samo jak przy treningu.
    bundle = {
        "pipeline": best,
        "threshold": threshold,          # próg na skalibrowanym ryzyku
        "calibration": calibration,
        "prevalence_train": float(y_train.mean()),
        "name": f"{best_key[0]} ({best_key[1]})",
        "base_value": base_value,
        "metrics_test": metrics,
        "cv_results": [
            {"model": n, "balancing": s,
             "cv_pr_auc": float(sr.best_score_),
             "cv_roc_auc": float(sr.cv_results_["mean_test_roc_auc"][sr.best_index_]),
             "best_params": {k.replace("model__", ""): (v if isinstance(v, (int, str, type(None))) else float(v))
                             for k, v in sr.best_params_.items()}}
            for (n, s), sr in searches.items()
        ],
        "global_importance": explain.global_importance(shap_test),
        # zakres wartości w danych treningowych - aplikacja ostrzega, gdy pacjent jest poza nim
        "feature_ranges": {
            c: {"min": float(X_train[c].min()), "max": float(X_train[c].max()),
                "p01": float(X_train[c].quantile(0.01)), "p99": float(X_train[c].quantile(0.99))}
            for c in config.NUM_COLS
        },
        "min_recall": config.MIN_RECALL,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    # Plik .json zawiera te same informacje bez pipeline'u. Można go przeczytać bez Pythona, np. żeby sprawdzić metryki.
    card = {k: v for k, v in bundle.items() if k != "pipeline"}
    out.with_suffix(".json").write_text(json.dumps(card, indent=2, ensure_ascii=False))
    print(f"Zapisano: {out} oraz {out.with_suffix('.json').name} ({time.time() - t0:.0f} s)")
    return bundle


def main():
    # Obsługa poleceń z wiersza poleceń, np. python -m strokeml.train --only XGBoost:wagi.
    parser = argparse.ArgumentParser(description="Trenowanie modelu ryzyka udaru (StrokeML)")
    parser.add_argument("--out", type=Path, default=config.MODEL_PATH, help="ścieżka zapisu modelu")
    parser.add_argument("--only", help="tylko jeden wariant, np. XGBoost:wagi")
    args = parser.parse_args()
    run(args.out, args.only)


if __name__ == "__main__":
    main()
