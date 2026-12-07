"""Rysunki do pracy (rozdziały 3-6) na podstawie zbioru danych i wytrenowanego modelu.

Użycie:  python -m strokeml.figures            # zapis do reports/figures/
         python -m strokeml.figures INNY_KATALOG

Korzysta z modelu końcowego (models/strokeml_model.joblib) i danych z Kaggle w data/raw/.
Po podmianie zbioru danych wystarczy przetrenować model (python -m strokeml.train) i uruchomić ten skrypt ponownie. Na końcu wypisuje liczby użyte w tekście
pracy (fragmenty zaznaczone na żółto), żeby łatwo je zaktualizować.

Styl jak w notatnikach: Times New Roman, odcienie szarości; wykresy SHAP w standardowych kolorach.
Wykresy w notatnikach są robocze, a ten skrypt tworzy wersje do pracy: z polskimi opisami osi,
przecinkiem dziesiętnym i jednolitym stylem. Każdy rysunek można odtworzyć jednym poleceniem.
"""

import sys
from pathlib import Path

import joblib
import matplotlib

# Tryb bez okna: rysunki są tylko zapisywane do plików, więc skrypt działa też na serwerze bez ekranu.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter
from scipy.stats import chi2_contingency
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score,
                             roc_curve)

from . import config, data, explain
from .features import encode_binary

# Odcienie szarości, ponieważ praca może być drukowana czarno-biało. Wartości to jasność od 0 (czarny) do 1 (biały).
GREY, DARK = "0.6", "0.2"
# Ustawienia matplotlib dla wszystkich rysunków: czcionka jak w tekście pracy, bez górnej i prawej osi,
# podziałki skierowane do środka. mathtext to czcionka wzorów, np. w opisach osi.
STYLE = {
    "font.family": "Times New Roman", "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "axes.grid": False,
    "xtick.direction": "in", "ytick.direction": "in", "legend.frameon": False,
    "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
}
# Polskie nazwy kolumn po kodowaniu, wyświetlane na wykresach SHAP.
COL_LABELS = {"age": "Wiek", "avg_glucose_level": "Glukoza", "bmi": "BMI",
              "hypertension": "Nadciśnienie", "heart_disease": "Choroba serca", "gender": "Płeć (mężczyzna)",
              "smoking_status_formerly smoked": "Palenie: w przeszłości", "smoking_status_never smoked": "Palenie: nigdy",
              "smoking_status_smokes": "Palenie: obecnie"}
BINARY = ["hypertension", "heart_disease", "gender"]


def pl(x: str) -> str:
    """Przecinek dziesiętny."""
    return x.replace(".", ",")


class Saver:
    """Zapis rysunku do pliku PNG.

    dpi=200 wystarcza do druku w rozmiarze strony. bbox_inches="tight" przycina puste marginesy.
    plt.close("all") zamyka rysunek po zapisie, żeby kolejne wykresy nie rysowały się na poprzednim.
    """

    def __init__(self, out: Path):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)

    def __call__(self, name: str):
        plt.savefig(self.out / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
        plt.close("all")


def eda_figures(raw: pd.DataFrame, save: Saver):
    """Rysunki z analizy danych (rozdział 3). Dane surowe, przed czyszczeniem, tak jak w notatniku 01."""
    # Rozkład zmiennej celu i odsetek udarów w grupach wiekowych. Nad słupkami liczby, żeby nie trzeba było
    # odczytywać ich z osi.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    counts = raw[config.TARGET].value_counts().sort_index().rename(index={0: "Brak udaru", 1: "Udar"})
    axes[0].bar(counts.index, counts.values, color=["0.75", "0.3"], edgecolor=DARK, linewidth=0.5)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v, pl(f"{v} ({v / len(raw):.1%})"), ha="center", va="bottom")
    axes[0].set_ylabel("Liczba pacjentów"); axes[0].set_title("a) Rozkład zmiennej celu")
    groups = pd.cut(raw.age, bins=[0, 18, 40, 60, 70, 120], labels=["0–18", "18–40", "40–60", "60–70", "70+"])
    rate = raw.groupby(groups, observed=True)[config.TARGET].mean() * 100
    axes[1].bar(rate.index.astype(str), rate.values, color=GREY, edgecolor=DARK, linewidth=0.5)
    for i, v in enumerate(rate.values):
        axes[1].text(i, v, pl(f"{v:.1f}"), ha="center", va="bottom")
    axes[1].set_xlabel("Grupa wiekowa [lata]"); axes[1].set_ylabel("Odsetek pacjentów z udarem [%]")
    axes[1].set_title("b) Odsetek udarów w grupach wiekowych")
    plt.tight_layout(); save("rys_eda_cel_wiek")

    # Choroby współistniejące i braki BMI. Odsetek udarów wśród pacjentów bez BMI pokazuje, że braki nie są losowe.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    r = pd.DataFrame({
        "Nadciśnienie": raw.groupby("hypertension")[config.TARGET].mean() * 100,
        "Choroba serca": raw.groupby("heart_disease")[config.TARGET].mean() * 100,
    }).rename(index={0: "Nie", 1: "Tak"})
    r.T.plot.bar(ax=axes[0], color=["0.75", "0.3"], edgecolor=DARK, linewidth=0.5, rot=0)
    axes[0].legend(title="Występuje"); axes[0].set_ylabel("Odsetek pacjentów z udarem [%]")
    axes[0].set_title("a) Choroby współistniejące")
    m = raw.groupby(raw.bmi.isna())[config.TARGET].mean() * 100
    axes[1].bar(["BMI podane", "Brak BMI"][:len(m)], m.values, color=["0.75", "0.3"][:len(m)], edgecolor=DARK, linewidth=0.5)
    for i, v in enumerate(m.values):
        axes[1].text(i, v, pl(f"{v:.1f}"), ha="center", va="bottom")
    axes[1].set_ylabel("Odsetek pacjentów z udarem [%]"); axes[1].set_title("b) Braki pomiaru BMI")
    plt.tight_layout(); save("rys_eda_choroby_bmi")

    # Rozkład glukozy i BMI oraz ich wartości u pacjentów z udarem i bez (dane surowe, przed czyszczeniem).
    # FuncFormatter zamienia kropkę na przecinek w opisach osi.
    comma = FuncFormatter(lambda v, _: pl(f"{v:g}"))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    panels = [("avg_glucose_level", "Średni poziom glukozy [mg/dL]", "a) Rozkład glukozy", "b) Poziom glukozy według występowania udaru"),
              ("bmi", "BMI [kg/m²]", "c) Rozkład BMI", "d) BMI według występowania udaru")]
    for row, (col, label, t_hist, t_box) in enumerate(panels):
        axes[row, 0].hist(raw[col].dropna(), bins=30, color=GREY, edgecolor="white")
        axes[row, 0].set_xlabel(label); axes[row, 0].set_ylabel("Liczba pacjentów"); axes[row, 0].set_title(t_hist)
        groups = [raw.loc[raw[config.TARGET] == k, col].dropna() for k in (0, 1)]
        box = axes[row, 1].boxplot(groups, widths=0.6, patch_artist=True,
                                   medianprops={"color": DARK}, flierprops={"markersize": 2, "markeredgecolor": DARK})
        for patch, colour in zip(box["boxes"], ["0.75", "0.3"]):
            patch.set(facecolor=colour, edgecolor=DARK, linewidth=0.8)
        # Na ciemnym pudełku grupy z udarem ciemna mediana byłaby niewidoczna, dlatego jest biała.
        box["medians"][1].set_color("white")
        axes[row, 1].set_xticks([1, 2], ["Brak udaru", "Udar"])
        axes[row, 1].set_ylabel(label); axes[row, 1].set_title(t_box)
    for ax in axes.flat:
        ax.yaxis.set_major_formatter(comma)
    plt.tight_layout(); save("rys_eda_glukoza_bmi")

    # Korelacja Spearmana (zmienne liczbowe i binarne) i V Craméra (zmienne kategoryczne) względem udaru.
    # Spearman zamiast Pearsona, ponieważ rozkłady glukozy i BMI są skośne, a Spearman porównuje tylko kolejność wartości.
    names = {"age": "Wiek", "hypertension": "Nadciśnienie", "heart_disease": "Choroba serca",
             "avg_glucose_level": "Glukoza", "bmi": "BMI", config.TARGET: "Udar", "gender": "Płeć",
             "ever_married": "Stan cywilny", "work_type": "Rodzaj pracy", "Residence_type": "Miejsce zamieszkania",
             "smoking_status": "Status palenia"}
    num = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi", config.TARGET]
    corr = raw[num].corr(method="spearman").iloc[1:, :-1]   # bez pustej przekątnej
    # Macierz korelacji jest symetryczna, dlatego pokazano tylko dolny trójkąt.
    corr = corr.where(np.tril(np.ones(corr.shape, dtype=bool)))

    def cramers_v(x, y):
        t = pd.crosstab(x, y)
        return np.sqrt(chi2_contingency(t)[0] / t.values.sum() / (min(t.shape) - 1))

    cats = ["gender", "hypertension", "heart_disease", "ever_married", "work_type", "Residence_type", "smoking_status"]
    cv = pd.Series({names[c]: cramers_v(raw[c], raw[config.TARGET]) for c in cats}).sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    im = axes[0].imshow(corr.to_numpy(dtype=float), cmap="Greys", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(corr.to_numpy(dtype=float)):
        if not np.isnan(v):
            axes[0].text(j, i, pl(f"{v:.2f}"), ha="center", va="center", color="white" if v > 0.5 else "black")
    axes[0].set_xticks(range(corr.shape[1]), [names[c] for c in corr.columns], rotation=45, ha="right")
    axes[0].set_yticks(range(corr.shape[0]), [names[c] for c in corr.index])
    for side in ("left", "bottom"):
        axes[0].spines[side].set_visible(False)
    axes[0].tick_params(length=0)
    fig.colorbar(im, ax=axes[0], shrink=0.8, label="Współczynnik korelacji Spearmana",
                 format=FuncFormatter(lambda v, _: pl(f"{v:.1f}")))
    axes[0].set_title("a) Korelacja Spearmana zmiennych liczbowych i binarnych")
    axes[1].barh(cv.index, cv.values, color=GREY, edgecolor=DARK, linewidth=0.5)
    for i, v in enumerate(cv.values):
        axes[1].text(v + 0.002, i, pl(f"{v:.2f}"), va="center")
    axes[1].xaxis.set_major_formatter(comma)
    axes[1].set_xlabel("V Craméra"); axes[1].set_title("b) Związek zmiennych kategorycznych z udarem")
    plt.tight_layout(); save("rys_eda_korelacje")


def model_figures(y_test, cal_p, threshold, save: Saver):
    """Rysunki wyników modelu na zbiorze testowym (rozdział 4): krzywe ROC i PR, macierz pomyłek, kalibracja."""
    # Linia odniesienia na krzywej PR to odsetek udarów. Tyle wynosi precyzja modelu, który zgaduje.
    prev = y_test.mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fpr, tpr, _ = roc_curve(y_test, cal_p)
    axes[0].plot(fpr, tpr, color="black", lw=1.3, label=pl(f"XGBoost (AUC = {roc_auc_score(y_test, cal_p):.3f})"))
    axes[0].plot([0, 1], [0, 1], "--", color=GREY, lw=1, label="Klasyfikator losowy")
    axes[0].set_xlabel("1 − swoistość (FPR)"); axes[0].set_ylabel("Czułość (TPR)")
    axes[0].set_title("a) Krzywa ROC"); axes[0].legend(loc="lower right")
    pr, rc, _ = precision_recall_curve(y_test, cal_p)
    axes[1].plot(rc, pr, color="black", lw=1.3, label=pl(f"XGBoost (AP = {average_precision_score(y_test, cal_p):.3f})"))
    axes[1].axhline(prev, ls="--", color=GREY, lw=1, label=pl(f"Klasyfikator losowy ({prev:.3f})"))
    axes[1].set_xlabel("Czułość (recall)"); axes[1].set_ylabel("Precyzja (precision)")
    axes[1].set_title("b) Krzywa precyzja–czułość"); axes[1].legend(loc="upper right")
    plt.tight_layout(); save("rys_roc_pr")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    # Macierz pomyłek przy progu modelu końcowego (7,0%). Górna granica skali szarości jest zawyżona (× 1,6),
    # żeby najciemniejsze pole nie było czarne i liczba pozostała czytelna.
    cm = confusion_matrix(y_test, (cal_p >= threshold).astype(int))
    axes[0].imshow(cm, cmap="Greys", vmin=0, vmax=cm.max() * 1.6)
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, cm[i, j], ha="center", va="center", fontsize=13)
    axes[0].set_xticks([0, 1], ["Brak udaru", "Udar"]); axes[0].set_yticks([0, 1], ["Brak udaru", "Udar"])
    axes[0].set_xlabel("Predykcja modelu"); axes[0].set_ylabel("Stan faktyczny"); axes[0].set_title("a) Macierz pomyłek")
    for s in axes[0].spines.values():
        s.set_visible(False)
    # Krzywa kalibracji: pacjenci podzieleni na 10 grup o rosnącym ryzyku (decyle). Dla każdej grupy średnie ryzyko
    # z modelu jest porównane z faktycznym odsetkiem udarów. Przy dobrej kalibracji punkty leżą na przekątnej.
    idx = np.clip(np.digitize(cal_p, np.quantile(cal_p, np.linspace(0, 1, 11))[1:-1]), 0, 9)
    xs = [cal_p[idx == k].mean() * 100 for k in range(10) if (idx == k).any()]
    ys = [y_test.values[idx == k].mean() * 100 for k in range(10) if (idx == k).any()]
    top = max(25, np.ceil(max(xs + ys) / 5) * 5)
    axes[1].plot(xs, ys, color="black", marker="o", ms=4, lw=1.2, label="Model po kalibracji")
    axes[1].plot([0, top], [0, top], ":", color=DARK, lw=1, label="Idealna kalibracja")
    axes[1].set_xlim(0, top); axes[1].set_ylim(0, top)
    axes[1].set_xlabel("Przewidywane ryzyko [%]"); axes[1].set_ylabel("Faktyczny odsetek udarów [%]")
    axes[1].set_title("b) Krzywa kalibracji (decyle ryzyka)"); axes[1].legend(loc="upper left")
    plt.tight_layout(); save("rys_macierz_kalibracja")
    return cm


def shap_figures(pipe, X_test, y_test, a, b, save: Saver):
    """Rysunki SHAP (rozdział 5): ważność cech, beeswarm, zależność od wartości cechy i dwa wykresy waterfall.

    Wartości SHAP są w skali logarytmu szans przed kalibracją, tak jak w notatniku 04.
    """
    values, base = explain.shap_values(pipe, X_test)
    X_prep = explain.transform(pipe, X_test)
    grouped = explain.group(values)
    imp = grouped.abs().mean().sort_values()
    share = imp / imp.sum() * 100
    labels = {**explain.GROUP_LABELS, "avg_glucose_level": "Glukoza"}

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh([labels.get(c, c) for c in imp.index], imp.values, color=GREY, edgecolor=DARK, linewidth=0.5)
    for i, (v, s) in enumerate(zip(imp.values, share.values)):
        ax.text(v, i, pl(f"  {v:.3f} ({s:.1f}%)"), va="center")
    ax.set_xlabel("Średnia wartość bezwzględna SHAP [logarytm szans]"); ax.set_xlim(0, imp.max() * 1.3)
    save("rys_shap_waznosc")

    # Wartości cech w oryginalnych jednostkach (przed standaryzacją). Na wykresie wiek w latach jest czytelniejszy
    # niż wiek po standaryzacji, np. 1,2.
    num = config.NUM_COLS
    disp = X_prep.copy()
    scaler = pipe.named_steps["prep"].named_transformers_["num"]
    scaler = scaler.named_steps["scaler"] if hasattr(scaler, "named_steps") else scaler   # starszy pipeline: imputer + scaler
    disp[num] = scaler.inverse_transform(X_prep[num])
    names = [COL_LABELS.get(c, c) for c in values.columns]
    expl = shap.Explanation(values=values.values, base_values=np.full(len(values), base), data=disp.values,
                            feature_names=names)
    shap.plots.beeswarm(expl, max_display=len(names), show=False, plot_size=(8, 4.8))
    plt.gca().set_xlabel("Wartość SHAP [logarytm szans] (wpływ na wynik modelu)")
    # Ostatnia oś rysunku to pasek kolorów wykresu beeswarm. Jego opisy są zamienione na polskie.
    cb = plt.gcf().axes[-1]
    cb.set_ylabel("Wartość cechy"); cb.set_yticklabels(["Niska", "Wysoka"])
    save("rys_shap_beeswarm")

    fig, axes = plt.subplots(1, len(num), figsize=(4 * len(num), 3.6), sharey=True)
    units = {"age": "Wiek [lata]", "avg_glucose_level": "Glukoza [mg/dL]", "bmi": "BMI [kg/m²]"}
    for ax, col in zip(np.atleast_1d(axes), num):
        ax.scatter(disp[col], values[col], s=6, color="0.3", alpha=0.6, linewidths=0)
        ax.axhline(0, color=GREY, lw=0.8, ls="--"); ax.set_xlabel(units.get(col, col))
    np.atleast_1d(axes)[0].set_ylabel("Wartość SHAP [logarytm szans]")
    plt.tight_layout(); save("rys_shap_zaleznosc")

    # Waterfall dla dwóch pacjentów z udarem: z najwyższym wynikiem modelu i z najniższym, czyli udarem,
    # którego model nie wykrył. Drugi przypadek pokazuje, czego model nie widzi.
    score = base + values.sum(axis=1).values
    pos = np.where(y_test.values == 1)[0]
    cases = {"trafny": pos[np.argmax(score[pos])], "przeoczony": pos[np.argmin(score[pos])]}
    # Wartości cech jako tekst do wykresu: tak/nie zamiast 0/1, „brak” dla BMI, które było uzupełnione.
    loc = disp.astype(object)
    for c in [c for c in loc if c in BINARY or c.startswith("smoking_status_")]:
        loc[c] = loc[c].map({0: "nie", 1: "tak", 0.0: "nie", 1.0: "tak"})
    loc.loc[X_test.bmi.isna().values, "bmi"] = "brak"
    for c in num:
        loc[c] = [v if isinstance(v, str) else round(float(v), 1) for v in loc[c]]
    expl_l = shap.Explanation(values=values.values, base_values=np.full(len(values), base), data=loc.values,
                              feature_names=names)
    patients = {}
    for name, i in cases.items():
        shap.plots.waterfall(expl_l[i], max_display=8, show=False)
        plt.gcf().set_size_inches(8, 4.4)
        ax = plt.gca()
        ax.set_yticks(ax.get_yticks(), [t.get_text().replace("other features", "pozostałe cechy")
                                        for t in ax.get_yticklabels()])
        save(f"rys_waterfall_{name}")
        top = {k: round(float(v), 2) for k, v in values.iloc[i].sort_values(key=abs, ascending=False).head(4).items()}
        patients[name] = {"dane": X_test.iloc[i].to_dict(), "wynik_log_odds": round(float(score[i]), 3),
                          "ryzyko": round(float(1 / (1 + np.exp(-(a * score[i] + b)))), 4), "najwieksze_SHAP": top}
    return share, patients


def architecture_figure(save: Saver):
    """Schemat architektury aplikacji (rozdział 6): przeglądarka, serwer, baza danych i plik modelu."""
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 10.3); ax.set_ylim(0, 4.2); ax.axis("off")

    def box(x, y, w, h, title, lines, fill="0.93"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fill, ec="0.2", lw=0.9))
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontweight="bold")
        ax.text(x + w / 2, y + h - 0.7, "\n".join(lines), ha="center", va="top", fontsize=10, linespacing=1.4)

    def arrow(x1, y, x2, label, both=True, below=False):
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="<->" if both else "->", color="0.2", lw=0.9))
        ax.text((x1 + x2) / 2, y - 0.15 if below else y + 0.15, label, ha="center",
                va="top" if below else "bottom", fontsize=9.5, style="italic")

    box(0.1, 1.0, 2.3, 2.6, "Przeglądarka lekarza",
        ["HTML, CSS, JavaScript", "formularz pacjenta", "karta wyniku", "wykres wkładów (SHAP)", "historia ocen"])
    box(3.8, 0.3, 2.7, 3.6, "Serwer aplikacji",
        ["Python, FastAPI, Uvicorn", "walidacja danych (Pydantic)", "przeliczenie jednostek i BMI",
         "model XGBoost + kalibracja", "wartości SHAP (TreeSHAP)", "eksport FHIR R4"], fill="0.86")
    box(7.9, 2.1, 2.2, 1.8, "PostgreSQL 17", ["historia ocen (JSONB)"])
    box(7.9, 0.3, 2.2, 1.4, "Plik modelu", ["pipeline + próg", "+ kalibracja (joblib)"], fill="white")
    arrow(2.45, 2.3, 3.75, "HTTP / JSON")
    arrow(6.55, 3.0, 7.85, "SQL")
    arrow(7.85, 1.0, 6.55, "odczyt\nprzy starcie", both=False, below=True)
    ax.add_patch(FancyBboxPatch((3.65, 0.12), 6.6, 3.95, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="none", ec="0.5", lw=0.8, ls="--"))
    ax.text(10.2, 4.12, "Docker Compose", ha="right", va="bottom", fontsize=9.5, color="0.35")
    save("rys_architektura")


def main(out: Path):
    # Ten sam podział danych co przy treningu, dlatego rysunki dotyczą tego samego zbioru testowego co wyniki w pracy.
    plt.rcParams.update(STYLE)
    save = Saver(out)
    raw = data.load_raw()
    _, X_test, _, y_test = data.split(data.clean(raw))
    X_test = encode_binary(X_test)
    bundle = joblib.load(config.MODEL_PATH)
    pipe, threshold = bundle["pipeline"], bundle["threshold"]
    a, b = bundle["calibration"]["a"], bundle["calibration"]["b"]

    eda_figures(raw, save)
    raw_p = pipe.predict_proba(X_test)[:, 1]
    # Kalibracja Platta, ten sam wzór co w modeling.calibrate. np.clip chroni przed logarytmem z zera.
    raw_p = np.clip(raw_p, 1e-12, 1 - 1e-12)
    cal_p = 1 / (1 + np.exp(-(a * np.log(raw_p / (1 - raw_p)) + b)))
    cm = model_figures(y_test, cal_p, threshold, save)
    share, patients = shap_figures(pipe, X_test, y_test, a, b, save)
    architecture_figure(save)

    print(f"Rysunki zapisane w {out}\n")
    # Liczby do tekstu pracy. Po zmianie danych lub modelu wystarczy przepisać je z tego wydruku.
    print("Liczby do tekstu pracy:")
    print(f"  zbiór: {len(raw)} pacjentów, udary: {int(raw[config.TARGET].sum())} ({raw[config.TARGET].mean():.1%})")
    print(f"  test: {len(y_test)} pacjentów, udary: {int(y_test.sum())}")
    print(f"  ROC AUC {roc_auc_score(y_test, cal_p):.3f}, PR AUC {average_precision_score(y_test, cal_p):.3f}, "
          f"próg {threshold:.1%}, kalibracja a={a:.2f} b={b:.2f}")
    print(f"  macierz pomyłek [[TN, FP], [FN, TP]]: {cm.tolist()}")
    print("  udział w ważności SHAP [%]:", {k: round(float(v), 1) for k, v in share.sort_values(ascending=False).items()})
    for name, p in patients.items():
        print(f"  pacjent ({name}): {p}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else config.ROOT / "reports" / "figures")
