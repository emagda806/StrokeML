# StrokeML

Repozytorium do pracy "Zastosowanie metody SHAP do interpretacji wyników modelu przewidującego ryzyko udaru mózgu – budowa interfejsu dla lekarza".

## O projekcie

**Problem.** Model, który podaje tylko ryzyko udaru, jest dla lekarza trudny do oceny. Nie wiadomo, skąd wziął się wynik.
Projekt łączy model ryzyka udaru z metodą SHAP. Każda ocena pokazuje, które cechy pacjenta podniosły ryzyko, a które je obniżyły.

**Dane.** Publiczny zbiór z Kaggle ([fedesoriano/stroke-prediction-dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)):
5110 pacjentów, w tym 249 z udarem (4,9%). Silna nierównowaga klas wpływa na wybór metryk i progu decyzyjnego.

**Model.** Porównano regresję logistyczną, las losowy i XGBoost. Każdy model sprawdzono w dwóch wariantach: z wagami klas i ze SMOTE.
Wybrany model to XGBoost z wagami klas i kalibracją Platta, dzięki której wynik można podać jako ryzyko w procentach.

**Wyniki na zbiorze testowym** (1022 pacjentów, 50 z udarem):

| ROC AUC | PR AUC | Czułość | Swoistość |
|:---:|:---:|:---:|:---:|
| 0,844 | 0,209 | 0,84 | 0,72 |

Przy częstości udaru 4,9% losowy model ma PR AUC około 0,05.
Według SHAP najważniejszą cechą jest wiek (80% średniego wpływu), a po nim BMI i poziom glukozy.

![Wartości SHAP dla zbioru testowego](reports/figures/rys_shap_beeswarm.png)

**Aplikacja.** Lekarz wpisuje dane z wywiadu i badań. Aplikacja pokazuje ryzyko, porównuje je z populacją referencyjną i wyjaśnia wynik wykresem kaskadowym SHAP.
Oceny zapisują się w bazie PostgreSQL. Można je wyeksportować w formacie FHIR.

![Karta wyniku w aplikacji](reports/figures/zrzut_aplikacji.png)

## Struktura projektu

```
.
├── data/
│   ├── raw/                  # dataset z Kaggle (fedesoriano/stroke-prediction-dataset)
│   └── processed/            # dane po preprocessingu (generowane przez notatnik 02)
├── notebooks/                # analiza krok po kroku - dokumentacja do pracy
│   ├── 01_eda.ipynb          #   opis zbioru, rozkłady, braki danych, korelacje
│   ├── 02_preprocessing.ipynb#   inżynieria cech, kodowanie, skalowanie, SMOTE
│   ├── 03_modeling.ipynb     #   LogReg / Random Forest / XGBoost, strojenie, metryki
│   ├── 04_shap.ipynb         #   interpretacja globalna i lokalna (SHAP)
│   └── 05_experiments.ipynb  #   eksperymenty sprawdzające, bez zmian w modelu końcowym
├── src/strokeml/             # ten sam pipeline jako pakiet Pythona
│   ├── config.py             #   ścieżki, kolumny, parametry
│   ├── data.py               #   wczytanie, czyszczenie, podział train/test
│   ├── features.py           #   kodowanie i preprocessing (też dla nowego pacjenta)
│   ├── modeling.py           #   modele, strojenie, próg decyzyjny, metryki
│   ├── explain.py            #   wartości SHAP i ich opis
│   ├── train.py              #   cały pipeline jednym poleceniem
│   ├── predict.py            #   ocena jednego pacjenta (używa jej aplikacja)
│   ├── bmi_flag.py           #   porównanie modelu z flagą braku BMI i bez niej (notatnik 03)
│   ├── ablation.py           #   porównanie modeli bez wybranych cech (notatnik 03)
│   └── figures.py            #   rysunki do pracy (rozdziały 3-5)
├── tests/                    # testy pipeline'u (pytest)
├── models/                   # model końcowy (strokeml_model.joblib + .json z metrykami)
├── reports/figures/          # rysunki do pracy (generowane przez strokeml.figures)
├── .devcontainer/            # konfiguracja GitHub Codespaces
├── app/                      # aplikacja webowa dla lekarza
│   ├── backend/              #   API (FastAPI)
│   ├── frontend/             #   interfejs (HTML/CSS/JS)
│   ├── db/init/              #   schemat bazy PostgreSQL
│   ├── db/backup.sh          #   kopia zapasowa bazy (restore.sh - odtworzenie)
│   ├── Dockerfile
│   └── docker-compose.yml
├── pyproject.toml
└── README.md
```

Notatniki opisują analizę i decyzje (z wykresami i wnioskami), a `src/strokeml` zawiera tę samą logikę w formie,
którą można uruchomić jednym poleceniem i z której korzysta aplikacja.
Notatnik 05 zawiera eksperymenty sprawdzające, np. uzupełnianie statusu palenia z uwzględnieniem nadciśnienia.
Nie zmieniają one modelu końcowego ani wyników opisanych w pracy.

## Jak uruchomić

### Najprościej: GitHub Codespaces

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/emagda806/StrokeML?quickstart=1)

Aplikacja uruchamia się w przeglądarce, bez instalowania czegokolwiek na własnym komputerze. Wymaga konta na GitHubie.
Po kliknięciu przycisku GitHub buduje oba kontenery (aplikacja i baza) i po 2-3 minutach otwiera aplikację.
Każda osoba dostaje własną kopię z własną bazą. Model końcowy jest w repozytorium, więc nie trzeba go trenować.
Aplikacja nie ma logowania, dlatego należy wpisywać tylko dane testowe.

### 1. Trening modelu

Model końcowy jest już w repozytorium. Trening jest potrzebny tylko po zmianie kodu lub zbioru danych.
Wymaga pliku `healthcare-dataset-stroke-data.csv` z Kaggle (fedesoriano/stroke-prediction-dataset) w folderze `data/raw/`.

```bash
pip install -e ".[dev]"
python -m strokeml.train          # ok. 1 min - zapisuje models/strokeml_model.joblib (+ .json z metrykami)
pytest                            # testy
```

### 2. Aplikacja (Docker)

Obraz kopiuje model końcowy z `models/strokeml_model.joblib`, więc nie trzeba go trenować.

```bash
cd app
docker compose up --build
```

- aplikacja: http://localhost:8000
- baza PostgreSQL (np. w DBeaver): `localhost:5433`, użytkownik / hasło / baza: `strokeml`

Przy pierwszym uruchomieniu baza sama tworzy tabelę ocen.
Oceny wykonane w aplikacji zapisują się w tabeli `assessments` razem z pełnym wyjaśnieniem SHAP.

```bash
./db/backup.sh                          # kopia bazy -> app/db/backup/strokeml_<data>.dump
./db/restore.sh db/backup/<plik>.dump   # odtworzenie
docker compose down                     # zatrzymanie (dane zostają w wolumenie)
docker compose down -v                  # zatrzymanie i usunięcie bazy
```

### 3. Rysunki do pracy

Wymaga danych z Kaggle w `data/raw/` (jak w kroku 1). Korzysta z modelu końcowego z repozytorium.

```bash
python -m strokeml.figures        # zapisuje 11 rysunków do reports/figures/
```

Rysunek architektury (`rys_architektura.png`, rozdział 6) to diagram wdrożenia UML z pracy.
Skrypt go nie tworzy i nie nadpisuje.

Na końcu skrypt wypisuje liczby używane w tekście pracy (liczność zbioru, metryki, udziały SHAP,
przykładowi pacjenci). Po podmianie zbioru danych: przetrenować model, uruchomić skrypt ponownie,
podmienić rysunki w pracy i zaktualizować fragmenty zaznaczone na żółto.
