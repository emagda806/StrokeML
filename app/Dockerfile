# Obraz aplikacji kalkulatora. Obraz zawiera wszystko, co potrzebne do uruchomienia aplikacji:
# Pythona, biblioteki, pakiet strokeml, wytrenowany model oraz pliki backendu i interfejsu.
# Kontekstem budowania jest katalog główny repozytorium (ustawiony w docker-compose.yml),
# ponieważ obraz potrzebuje plików spoza katalogu app/.

# Obraz bazowy: Python 3.12 w wersji z minimalnym zestawem pakietów systemowych.
FROM python:3.12-slim

# Python nie zapisuje plików .pyc, a komunikaty pojawiają się w logach od razu, bez buforowania.
# Zmienne STROKEML_* wskazują pakietowi strokeml położenie danych i modelu wewnątrz kontenera.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STROKEML_DATA=/srv/data/raw/healthcare-dataset-stroke-data.csv \
    STROKEML_MODEL=/srv/models/strokeml_model.joblib

WORKDIR /srv

# 1. Pakiet strokeml i biblioteki aplikacji. Ten krok jest przed kopiowaniem kodu aplikacji,
#    dlatego Docker nie instaluje bibliotek ponownie, gdy zmienia się tylko interfejs.
COPY pyproject.toml ./
COPY src ./src
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir . -r app/requirements.txt

# 2. Model wytrenowany lokalnie poleceniem python -m strokeml.train, ten sam, który opisuje praca.
#    Model nie jest trenowany w obrazie, ponieważ XGBoost na Linuksie liczy minimalnie inaczej niż na macOS.
#    Przy bardzo zbliżonych wariantach zmieniało to wybrane hiperparametry, a więc i model.
COPY models/strokeml_model.joblib models/strokeml_model.json models/

# 3. Kod aplikacji: backend i pliki interfejsu.
COPY app/backend app/backend
COPY app/frontend app/frontend

# Aplikacja nasłuchuje na porcie 8000. Serwer uvicorn uruchamia obiekt app z pliku app/backend/main.py.
# Adres 0.0.0.0 pozwala łączyć się z aplikacją spoza kontenera.
EXPOSE 8000
CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
