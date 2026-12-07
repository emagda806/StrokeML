#!/usr/bin/env bash
# Odtworzenie bazy z kopii zapasowej:  ./db/restore.sh db/backup/strokeml_<data>.dump
# Uwaga: obecne tabele zostają zastąpione danymi z kopii.
set -euo pipefail
cd "$(dirname "$0")/.."
# Zapis ${1:?...} przerywa skrypt z komunikatem, gdy nie podano pliku kopii.
file="${1:?Podaj plik kopii, np. db/backup/strokeml_20261202_120000.dump}"
# --clean --if-exists usuwa istniejące tabele przed odtworzeniem, dzięki czemu dane się nie dublują.
docker compose exec -T db pg_restore -U strokeml -d strokeml --clean --if-exists < "$file"
echo "Odtworzono bazę z $file"
