#!/usr/bin/env bash
# Kopia zapasowa bazy zapisywana do pliku app/db/backup/strokeml_<data>.dump.
# Uruchomienie z katalogu app/, gdy działają kontenery (docker compose up):  ./db/backup.sh
#
# set -euo pipefail przerywa skrypt przy pierwszym błędzie, dzięki czemu nie powstanie niepełna kopia.
set -euo pipefail
# Przejście do katalogu app/ niezależnie od tego, skąd uruchomiono skrypt.
cd "$(dirname "$0")/.."
# Nazwa pliku zawiera datę i godzinę, dlatego kolejne kopie się nie nadpisują.
out="db/backup/strokeml_$(date +%Y%m%d_%H%M%S).dump"
# pg_dump działa wewnątrz kontenera bazy. Format custom jest spakowany i pozwala odtworzyć bazę poleceniem pg_restore.
docker compose exec -T db pg_dump -U strokeml -d strokeml --format=custom > "$out"
echo "Zapisano $out"
