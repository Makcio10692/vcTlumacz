#!/bin/bash
# VC Tłumacz (macOS) – uruchamia pomocnika. Można kliknąć dwa razy w Finderze.
cd "$(dirname "$0")/pomocnik" || exit 1

# Dozwolone języki (więcej = większe ryzyko pomyłek przy krótkich zdaniach). Pusto = wszystkie.
JEZYKI="de,en,pl"

if [ ! -x .venv/bin/python ]; then
    echo "Brak środowiska Pythona – najpierw uruchom instaluj.command"
    read -r -p "Enter zamyka okno…"
    exit 1
fi

.venv/bin/python tlumacz_mac.py --jezyki "$JEZYKI" "$@"
read -r -p "Enter zamyka okno…"
