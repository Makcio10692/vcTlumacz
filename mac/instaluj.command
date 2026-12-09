#!/bin/bash
# VC Tłumacz (macOS, M1–M4) – instalacja: Python + modele, BlackHole, Vencord z wtyczką.
# Można kliknąć dwa razy w Finderze albo uruchomić w Terminalu.
set -euo pipefail
MAC="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$MAC/.." && pwd)"

pytaj() { local odp; read -r -p "$1 [t/N] " odp; [[ "$odp" =~ ^[tTyY] ]]; }
koniec() { echo; read -r -p "Enter zamyka okno…"; }
trap koniec EXIT

echo "== VC Tłumacz – instalacja dla macOS =="

if [ "$(uname -m)" != "arm64" ]; then
    echo "! Ten Mac nie ma procesora Apple (M1–M4). Wersja MLX nie zadziała."
    exit 1
fi

# --- 1. Python ---------------------------------------------------------------
PY=""
for kandydat in python3.12 python3.13 python3.11 python3.10 python3; do
    if command -v "$kandydat" >/dev/null 2>&1; then
        if "$kandydat" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
            PY="$(command -v "$kandydat")"
            break
        fi
    fi
done
if [ -z "$PY" ]; then
    echo "! Potrzebny Python 3.10+ (systemowy python3 z macOS jest za stary)."
    echo "  Zainstaluj Homebrew (https://brew.sh), potem:  brew install python@3.12"
    exit 1
fi
echo "Python: $PY ($("$PY" --version))"

if [ ! -x "$MAC/pomocnik/.venv/bin/python" ]; then
    "$PY" -m venv "$MAC/pomocnik/.venv"
fi
"$MAC/pomocnik/.venv/bin/python" -m pip install --upgrade pip -q
echo "Instaluję biblioteki (MLX, Whisper, CTranslate2…) – kilka minut."
"$MAC/pomocnik/.venv/bin/python" -m pip install -r "$MAC/pomocnik/requirements.txt" -q

# --- 2. BlackHole ------------------------------------------------------------
if system_profiler SPAudioDataType 2>/dev/null | grep -qi blackhole; then
    echo "BlackHole: jest."
else
    echo "BlackHole (wirtualne urządzenie audio) nie jest zainstalowany."
    if command -v brew >/dev/null 2>&1 && pytaj "Zainstalować BlackHole 2ch przez Homebrew? (zapyta o hasło)"; then
        brew install --cask blackhole-2ch
    else
        echo "  Pobierz ręcznie: https://existential.audio/blackhole/ (wersja 2ch)"
    fi
    echo "  Po instalacji ustaw urządzenie wielowyjściowe – instrukcja w mac/README.md."
fi

# --- 3. Vencord ze źródeł z wtyczką ------------------------------------------
if ! command -v node >/dev/null 2>&1; then
    echo "! Brak Node.js 22+. Zainstaluj (brew install node) i uruchom ten skrypt ponownie."
    exit 1
fi
if [ ! -d "$ROOT/Vencord/.git" ]; then
    git clone --depth 1 https://github.com/Vendicated/Vencord.git "$ROOT/Vencord"
fi
cd "$ROOT/Vencord"
npx -y pnpm install --frozen-lockfile
"$MAC/aktualizuj-vencord.command"

# --- 4. Podmiana Vencorda w Discordzie ---------------------------------------
echo
echo "Ostatni krok: podmiana Vencorda w Discordzie (Discord się zrestartuje)."
echo "Jeśli macOS zablokuje zmianę Discorda: Ustawienia systemowe → Prywatność i ochrona →"
echo "Zarządzanie aplikacjami → włącz Terminal, i uruchom ten skrypt jeszcze raz."
if pytaj "Podmienić teraz?"; then
    npx -y pnpm inject
fi

echo
echo "Gotowe. Dalej: mac/README.md (BlackHole + Discord), potem start.command."
