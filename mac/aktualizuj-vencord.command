#!/bin/bash
# Kopiuje wtyczkę do źródeł Vencorda i buduje go od nowa. Z "--pull" najpierw aktualizuje Vencorda.
# Potem w Discordzie naciśnij Cmd+R.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/Vencord"
if [ "${1:-}" = "--pull" ]; then
    git pull --ff-only
    npx -y pnpm install --frozen-lockfile
fi
mkdir -p src/userplugins
rm -rf src/userplugins/vcTlumacz
cp -R "$ROOT/wtyczka/vcTlumacz" src/userplugins/
npx -y pnpm build
echo "Gotowe. W Discordzie naciśnij Cmd+R, żeby przeładować."
