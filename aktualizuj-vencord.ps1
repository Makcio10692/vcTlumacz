# Kopiuje wtyczkę do źródeł Vencorda i buduje go od nowa.
# Uruchom po zmianach we wtyczce albo żeby zaktualizować Vencorda (-Pull), potem zrestartuj Discorda (Ctrl+R).
param([switch]$Pull)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Set-Location "$root\Vencord"
if ($Pull) {
    git pull --ff-only
    npx -y pnpm install --frozen-lockfile
}
New-Item -ItemType Directory -Force "src\userplugins" | Out-Null
Copy-Item -Recurse -Force "$root\wtyczka\vcTlumacz" "src\userplugins\"
npx -y pnpm build
Write-Host "Gotowe. W Discordzie nacisnij Ctrl+R, zeby przeladowac." -ForegroundColor Green
