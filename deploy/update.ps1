# Menarik commit terbaru dari GitHub lalu restart aplikasi bila ada perubahan.
# Logika sebenarnya ada di tools/auto_update.py (dipakai juga oleh PM2),
# supaya perilaku manual dan otomatis selalu sama.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

python (Join-Path $root "tools\auto_update.py")
