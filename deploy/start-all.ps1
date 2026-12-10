# Dipakai saat logon: nyalakan aplikasi Streamlit + tunnel Cloudflare.
# Sejak 2026-12 proses dikelola PM2 (lihat ecosystem.config.cjs), jadi
# script ini hanya memastikan PM2 berjalan dan aplikasi online kembali.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot

if (Get-Command pm2 -ErrorAction SilentlyContinue) {
    Set-Location $root
    $status = (pm2 jlist 2>$null) | Out-String
    if ($status -match '"name":"ruang-nilai-app"') {
        pm2 restart ecosystem.config.cjs 2>$null | Out-Null
    } else {
        pm2 start ecosystem.config.cjs 2>$null | Out-Null
    }
    pm2 save 2>$null | Out-Null
    return
}

# Cadangan bila PM2 tidak terpasang.
& (Join-Path $PSScriptRoot "start-app.ps1")
& (Join-Path $PSScriptRoot "start-tunnel.ps1")
