# Dipakai saat logon: nyalakan aplikasi Streamlit lalu tunnel Cloudflare.
$ErrorActionPreference = "Continue"
$root = $PSScriptRoot

& (Join-Path $root "start-app.ps1")
& (Join-Path $root "start-tunnel.ps1")
