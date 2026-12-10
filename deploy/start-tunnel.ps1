# Menjalankan tunnel Cloudflare untuk ruangnilai.ravnxapii.dpdns.org.
# Token disimpan di luar repo: C:\Users\winar\cloudflared\ruang-nilai.token
$ErrorActionPreference = "Stop"

$tokenFile = "C:\Users\winar\cloudflared\ruang-nilai.token"
if (-not (Test-Path $tokenFile)) {
    throw "Token tunnel tidak ditemukan di $tokenFile"
}

if (Get-Process -Name cloudflared -ErrorAction SilentlyContinue) {
    return
}

Start-Process -FilePath "cloudflared" `
    -ArgumentList @("tunnel", "run", "--token-file", $tokenFile) `
    -WindowStyle Hidden
