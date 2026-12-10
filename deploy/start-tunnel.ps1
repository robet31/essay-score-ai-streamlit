# Menjalankan tunnel Cloudflare untuk ruangnilai.ravnxapii.dpdns.org.
# Token disimpan di luar repo: C:\Users\winar\cloudflared\ruang-nilai.token
$ErrorActionPreference = "Stop"

$tokenFile = "C:\Users\winar\cloudflared\ruang-nilai.token"
if (-not (Test-Path $tokenFile)) {
    throw "Token tunnel tidak ditemukan di $tokenFile"
}

# Tunnel lain di mesin ini memakai cloudflared juga, jadi jangan cek nama proses saja.
$sudahJalan = Get-CimInstance Win32_Process -Filter "Name='cloudflared.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine.Contains("ruang-nilai.token") }
if ($sudahJalan) {
    return
}

Start-Process -FilePath "cloudflared" `
    -ArgumentList @("tunnel", "run", "--token-file", $tokenFile) `
    -WindowStyle Hidden
