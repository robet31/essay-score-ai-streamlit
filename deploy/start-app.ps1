# Menjalankan aplikasi Ruang Nilai di laptop ini (port 8506).
# Dipakai manual maupun oleh penjadwal Windows.
$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $PSScriptRoot
$Port = 8506
$LogDir = Join-Path $ProjectDir "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = Join-Path $LogDir "app.log"

# Hentikan proses yang masih memakai port ini supaya tidak bentrok.
$existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
foreach ($conn in $existing) {
    if ($conn.OwningProcess) {
        Stop-Process -Id $conn.OwningProcess -Force -ErrorAction SilentlyContinue
    }
}
Start-Sleep -Seconds 2

$python = (Get-Command python -ErrorAction Stop).Source
$args = @(
    "-m", "streamlit", "run", "app.py",
    "--server.headless", "true",
    "--server.port", "$Port",
    "--browser.gatherUsageStats", "false"
)
Start-Process -FilePath $python -ArgumentList $args -WorkingDirectory $ProjectDir -WindowStyle Hidden -RedirectStandardOutput $LogFile -RedirectStandardError "$LogFile.err"

# Tunggu sampai server benar-benar siap.
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Seconds 2
    try {
        $r = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$Port/_stcore/health" -TimeoutSec 3
        if ($r.StatusCode -eq 200) {
            Write-Output "Aplikasi siap di http://127.0.0.1:$Port"
            exit 0
        }
    } catch { }
}
Write-Output "Aplikasi belum merespons, cek $LogFile"
exit 1
