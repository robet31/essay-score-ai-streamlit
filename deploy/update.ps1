# Menarik commit terbaru dari GitHub lalu restart aplikasi bila ada perubahan.
# Dipanggil oleh Windows Task Scheduler setiap 5 menit.
$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectDir

$logDir = Join-Path $ProjectDir "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "update.log"

function Write-Log([string]$pesan) {
    $baris = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $pesan
    Add-Content -Path $log -Value $baris
}

try {
    $sebelum = (git rev-parse HEAD).Trim()
    git fetch --quiet origin main
    if ($LASTEXITCODE -ne 0) { throw "git fetch gagal" }

    $remote = (git rev-parse origin/main).Trim()
    if ($sebelum -eq $remote) {
        Write-Log "Tidak ada perubahan ($($sebelum.Substring(0,7)))"
        return
    }

    Write-Log "Update tersedia: $($sebelum.Substring(0,7)) -> $($remote.Substring(0,7))"
    git pull --ff-only --quiet origin main
    if ($LASTEXITCODE -ne 0) { throw "git pull gagal, cek konflik manual" }

    if (Get-Command pm2 -ErrorAction SilentlyContinue) {
        pm2 restart ruang-nilai-app 2>$null | Out-Null
        Write-Log "Aplikasi di-restart lewat PM2 dengan kode terbaru"
    } else {
        & (Join-Path $PSScriptRoot "start-app.ps1")
        Write-Log "Aplikasi dijalankan ulang dengan kode terbaru"
    }
}
catch {
    Write-Log ("GAGAL: " + $_.Exception.Message)
}
