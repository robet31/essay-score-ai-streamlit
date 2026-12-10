# Mendaftarkan otomatisasi:
#   1. Scheduled Task "RuangNilai-Update" -> cek GitHub tiap 5 menit, pull + restart bila ada commit baru
#   2. Shortcut di folder Startup -> saat logon nyalakan Streamlit + tunnel Cloudflare
#      (folder Startup dipakai karena trigger AtLogOn butuh hak admin)
$ErrorActionPreference = "Stop"
$deployDir = $PSScriptRoot
$powershell = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"

function New-Aksi([string]$script) {
    New-ScheduledTaskAction -Execute $powershell `
        -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`"" `
        -WorkingDirectory $deployDir
}

$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 30)

$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive -RunLevel Limited

$updateAction = New-Aksi (Join-Path $deployDir "update.ps1")
$updateTrigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes 5) `
    -RepetitionDuration (New-TimeSpan -Days 3650)
Register-ScheduledTask -TaskName "RuangNilai-Update" -Action $updateAction `
    -Trigger $updateTrigger -Settings $settings -Principal $principal `
    -Description "Cek update GitHub Ruang Nilai tiap 5 menit" -Force | Out-Null
Write-Host "OK  RuangNilai-Update (tiap 5 menit)"

$startup = [Environment]::GetFolderPath("Startup")
$shortcutPath = Join-Path $startup "RuangNilai.lnk"
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $powershell
$shortcut.Arguments = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$(Join-Path $deployDir 'start-all.ps1')`""
$shortcut.WorkingDirectory = $deployDir
$shortcut.WindowStyle = 7
$shortcut.Description = "Nyalakan Ruang Nilai + tunnel Cloudflare"
$shortcut.Save()
Write-Host "OK  Shortcut startup: $shortcutPath"
