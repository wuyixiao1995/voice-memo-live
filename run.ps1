$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Real-time Transcription" -ForegroundColor White
Write-Host "  Log: mic_gui.log" -ForegroundColor DarkGray
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

try {
    & "C:\Users\fox\AppData\Local\Programs\Python\Python311\python.exe" mic_gui.py
}
catch {
    Write-Host "Error: $_" -ForegroundColor Red
    Write-Host ""
    if (Test-Path mic_gui.log) {
        Write-Host "--- Last 20 log lines ---" -ForegroundColor Yellow
        Get-Content mic_gui.log -Tail 20
    }
}
finally {
    Write-Host ""
    Write-Host "Program exited." -ForegroundColor DarkGray
}
