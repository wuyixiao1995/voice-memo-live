# Whisper 实时转写 - PowerShell 启动脚本
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Whisper 实时转写" -ForegroundColor White
Write-Host "  模型: base int8 | 日志: mic_gui.log" -ForegroundColor DarkGray
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

try {
    python mic_gui.py
}
catch {
    Write-Host "运行失败: $_" -ForegroundColor Red
    Write-Host ""
    if (Test-Path mic_gui.log) {
        Write-Host "--- 日志最后 20 行 ---" -ForegroundColor Yellow
        Get-Content mic_gui.log -Tail 20
    }
}
finally {
    Write-Host ""
    Write-Host "程序已退出。" -ForegroundColor DarkGray
}
