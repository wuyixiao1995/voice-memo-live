@echo off
setlocal
cd /d "%~dp0"
set "VOICE_MEMO_ENGINE=qwen3"
echo Starting voice-memo-live with Qwen3-ASR-0.6B (local) ...
"C:\Users\fox\AppData\Local\Programs\Python\Python311\python.exe" mic_gui.py
endlocal
