@echo off
cd /d "%~dp0"
where ffmpeg || goto error
where ffprobe || goto error
py -3.12 -m venv .venv || goto error
.venv\Scripts\python -m pip install -r requirements.txt || goto error
echo CPU library installed. For GPU training use Ubuntu via WSL2 as described in README.md.
pause
exit /b
:error
echo Install Python 3.12 and FFmpeg first. See README.md.
pause
exit /b 1
