@echo off
chcp 65001 > nul
set PYTHONUTF8=1
cd /d "%~dp0"
echo 実験を回します。止めるときは Ctrl+C。もう一度これを開くと続きから回します。
uv run python -m drtsim.experiment run %*
pause
