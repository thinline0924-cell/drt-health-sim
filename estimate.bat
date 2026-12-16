@echo off
chcp 65001 > nul
set PYTHONUTF8=1
cd /d "%~dp0"
echo 所要時間を見積もります（5〜10分）。
uv run python -m drtsim.experiment estimate %*
pause
