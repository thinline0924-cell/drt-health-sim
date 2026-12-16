@echo off
chcp 65001 > nul
set PYTHONUTF8=1
cd /d "%~dp0"
echo 画面を開きます。終わるときはこの黒い窓を閉じてください。
uv run python -m drtsim.app %*
pause
