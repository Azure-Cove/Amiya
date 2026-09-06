@echo off
rem 双击即可：启动 GSVI（如未运行）和 Amiya。逻辑都在 scripts\launch.py 里。
cd /d "%~dp0\.."
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
python scripts\launch.py %*
pause
