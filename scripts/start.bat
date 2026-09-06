@echo off
rem 在项目根目录启动 Amiya（Windows）
cd /d "%~dp0\.."
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set PYTHONPATH=src
python -m amiya.main
