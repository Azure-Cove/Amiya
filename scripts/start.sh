#!/usr/bin/env bash
# 在项目根目录启动 Amiya（macOS / Linux）
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
export PYTHONPATH=src
python -m amiya.main
