#!/usr/bin/env bash
# 启动 GSVI（如未运行）和 Amiya。逻辑都在 scripts/launch.py 里。
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
python scripts/launch.py "$@"
