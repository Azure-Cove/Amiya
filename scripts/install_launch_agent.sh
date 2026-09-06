#!/usr/bin/env bash
# 把 Amiya 注册为 macOS 开机自启（launchd）。尚未在 Mac mini 上验证，使用前请检查路径。
#
# 用法：bash scripts/install_launch_agent.sh
# 卸载：launchctl unload ~/Library/LaunchAgents/com.amiya.agent.plist && rm 同一文件

set -e
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PLIST="$HOME/Library/LaunchAgents/com.amiya.agent.plist"

cat > "$PLIST" <<PLIST_EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.amiya.agent</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>${PROJECT_DIR}/scripts/start.sh</string>
  </array>
  <key>WorkingDirectory</key><string>${PROJECT_DIR}</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>${PROJECT_DIR}/logs/launchd.out.log</string>
  <key>StandardErrorPath</key><string>${PROJECT_DIR}/logs/launchd.err.log</string>
</dict>
</plist>
PLIST_EOF

launchctl unload "$PLIST" 2>/dev/null || true
launchctl load "$PLIST"
echo "已安装：$PLIST"
