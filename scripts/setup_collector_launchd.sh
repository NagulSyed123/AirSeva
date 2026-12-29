#!/usr/bin/env bash
# Safe macOS launchd collector helper — NEVER weakens TCC / Full Disk Access or SIP.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="$(cd "$PROJECT_DIR/.." && pwd)/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
fi

case "$PROJECT_DIR" in
  "$HOME/Desktop"*|"$HOME/Documents"*|"$HOME/Downloads"*)
    echo "BLOCKED (macOS TCC Protection): $PROJECT_DIR is inside a user-protected folder." >&2
    echo "Background launchd cannot read .venv/pyvenv.cfg or project files here without Full Disk Access." >&2
    echo "" >&2
    echo "Sanctioned options (zero security weakening):" >&2
    echo "  1. Run in a terminal session:" >&2
    echo "     $PYTHON_BIN $PROJECT_DIR/scripts/run_hourly_collector.py --loop --interval-sec 3600 --include-silam --log-prospective" >&2
    echo "  2. Relocate AirSeva outside Desktop/Documents/Downloads (e.g. ~/Projects/AirSeva), rebuild .venv, and re-run this script." >&2
    exit 1
    ;;
esac

PLIST_PATH="$HOME/Library/LaunchAgents/com.airseva.collector.plist"
mkdir -p "$PROJECT_DIR/data/ops_cache" "$HOME/Library/LaunchAgents"
cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>com.airseva.collector</string>
    <key>ProgramArguments</key>
    <array>
        <string>$PYTHON_BIN</string>
        <string>$PROJECT_DIR/scripts/run_hourly_collector.py</string>
        <string>--once</string>
        <string>--include-silam</string>
        <string>--log-prospective</string>
    </array>
    <key>WorkingDirectory</key><string>$PROJECT_DIR</string>
    <key>EnvironmentVariables</key>
    <dict><key>PYTHONUNBUFFERED</key><string>1</string></dict>
    <key>StartInterval</key><integer>3600</integer>
    <key>RunAtLoad</key><true/>
    <key>StandardOutPath</key><string>$PROJECT_DIR/data/ops_cache/collector.out.log</string>
    <key>StandardErrorPath</key><string>$PROJECT_DIR/data/ops_cache/collector.err.log</string>
</dict>
</plist>
EOF
launchctl unload "$PLIST_PATH" 2>/dev/null || true
launchctl load "$PLIST_PATH"
echo "Installed and loaded $PLIST_PATH"
