#!/bin/bash
# Install Marvin as a systemd service that starts on boot (as root).
#
# Usage: sudo ./script/install_service.sh
set -e

if [[ $EUID -ne 0 ]]; then
    echo "Run with sudo: sudo $0" >&2
    exit 1
fi

cd "$(dirname "$0")/.."
cp script/marvin.service /etc/systemd/system/marvin.service
systemctl daemon-reload
systemctl enable marvin.service

echo "Installed and enabled (starts on boot)."
echo "  start now:     sudo systemctl start marvin"
echo "  stop:          sudo systemctl stop marvin   (robot goes to sleep)"
echo "  status/logs:   journalctl -u marvin -f"
echo ""
echo "NOTE: stop any manually-running daemon/main.py first (the supervisor"
echo "wants the motor port and audio devices)."
