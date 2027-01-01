#!/bin/bash
# Install Marvin as a systemd service that starts on boot (running as kevin).
#
# Installs:
#   - script/marvin.service  -> /etc/systemd/system/ (supervisor as user kevin)
#   - script/sudoers-marvin  -> /etc/sudoers.d/marvin (NOPASSWD for the USB
#     reset script only — the zero-audio recovery path)
#   - script/asoundrc        -> /home/kevin/.asoundrc (pins the SDK's
#     GStreamer pipeline to ALSA; no PipeWire session exists under systemd)
#
# Usage: sudo ./script/install_service.sh
set -e

if [[ $EUID -ne 0 ]]; then
    echo "Run with sudo: sudo $0" >&2
    exit 1
fi

cd "$(dirname "$0")/.."

# Validate sudoers syntax BEFORE installing (a broken sudoers file locks
# out sudo entirely)
visudo -cf script/sudoers-marvin

cp script/marvin.service /etc/systemd/system/marvin.service
cp script/sudoers-marvin /etc/sudoers.d/marvin
chmod 0440 /etc/sudoers.d/marvin
cp script/asoundrc /home/kevin/.asoundrc
chown kevin:kevin /home/kevin/.asoundrc

systemctl daemon-reload
systemctl enable marvin.service

echo "Installed and enabled (starts on boot, runs as kevin)."
echo "  start now:     sudo systemctl start marvin"
echo "  stop:          sudo systemctl stop marvin   (robot goes to sleep)"
echo "  status/logs:   journalctl -u marvin -f"
echo ""
echo "NOTE: stop any manually-running daemon/main.py first (the supervisor"
echo "wants the motor port and audio devices)."
