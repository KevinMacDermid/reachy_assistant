#!/bin/bash
# Reset the Reachy Mini's USB tree (motor serial, camera, mic array) by
# unbinding/rebinding the robot's internal Terminus hub.
#
# This is the Pi 5 equivalent of the old laptop's reset scripts. It is the
# remedy for the "zero audio" failure mode (mic array streaming digital
# silence, motors still fine) and for camera audio I/O errors.
#
# Usage:   sudo ./script/reset_reachy_usb.sh
# NOTE:    the motor-bus serial port drops and re-appears, so stop the
#          daemon first and restart it after (script/start_daemon.sh).
set -e

if [[ $EUID -ne 0 ]]; then
    echo "This script must be run as root (try: sudo $0)" >&2
    exit 1
fi

# Terminus FE1.1s hub inside the robot (carries CH343 serial, camera, audio)
VENDOR="1a40"
PRODUCT="0101"

HUB=""
for dev in /sys/bus/usb/devices/*; do
  if [[ -f "$dev/idVendor" && -f "$dev/idProduct" ]]; then
    if [[ "$(cat "$dev/idVendor")" == "$VENDOR" && "$(cat "$dev/idProduct")" == "$PRODUCT" ]]; then
      HUB=$(basename "$dev")
      break
    fi
  fi
done

if [[ -z "$HUB" ]]; then
    echo "Reachy USB hub (Terminus $VENDOR:$PRODUCT) not found. Is the robot plugged in?" >&2
    exit 1
fi

echo "Resetting Reachy USB hub at $HUB (serial + camera + audio)..."
echo "$HUB" > /sys/bus/usb/drivers/usb/unbind
sleep 2
echo "$HUB" > /sys/bus/usb/drivers/usb/bind
sleep 3   # let devices re-enumerate

echo "Done. Now restart the daemon: uv run ./script/start_daemon.sh"
