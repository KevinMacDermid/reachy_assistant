#!/bin/bash
# Install system dependencies needed to build reachy-mini's Python deps on
# the Raspberry Pi 5 (fresh setup / port from the old laptop).
#
# Run with sudo:
#   sudo ./script/install_system_deps.sh
#
# - libcairo2-dev, libgirepository1.0-dev: build headers for pycairo/pygobject
#   (pulled in by reachy-mini >= 1.16 on Linux)
# - gir1.2-gstreamer-1.0, gir1.2-gst-plugins-base-1.0: GStreamer typelibs
#   that PyGObject binds to (Gst, GstApp, GstPbutils)
# - pkg-config: lets the build find the headers above
# - portaudio19-dev: needed to build pyaudio (wake word audio input)
set -e

if [[ $EUID -ne 0 ]]; then
    echo "This script must be run as root (try: sudo $0)" >&2
    exit 1
fi

apt update
apt install -y \
    libcairo2-dev \
    libgirepository1.0-dev \
    gir1.2-gstreamer-1.0 \
    gir1.2-gst-plugins-base-1.0 \
    pkg-config \
    portaudio19-dev

echo
echo "Done. System dependencies installed."
echo "Next: uv pip install reachy-mini --python reachy_mini_env/bin/python"
