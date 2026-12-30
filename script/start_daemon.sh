#!/bin/bash
# Start the reachy-mini daemon (runs in the foreground; run in another
# terminal or background it). Connect clients via ReachyMini(media_backend="local").
#
# The daemon logs a webrtcsink ERROR on the Pi 5 — its WebRTC media server
# needs a Rust GStreamer plugin unavailable for ARM64 in apt. This is
# harmless for us: LOCAL backend audio runs client-side via GStreamer, and
# the daemon still serves motors/status. (Only remote/WebRTC streaming
# clients would care.)
uv run reachy-mini-daemon
