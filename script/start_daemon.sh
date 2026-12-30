#!/bin/bash
# Start the reachy-mini daemon (runs in the foreground; run in another
# terminal or background it). Connect clients via ReachyMini(media_backend="no_media").
#
# --no-media: the daemon's WebRTC media server can't start on the Pi 5
# (GStreamer webrtcsink rust plugin is missing). The assistant does its own
# audio via PyAudio, so this is fine; drop the flag if/when camera or
# face-tracking via the SDK is wanted.
uv run reachy-mini-daemon --no-media
