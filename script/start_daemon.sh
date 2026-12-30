#!/bin/bash
# Start the reachy-mini daemon (runs in the foreground; run in another
# terminal or background it). Connect clients via ReachyMini(media_backend="local").
#
# The daemon logs a webrtcsink ERROR on the Pi 5 — its WebRTC media server
# needs a Rust GStreamer plugin unavailable for ARM64 in apt. This is
# harmless for us: LOCAL backend audio runs client-side via GStreamer, and
# the daemon still serves motors/status. (Only remote/WebRTC streaming
# clients would care.)

# Robot speaker volume — everything (wake/sleep chimes, emotion sounds,
# conversation voice) plays through the Reachy Mini Audio card's PCM control.
# Card number can shift between boots, so find it by name.
SPEAKER_PCM_LEVEL=45  # 0-60; 45 = -15 dB (was 37/-23 dB, "a little quiet")
CARD=$(aplay -l 2>/dev/null | grep -m1 "Reachy Mini Audio" | sed -E 's/card ([0-9]+).*/\1/')
if [ -n "$CARD" ]; then
    amixer -c "$CARD" set PCM "$SPEAKER_PCM_LEVEL" unmute >/dev/null
fi

uv run reachy-mini-daemon
