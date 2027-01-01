#!/bin/bash
# Record a few seconds from the Reachy Mini Audio mic array and check levels.
#
# Talk or make some noise near the robot while it records.
# If peak is 0, the mic is streaming digital silence — the "zero audio"
# failure mode. Remedy: sudo ./script/reset_reachy_usb.sh (restart daemon
# afterwards), or power-cycle the robot.
#
# Usage: ./script/print_audio_sample.sh
set -e

CARD=$(arecord -l 2>/dev/null | grep -m1 "Reachy Mini Audio" | sed -E 's/card ([0-9]+).*/\1/')
if [[ -z "$CARD" ]]; then
    echo "Reachy Mini Audio card not found (check: arecord -l)" >&2
    exit 1
fi

echo "Recording 4s from Reachy Mini Audio (hw:$CARD,0) — make some noise..."
arecord -D plughw:$CARD,0 -d 4 -f S16_LE -r 16000 -c 2 /tmp/reachy_mic_test.wav

python3 - <<'EOF'
import array
import math
import wave

w = wave.open("/tmp/reachy_mic_test.wav")
frames = array.array("h", w.readframes(w.getnframes()))
peak = max(abs(x) for x in frames)
rms = math.sqrt(sum(x * x for x in frames) / len(frames))
print(f"samples: {len(frames)}  peak: {peak}  rms: {rms:.1f}")
if peak == 0:
    print("VERDICT: SILENT — zero-audio failure mode. Try script/reset_reachy_usb.sh")
else:
    print("VERDICT: capturing audio OK")
EOF
