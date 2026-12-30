#!/usr/bin/env python3
"""Live wake word detection test (PyAudio + OpenWakeWord).

Streams 16 kHz mono audio from the Reachy Mini Audio mic array, runs the
assistant's wake word model (hey_marvin), prints the score and exits when
the word is detected.

Usage:
    uv run python script/test_wakeword.py [--duration 30] [--threshold 0.5]

Say "hey marvin" near the robot while it runs.
"""
import argparse
import os
import time

import numpy as np
import pyaudio
from openwakeword.model import Model

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "hey_marvin.onnx")
CHUNK = 1280  # 80 ms @ 16 kHz — OpenWakeWord chunk size


def find_reachy_input(pa: pyaudio.PyAudio) -> int | None:
    """Return the PyAudio device index of the Reachy Mini Audio mic array."""
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if "reachy mini audio" in str(info["name"]).lower() and info["maxInputChannels"] > 0:
            return i
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=30.0, help="seconds to listen")
    parser.add_argument("--threshold", type=float, default=0.5, help="detection threshold")
    args = parser.parse_args()

    model = Model(wakeword_model_paths=[os.path.abspath(MODEL_PATH)])
    print(f"Loaded wake word model: {MODEL_PATH}")

    pa = pyaudio.PyAudio()
    dev_idx = find_reachy_input(pa)
    if dev_idx is None:
        raise SystemExit("Reachy Mini Audio input device not found")
    dev_name = pa.get_device_info_by_index(dev_idx)["name"]
    print(f"Using input device {dev_idx}: {dev_name}")

    # The mic array is stereo; OpenWakeWord wants mono. Try mono first,
    # fall back to stereo and use channel 0.
    channels = 1
    try:
        stream = pa.open(
            format=pyaudio.paInt16, channels=1, rate=16000,
            input=True, input_device_index=dev_idx, frames_per_buffer=CHUNK,
        )
    except Exception:
        channels = 2
        stream = pa.open(
            format=pyaudio.paInt16, channels=2, rate=16000,
            input=True, input_device_index=dev_idx, frames_per_buffer=CHUNK,
        )
    print(f"Stream open ({channels} ch) — listening, say \"hey marvin\"...")

    start = time.time()
    best = 0.0
    chunks_per_sec = int(16000 / CHUNK)
    try:
        n = 0
        while time.time() - start < args.duration:
            raw = stream.read(CHUNK, exception_on_overflow=False)
            data = np.frombuffer(raw, dtype=np.int16)
            if channels == 2:
                data = data[0::2]
            model.predict(data)
            score = list(model.prediction_buffer["hey_marvin"])[-1]
            best = max(best, score)

            if score >= args.threshold:
                print(f"\n*** WAKE WORD DETECTED (score {score:.3f}) after {time.time() - start:.1f}s ***")
                break
            n += 1
            if n % chunks_per_sec == 0:
                print(f"  [{time.time() - start:4.0f}s] score {score:.3f} (best {best:.3f})")
        else:
            print(f"\nTimeout after {args.duration:.0f}s — best score was {best:.3f}")
    finally:
        stream.close()
        pa.terminate()
        print(f"Peak level check: best score {best:.3f} (threshold {args.threshold})")


if __name__ == "__main__":
    main()
