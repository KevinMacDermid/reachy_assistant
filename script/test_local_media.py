#!/usr/bin/env python3
"""Test the reachy-mini 1.16 LOCAL media backend (SDK-owned audio).

Checks whether the old code's coupling (audio via reachy.media.*) survives
the port: start_recording + get_audio_sample, get_DoA, speaker playback
via push_audio_sample. Requires the daemon running WITH media (not
--no-media).

Usage: uv run python script/test_local_media.py
"""
import math
import time

import numpy as np
from reachy_mini import ReachyMini


def main() -> None:
    with ReachyMini(media_backend="local") as reachy:
        print("connected; media backend:", reachy._media_backend)

        # --- mic ---
        in_rate = reachy.media.get_input_audio_samplerate()
        in_ch = reachy.media.get_input_channels()
        print(f"input: {in_rate} Hz, {in_ch} ch")

        reachy.media.start_recording()
        print("recording 3s from mic (make some noise)...")
        chunks = []
        deadline = time.time() + 3
        while time.time() < deadline:
            chunk = reachy.media.get_audio_sample()
            if chunk is not None:
                chunks.append(chunk)
            else:
                time.sleep(0.02)
        reachy.media.stop_recording()

        if not chunks:
            raise SystemExit("FAIL: no audio samples received")
        first = chunks[0]
        all_audio = np.concatenate(chunks, axis=0) if chunks[0].ndim else np.hstack(chunks)
        peak = float(np.max(np.abs(all_audio)))
        print(f"samples: {len(chunks)} chunks, dtype={first.dtype}, shape={first.shape}, "
              f"total={all_audio.size}, peak={peak:.4f}")
        if peak == 0:
            print("VERDICT: MIC SILENT (zero-audio failure mode)")
        else:
            print("VERDICT: MIC OK")

        # --- DoA ---
        try:
            doa = reachy.media.get_DoA()
            print(f"DoA: {doa}")
        except Exception as e:
            print(f"DoA: not available ({e})")

        # --- speaker ---
        out_rate = reachy.media.get_output_audio_samplerate()
        out_ch = reachy.media.get_output_channels()
        print(f"output: {out_rate} Hz, {out_ch} ch")

        dur = 1.5
        t = np.arange(int(out_rate * dur)) / out_rate
        tone = (0.25 * np.sin(2 * math.pi * 440 * t)).astype(np.float32)
        if out_ch == 2:
            tone = np.stack([tone, tone], axis=1)

        reachy.media.start_playing()
        reachy.media.push_audio_sample(tone)
        print("pushed 440 Hz tone to speaker")
        time.sleep(dur + 0.5)
        reachy.media.stop_playing()
        print("VERDICT: SPEAKER OK (if you heard the tone)")


if __name__ == "__main__":
    main()
