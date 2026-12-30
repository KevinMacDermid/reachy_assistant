#!/usr/bin/env python3
"""Exercise every reachy-mini call site main.py uses — no OpenAI.

Mirrors main.py's flow: connect (LOCAL media), sleep, wake-word listen
(say "hey marvin"), wake_up, emotion moves, speaker output (a
pitch-shifted tone through the ported send_audio_speaker), and the
mic->base64 loop (send_audio_openai against a fake connection).

Expect to hear: sleep sound, wake chime, two emotion moves with sounds,
a higher-pitched tone, then the sleep sound again.

Usage: uv run python script/test_behaviors.py
"""
import asyncio
import base64
import os
import sys
import time

import numpy as np
from reachy_mini import ReachyMini

# Make `src` / `tools` importable when run as `python script/test_behaviors.py`
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.audio import listen_for_wakeword, send_audio_openai, send_audio_speaker
from tools.emotions import EMOTION_MOVES

MOVE_GOTO_DURATION = 0.5


class FakeInputBuffer:
    """Stands in for conn.input_audio_buffer — the openai side is verified
    separately (script/test_realtime.py); here we just record the audio."""

    def __init__(self) -> None:
        self.chunks: list[np.ndarray] = []

    async def append(self, audio: str) -> None:
        self.chunks.append(np.frombuffer(base64.b64decode(audio), dtype=np.int16))


class FakeConn:
    def __init__(self) -> None:
        self.input_audio_buffer = FakeInputBuffer()


async def main() -> int:
    with ReachyMini(media_backend="local", automatic_body_yaw=True) as reachy:
        print("[1] connected (media_backend=local)")
        reachy.goto_sleep()
        print("[2] goto_sleep OK (sleep sound should have played)")

        reachy.media.start_recording()
        reachy.media.start_playing()

        print("[3] SAY 'HEY MARVIN' NOW (listening...)")
        t0 = time.time()
        await asyncio.to_thread(listen_for_wakeword, reachy)
        print(f"[3] wake word detected after {time.time() - t0:.1f}s")

        reachy.wake_up()
        print("[4] wake_up OK (wake sound + head roll)")

        # Emotion moves, exactly as main.py plays them
        for move_name in ("understanding1", "success1"):
            move = EMOTION_MOVES.get(move_name)
            await reachy.async_play_move(move, initial_goto_duration=MOVE_GOTO_DURATION)
            print(f"[5] async_play_move {move_name} OK")

        # Speaker path: the ported send_audio_speaker with a fake queue.
        # Chunks arrive like main.py's event handler: int16, shape (-1, 1).
        speaker_queue: asyncio.Queue = asyncio.Queue()
        stop_event = asyncio.Event()
        rate = 24000
        t = np.arange(rate) / rate
        tone = (0.4 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16).reshape(-1, 1)
        for i in range(0, len(tone), 2400):
            speaker_queue.put_nowait(tone[i:i + 2400])
        speaker_queue.put_nowait(None)
        await send_audio_speaker(reachy, stop_event, speaker_queue)
        print("[6] send_audio_speaker OK (pitch-shifted tone should have played)")

        # Mic -> OpenAI path with a fake connection
        fake = FakeConn()
        sender = asyncio.create_task(send_audio_openai(reachy, stop_event, fake))
        print("[7] capturing mic for 4s — MAKE SOME NOISE")
        await asyncio.sleep(4)
        stop_event.set()
        try:
            await asyncio.wait_for(sender, timeout=5)
        except asyncio.TimeoutError:
            sender.cancel()
        if fake.input_audio_buffer.chunks:
            audio = np.concatenate(fake.input_audio_buffer.chunks)
            peak = int(np.max(np.abs(audio))) if audio.size else 0
            print(f"[7] send_audio_openai OK ({len(fake.input_audio_buffer.chunks)} blocks, "
                  f"{audio.size} samples @24k, peak {peak})")
        else:
            print("[7] send_audio_openai FAIL — no blocks appended")

        reachy.media.stop_recording()
        reachy.media.stop_playing()

        reachy.goto_sleep()
        print("[8] cleanup OK (sleep sound again)")

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
