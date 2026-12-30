#!/usr/bin/env python3
"""OpenAI Realtime API smoke test — no robot involved.

Replicates the exact call surface the old code uses (src/audio.py +
main.py) against the *installed* openai SDK and the *live* API, so we
can see what still works at runtime and which event names the API
actually emits today. Imports passing does not mean runtime passing.

Checkpoints:
  1. client.realtime.connect(model="gpt-realtime")
  2. conn.session.update(...) with the old VOICE-mode param structure
  3. input_audio_buffer.append + commit with synthetic PCM audio
  4. response.create -> audio deltas + transcript + response.done
  5. response.create -> function_call output (end_conversation tool)

Usage:  # needs .env with OPENAI_API_KEY
    uv run python script/test_realtime.py
"""
import asyncio
import base64
import os
import sys

import numpy as np
import openai
from dotenv import load_dotenv
from openai import AsyncOpenAI
from openai.types.realtime import (
    AudioTranscriptionParam,
    RealtimeAudioConfigInputParam,
    RealtimeAudioConfigOutputParam,
    RealtimeAudioConfigParam,
    RealtimeFunctionToolParam,
    RealtimeResponseCreateParamsParam,
    RealtimeSessionCreateRequestParam,
)
from openai.types.realtime.realtime_audio_formats_param import AudioPCM
from openai.types.realtime.realtime_audio_input_turn_detection_param import SemanticVad

load_dotenv()

SAMPLE_RATE = 24000
VOICE = "marin"
TRANSCRIPTION_MODEL = "gpt-4o-mini-transcribe-2025-12-15"
OVERALL_TIMEOUT = 120

# Event names the old code handles — we check which actually arrive.
OLD_EVENT_NAMES = [
    "error",
    "conversation.item.input_audio_transcription.partial",
    "conversation.item.input_audio_transcription.completed",
    "response.output_text.done",
    "response.audio.delta",
    "response.output_audio.delta",
    "response.output_audio_transcript.done",
    "response.done",
]


def get_session_config() -> RealtimeSessionCreateRequestParam:
    """The old code's VOICE-mode session config, verbatim structure."""
    tools = [
        RealtimeFunctionToolParam(
            name="end_conversation",
            description="Ends the conversation session",
            parameters={"type": "object", "properties": {}, "required": []},
            type="function",
        )
    ]
    return RealtimeSessionCreateRequestParam(
        type="realtime",
        output_modalities=["audio"],
        model=TRANSCRIPTION_MODEL,
        instructions="You are a smoke test. Follow instructions exactly.",
        tool_choice="auto",
        tools=tools,
        audio=RealtimeAudioConfigParam(
            input=RealtimeAudioConfigInputParam(
                format=AudioPCM(type="audio/pcm", rate=24000),
                transcription=AudioTranscriptionParam(model=TRANSCRIPTION_MODEL, language="en"),
                turn_detection=SemanticVad(type="semantic_vad", eagerness="low"),
            ),
            output=RealtimeAudioConfigOutputParam(
                format=AudioPCM(type="audio/pcm", rate=24000),
                voice=VOICE,
            ),
        ),
    )


async def run() -> int:
    checkpoints: list[tuple[str, bool, str]] = []
    seen_events: set[str] = set()
    audio_deltas = 0
    audio_ok = False
    function_call_seen = False
    transcript_done = False
    got_response_done = asyncio.Event()
    got_function_call = asyncio.Event()

    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    print(f"openai SDK: {openai.__version__}")

    async with client.realtime.connect(model="gpt-realtime") as conn:
        checkpoints.append(("1. connect", True, "gpt-realtime"))

        async def collect_events() -> None:
            nonlocal audio_deltas, audio_ok, function_call_seen, transcript_done
            async for event in conn:
                t = event.type
                seen_events.add(t)
                if t == "error":
                    print(f"  !! error event: {event.error}")
                    continue
                if t in ("response.audio.delta", "response.output_audio.delta"):
                    audio_deltas += 1
                    if not audio_ok:
                        data = base64.b64decode(event.delta)
                        audio_ok = len(data) > 0 and len(data) % 2 == 0
                        print(f"  audio delta decodes OK ({len(data)} bytes)")
                elif t in ("response.output_audio_transcript.done", "response.output_text.done"):
                    transcript_done = True
                    print(f"  transcript: {getattr(event, 'transcript', getattr(event, 'text', ''))!r}")
                elif t == "response.done":
                    out = event.response.output
                    for item in out:
                        if item.type == "function_call":
                            function_call_seen = True
                            print(f"  function_call: {item.name}({item.arguments})")
                    got_response_done.set()
                    if function_call_seen:
                        got_function_call.set()
                elif "transcription" in t:
                    print(f"  {t}: {getattr(event, 'transcript', '')!r}")

        collector = asyncio.create_task(collect_events())

        # 2. session.update with the old param structure
        try:
            await conn.session.update(session=get_session_config())
            checkpoints.append(("2. session.update", True, "accepted"))
        except Exception as e:
            checkpoints.append(("2. session.update", False, str(e)))
            await conn.close()
            return finish(checkpoints, seen_events, OLD_EVENT_NAMES)

        # 3. synthetic audio: 1.5s of quiet noise, append + commit
        try:
            rng = np.random.default_rng(42)
            pcm = (rng.standard_normal(int(1.5 * SAMPLE_RATE)) * 1500).astype(np.int16)
            b64 = base64.b64encode(pcm.tobytes()).decode()
            await conn.input_audio_buffer.append(audio=b64)
            await conn.input_audio_buffer.commit()
            checkpoints.append(("3. input_audio_buffer append+commit", True, "1.5s PCM sent"))
        except Exception as e:
            checkpoints.append(("3. input_audio_buffer append+commit", False, str(e)))

        # 4. force a spoken response
        await conn.response.create(
            response=RealtimeResponseCreateParamsParam(
                instructions="Say hello in one short sentence."
            )
        )
        try:
            await asyncio.wait_for(got_response_done.wait(), timeout=30)
            checkpoints.append(("4. response.create (speech)", audio_deltas > 0,
                                f"{audio_deltas} audio deltas, decodable={audio_ok}"))
        except asyncio.TimeoutError:
            checkpoints.append(("4. response.create (speech)", False, "no response.done within 30s"))

        # 5. force a function call
        await conn.response.create(
            response=RealtimeResponseCreateParamsParam(
                instructions="Call the end_conversation tool now."
            )
        )
        try:
            await asyncio.wait_for(got_function_call.wait(), timeout=30)
            checkpoints.append(("5. response.create (function call)", True, "end_conversation received"))
        except asyncio.TimeoutError:
            checkpoints.append(("5. response.create (function call)", False,
                                f"no function_call; events so far: {sorted(seen_events)}"))

        collector.cancel()
        await conn.close()

    return finish(checkpoints, seen_events, OLD_EVENT_NAMES)


def finish(checkpoints, seen_events, old_names) -> int:
    print("\n=== CHECKPOINTS ===")
    all_ok = True
    for name, ok, detail in checkpoints:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  ({detail})")
        all_ok &= ok
    print("\n=== event types seen (live API ground truth) ===")
    for t in sorted(seen_events):
        print(f"  {t}")
    print("\n=== old-code event names: seen / missing ===")
    for t in old_names:
        print(f"  {'SEEN  ' if t in seen_events else 'MISSING'} {t}")
    print(f"\nRESULT: {'ALL PASS' if all_ok else 'FAILURES PRESENT'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(run()))
    except KeyboardInterrupt:
        sys.exit(130)
