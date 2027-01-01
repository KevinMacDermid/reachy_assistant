import asyncio
import base64
import logging
import os
import time

from websockets import ConnectionClosedOK

from tools.lights import LIGHTS_MCP
from tools.emotions import EMOTIONS_MCP

from enum import Enum

import numpy as np
from openai.resources.realtime.realtime import AsyncRealtimeConnection
from openai.types.realtime import (RealtimeSessionCreateRequestParam,
                                   RealtimeAudioConfigParam,
                                   RealtimeAudioConfigInputParam,
                                   AudioTranscriptionParam,
                                   RealtimeAudioConfigOutputParam, RealtimeFunctionToolParam)
from openai.types.realtime.realtime_audio_formats_param import AudioPCM
from openai.types.realtime.realtime_audio_input_turn_detection_param import SemanticVad
from openwakeword.model import Model
from pedalboard import Pedalboard
from pedalboard_native import PitchShift
from reachy_mini import ReachyMini
from scipy.signal import resample

logger = logging.getLogger(__name__)

WAKE_MODEL_NAME = "hey_marvin"
WAKE_MODEL = Model(
        wakeword_model_paths=[os.path.join(os.path.dirname(__file__), "..", "models", f"{WAKE_MODEL_NAME}.onnx")]
    )
WAKE_THRESHOLD=0.3

OPENAI_SAMPLE_RATE = 24000  # OpenAI realtime conversations only support this sample rate
OPENAI_TRANSCRIPTION_MODEL = "gpt-4o-mini-transcribe-2025-12-15"
OPENAI_VOICE = "marin"
VOICE_GAIN = 1.5  # software gain for Marvin's voice; hardware PCM sits at 0 dB, so this is the loudness knob

# Exit codes the supervisor keys recovery policy on.
ZERO_AUDIO_EXIT_CODE = 42  # stuck mic (all-zero samples) → USB reset + restart
NO_AUDIO_DATA_EXIT_CODE = 43  # sound card delivers nothing → die (reset won't help)


class ZeroAudioError(RuntimeError):
    """Mic streams digital silence (all-zero samples) — the "stuck mic"
    USB failure the supervisor recovers from with a hub reset."""


class NoAudioDataError(RuntimeError):
    """Mic delivers no samples at all (sound card absent/errored, or the
    pipeline never came up). A USB reset does not help — the supervisor
    deliberately lets the service die for manual investigation."""


class ConversationMode(Enum):
    BEBOOP = "beboop"
    VOICE = "voice"


# Tools
# ToDo: move to separate file in tools
TOOLS = []
for tool in asyncio.run(LIGHTS_MCP.list_tools()):
    TOOLS.append(
        RealtimeFunctionToolParam(
            name=tool.name,
            description=tool.description,
            parameters=tool.input_schema,
            type="function",
        )
    )
for tool in asyncio.run(EMOTIONS_MCP.list_tools()):
    TOOLS.append(
        RealtimeFunctionToolParam(
            name=tool.name,
            description=tool.description,
            parameters=tool.input_schema,
            type="function",
        )
    )

TOOLS.append(
    RealtimeFunctionToolParam(
        name="end_conversation",
        description="Ends the current conversation session when the user dismisses the assistant, or puts it to sleep",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        type="function"
    )
)

TOOLS.append(
    RealtimeFunctionToolParam(
        name="disable_for",
        description=(
            "Completely disable the assistant for a duration: it goes to sleep and ignores its "
            "wake word (no response of any kind) until the time has passed. Use when the user "
            "asks to be left alone, ignored, or disabled for a specific amount of time."
        ),
        parameters={
            "type": "object",
            "properties": {
                "duration_minutes": {
                    "type": "number",
                    "description": "How long to stay disabled, in minutes (e.g. 90 for an hour and a half). Clamped to 1-720.",
                },
            },
            "required": ["duration_minutes"],
            "additionalProperties": False,
        },
        type="function"
    )
)

TOOLS.append(
    RealtimeFunctionToolParam(
        name="change_conversation_mode",
        description="Switch between a robot mode (also called Beboop mode) and a voice mode.",
        parameters = {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [m.value for m in ConversationMode],
                    "description": "Which conversation mode to switch to.",
                }
            },
            "required": ["mode"],
            "additionalProperties": False,
        },
        type = "function"
    )
)

def get_openai_session_config(mode: ConversationMode) -> RealtimeSessionCreateRequestParam:
    if mode == ConversationMode.BEBOOP:
        beboop_prompt = f"""
        You are a helpful little robot with just a head, no arms and legs. You're actually a 
        reachy-mini robot from HuggingFace with the name Marvin.

        You can't talk, so you will need to pick tools for displaying emotions or performing actions.
        You can provide a response providing a very brief explanation for your tool choice. Generally pick an emotion
        instead of a response every time.

        If you're dismissed, or asked to go to sleep, call the "end_conversation" tool.
        If asked to disable yourself / be left alone for a specific amount of time, call the
        "disable_for" tool with the duration.

        If there's a request about the conversation (other than ending it), then you should trigger change conversation
        mode to voice.
        """
        return RealtimeSessionCreateRequestParam(
            type="realtime",
            output_modalities=["text"],
            model=OPENAI_TRANSCRIPTION_MODEL,
            instructions=beboop_prompt,
            tool_choice="auto",
            tools=TOOLS,
            audio=RealtimeAudioConfigParam(
                input=RealtimeAudioConfigInputParam(
                    format=AudioPCM(
                        type="audio/pcm",
                        rate=24000
                    ),
                    transcription=AudioTranscriptionParam(
                        model=OPENAI_TRANSCRIPTION_MODEL,
                        language="en"),
                    turn_detection=SemanticVad(type="semantic_vad", eagerness="low")

                ),
            ),
        )
    elif mode == ConversationMode.VOICE:
        voice_prompt = f"""
        You are a helpful little robot with just a head, no arms and legs. You're actually a 
        reachy-mini robot from HuggingFace with the name Marvin. You can talk, as well 
        as express yourself using the emotion too. Try to use emotions pretty often, alongside your
        responses. 

        Generally act friendly, maybe in an almost naive way, as you can talk but you're still a cute
        little robot (don't explicitly point this out though). 

        You speak english unless specifically asked to do otherwise.

        If you're dismissed, or asked to go to sleep, call the "end_conversation" tool.
        If asked to disable yourself / be left alone for a specific amount of time, call the
        "disable_for" tool with the duration.
        If you are asked something about changing conversation modes, it's probably to switch to BEBOOP mode,
        unless you are clearly instructed otherwise.
        """
        return RealtimeSessionCreateRequestParam(
            type="realtime",
            output_modalities=["audio"],
            model=OPENAI_TRANSCRIPTION_MODEL,
            instructions=voice_prompt,
            tool_choice="auto",
            tools=TOOLS,
            audio=RealtimeAudioConfigParam(
                input=RealtimeAudioConfigInputParam(
                    format=AudioPCM(
                        type="audio/pcm",
                        rate=24000
                    ),
                    transcription=AudioTranscriptionParam(
                        model=OPENAI_TRANSCRIPTION_MODEL,
                        language="en"),
                    turn_detection=SemanticVad(type="semantic_vad", eagerness="low")
                ),
                output=RealtimeAudioConfigOutputParam(
                    format=AudioPCM(
                        type="audio/pcm",
                        rate=24000),
                    voice=OPENAI_VOICE
                )
            ),
        )
    else:
        raise ValueError(f"Invalid voice mode {str(mode)} received")


def listen_for_wakeword(reachy: ReachyMini) -> float:
    """
    Blocks until the wakeword is received.
    Returns:
        direction_of_arrival: The direction the sound came from
    """
    doa = 0

    logger.info(f"Starting wakeword listening using model {WAKE_MODEL_NAME}")
    # The 1.16 LOCAL media backend delivers small pull-based chunks
    # (~10 ms). OpenWakeWord wants >=1280-sample windows, so accumulate.
    window_size = 1280
    pending: list[np.ndarray] = []
    pending_len = 0
    # A live mic never produces long runs of exactly-zero samples; a run of
    # digital silence means the USB audio device is wedged (the failure the
    # supervisor resets on).
    silent_windows = 0
    max_silent_windows = 50  # 50 * 80 ms = 4 s
    # Guard the other failure mode: a pipeline that delivers NO samples at
    # all (device absent or errored — e.g. the openal fallback when the
    # .asoundrc pin is missing) spins silently instead of producing zeros.
    # Same remedy: exit so the supervisor can recover.
    no_data_timeout = 10.0  # seconds without a single sample
    last_sample_time = time.time()

    while True:
        chunk = reachy.media.get_audio_sample()
        if chunk is None:
            if time.time() - last_sample_time > no_data_timeout:
                logger.error("No audio samples delivered for 10 s — pipeline is not flowing!")
                raise NoAudioDataError("No audio samples delivered (pipeline not flowing)")
            time.sleep(0.01)
            continue
        last_sample_time = time.time()

        #doa = reachy.media.get_DoA()[0]

        # Take a single channel
        if chunk.ndim == 2:
            chunk = chunk[:, 0]

        pending.append(chunk.astype(np.float32, copy=False))
        pending_len += len(chunk)
        if pending_len < window_size:
            continue

        data = np.concatenate(pending)
        window = data[:window_size]
        rest = data[window_size:]
        pending = [rest] if rest.size else []
        pending_len = rest.size

        # Scale to int16
        # Reachy's audio is float32 in [-1, 1]; scale and clip before casting
        window = np.clip(window, -1.0, 1.0)
        pcm = (window * np.iinfo(np.int16).max).astype(np.int16, copy=False)

        if np.all(window == 0):
            silent_windows += 1
            if silent_windows >= max_silent_windows:
                logger.error("All audio samples are zero going to wake word model!")
                raise ZeroAudioError("Zero audio samples detected")
        else:
            silent_windows = 0

        # OpenWakeWord model has buffer internally, so just send latest chunk
        pred = WAKE_MODEL.predict(pcm)[WAKE_MODEL_NAME]

        logger.debug(f"Wake prediction = {pred}")
        if pred >= WAKE_THRESHOLD:
            logger.info(f"Wake word detected with DoA {doa}")
            WAKE_MODEL.reset()  # reset the wake model's internal buffer
            break

    logger.info("Wakeword Received!")
    #reachy.set_target_body_yaw(-1 * doa)
    return doa


async def send_audio_openai(
        reachy: ReachyMini,
        stop_event: asyncio.Event,
        conn: AsyncRealtimeConnection):
    """Continuously poll mic and send to OpenAI."""
    mic_rate = reachy.media.get_input_audio_samplerate()
    # The 1.16 LOCAL media backend delivers small pull-based chunks
    # (~10 ms) via a *blocking* appsink pull (up to 20 ms). Pulling on the
    # event loop starves it, so the producer runs in a thread (same pattern
    # as listen_for_wakeword) and hands chunks to the consumer via a queue.
    # Resample/convert/send in ~64 ms blocks.
    block_size = 1024
    loop = asyncio.get_running_loop()
    chunk_queue: asyncio.Queue[np.ndarray] = asyncio.Queue()

    def mic_reader() -> None:
        """Blocking producer: drain the GStreamer appsink."""
        while not stop_event.is_set():
            chunk = reachy.media.get_audio_sample()
            if chunk is None:
                time.sleep(0.01)
                continue
            loop.call_soon_threadsafe(chunk_queue.put_nowait, chunk)

    reader_task = asyncio.create_task(asyncio.to_thread(mic_reader))
    pending: list[np.ndarray] = []
    pending_len = 0
    try:
        while not stop_event.is_set():
            try:
                chunk = await asyncio.wait_for(chunk_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

            # Take a single channel
            if chunk.ndim == 2:
                chunk = chunk[:, 0]

            pending.append(chunk.astype(np.float32, copy=False))
            pending_len += len(chunk)
            if pending_len < block_size:
                continue

            data = np.concatenate(pending)
            pending, pending_len = [], 0

            # Resample to 24kHz if necessary
            if mic_rate != OPENAI_SAMPLE_RATE:
                num_samples = int(len(data) * OPENAI_SAMPLE_RATE / mic_rate)
                data = resample(data, num_samples)

            # Scale to int16
            # Reachy’s audio is float32 in [-1, 1]; scale and clip before casting
            data = np.clip(data, -1.0, 1.0)
            data = (data * np.iinfo(np.int16).max).astype(np.int16, copy=False)

            # Encode and put in buffer
            if np.all(data == 0):
                print("Transcribe chunk is all zeroes")

            base64_audio = base64.b64encode(data.tobytes()).decode("utf-8")
            await conn.input_audio_buffer.append(audio=base64_audio)

    except ConnectionClosedOK:
        logger.info("Closing input audio connection successful")   # suppresses an error log
    except Exception as e:
        logger.error(f"Error sending audio: {e}")
    finally:
        stop_event.set()  # stops the reader thread if we exit early
        try:
            await asyncio.wait_for(reader_task, timeout=2)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            reader_task.cancel()


async def send_audio_speaker(
        reachy: ReachyMini,
        stop_event: asyncio.Event,
        speaker_queue: "asyncio.Queue[NDArray[np.int16]]",
):
    """Outputs the audio to the reachy speaker in chunks"""
    # Create a pitch shifter for cute voice effect
    speaker_rate = reachy.media.get_output_audio_samplerate()
    speaker_channels = reachy.media.get_output_channels()
    pitch_shifter = Pedalboard([PitchShift(semitones=5)])
    while True:
        if stop_event.is_set():
            return None
        output =  await speaker_queue.get()
        # Use None as an indication to stop listening (sentinel value)
        if output is None:
            return None

        # Scale to float32 in range -1 to 1
        output = (output / np.iinfo(np.int16).max).astype(np.float32, copy=False)
        output = np.clip(output, -1.0, 1.0)

        # Apply pitch shift for cute effect (maintains state across chunks to avoid discontinuities)
        output = pitch_shifter(output.T, OPENAI_SAMPLE_RATE).T

        # Resample to the speaker rate if necessary
        if speaker_rate != OPENAI_SAMPLE_RATE:
            num_samples = int(len(output) * speaker_rate / OPENAI_SAMPLE_RATE)
            output = resample(output, num_samples)

        # The speaker appsrc expects interleaved frames matching the device
        # channel count (the Reachy audio device runs 2 channels)
        # Final loudness knob — hardware PCM runs at 0 dB, so this gain
        # (clipped) is what sets Marvin's voice level
        output = np.clip(output * VOICE_GAIN, -1.0, 1.0)
        output = output.reshape(-1)
        if speaker_channels == 2:
            output = np.stack([output, output], axis=1)
        reachy.media.push_audio_sample(output.astype(np.float32, copy=False))


