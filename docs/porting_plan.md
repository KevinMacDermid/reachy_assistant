# Porting Plan — reachy_assistant on Pi 5

Tracks the work to get the assistant running on current library versions
(`reachy-mini` 1.16.0, current `openai`) on the Raspberry Pi 5 host.
Living document — check things off as they're verified.

Legend: ✅ done · ⏳ in progress · ◻ not started

---

## 1. ✅ Environment & SDK

- System packages: `script/install_system_deps.sh` (cairo/gobject headers,
  GStreamer typelibs, portaudio)
- `pyproject.toml` updated: `reachy-mini==1.16.0`, Python 3.11–3.12, `uv sync`
  builds cleanly
- Daemon runs (`script/start_daemon.sh`, `--no-media`), all 9 motors found
- Client connects: `script/test_connection.py` (positions + antenna wiggle)

## 2. ✅ Mic capture

Resolved via USB hub reset: the mic array was streaming digital silence (the
old "zero-audio" failure mode) while motors kept working. Working sequence:

1. Stop the daemon (`fuser -k 8000/tcp`) — it does **not** survive the reset
2. `sudo ./script/reset_reachy_usb.sh`
3. Restart the daemon (`script/start_daemon.sh`), verify with
   `script/print_audio_sample.sh` (talk during the 4s window)

If the failure recurs frequently, write a Pi 5 supervisor (step 9) to
automate that sequence.

## 3. ✅ Speaker output

- ✅ Test tone (`aplay -D plughw:3,0`) played and confirmed audible through
  the robot's speaker
- (the assistant's own playback path — PyAudio + pedalboard pitch-shift —
  gets verified during the port, step 5)

## 3. ◻ Speaker output

- Play a test tone through the robot's audio card (`hw:X,0` playback side of
  "Reachy Mini Audio") and confirm it's audible
- Then verify the assistant's playback path (PyAudio output, 16 kHz, with
  the pedalboard pitch-shift) with a short sample

## 4. ✅ Wake word

- ✅ openwakeword 0.4.0 runs fine with the new onnxruntime (≥1.27) — model
  loads, predicts, no compat issues (CPU provider; CUDA warning is noise)
- ✅ Live detection verified: `script/test_wakeword.py` (PyAudio 16 kHz mono
  from the Reachy mic array + `models/hey_marvin.onnx`) — "hey marvin"
  detected
- Note for the port: the old wake-word loop read audio via the *old SDK's*
  media API (`reachy.media.get_audio_sample()`) — it must move to PyAudio
  (the pattern `script/test_wakeword.py` demonstrates) in step 5

## 5. ✅ Port `main.py` + `src/audio.py` — phased, one axis at a time

Two independent axes (reachy-mini calls vs OpenAI Realtime surface). Port
and verify each separately so any failure is immediately attributable —
never change both at once.

**Phase A — reachy-mini 1.16 via `media_backend="local"` (audio stays
SDK-coupled):**
- ✅ Decision verified empirically (`script/test_local_media.py`): LOCAL
  backend works on the Pi 5 — mic via `get_audio_sample()` (16 kHz float32
  stereo, 10 ms pull-based chunks), speaker via `push_audio_sample()`, all
  GStreamer elements present incl. AEC (`webrtcdsp`). The old code's audio
  structure survives; openai code untouched (Phase B verified separately)
- Daemon runs **with** media (drop `--no-media` from `start_daemon.sh` —
  done); the webrtcsink ERROR in its log is expected Pi 5 noise
- `main.py`: `ReachyMini(media_backend="local", automatic_body_yaw=True)`;
  `reachy.stop_recording()` → `reachy.media.stop_recording()`; verify
  `RecordedMoves` / `async_play_move` / `wake_up` / `goto_sleep` signatures
- `src/audio.py`: keep the `reachy.media.*` structure; adapt loops to the
  10 ms pull-based chunks — drain `get_audio_sample()` continuously,
  accumulate to 1280-sample windows for openwakeword; `ZeroAudioError`
  becomes a consecutive-zero-chunks window check (10 ms chunks make a
  single all-zero chunk unremarkable)
- ✅ Verified without openai: `script/test_behaviors.py` — all 8 checkpoints
  pass (connect, sleep, wake word, wake_up, 2 emotion moves, pitch-shifted
  speaker tone, mic→b64 loop, cleanup) and the process exits cleanly.
  The test caught a real bug: `get_audio_sample()` blocks (appsink pull)
  and starved the event loop — fixed with a thread producer + queue
  consumer in `send_audio_openai`
- ◻ Then run `main.py` end-to-end (needs `.env`) — robot side already proven,
  so any error at this point is on the openai axis

**Phase B — openai surface: runtime-verified.**
- ✅ `script/test_realtime.py` (live API, no robot) passed all checkpoints
  on openai 3.76.1: connect, `session.update` with the *old* param
  structure (accepted as-is), `input_audio_buffer.append`, forced speech
  response, forced function call. `conn.close()` is async now — old code
  already awaits it. Live API emits `response.output_audio.delta` (old
  code checks both names — OK)
- ✅ End-to-end run (step 6) verified the rest live: transcription events
  with real speech (`conversation.item.input_audio_transcription.completed`
  firing), voice output mode, `show_emotion` / `change_conversation_mode` /
  `end_conversation` tool calls all working in a real conversation

The two axes meet only in `main.py`'s event loop, so the seams stay narrow:
mic/speaker/robot on one side, the realtime connection on the other.

## 6. ✅ End-to-end run

- ✅ First full conversation on the Pi 5 (log: `/tmp/marvin.log`): wake
  word → BEBOOP start → model switched itself to VOICE → greeting spoken →
  user transcribed live → `show_emotion` played → `end_conversation`
  honored → sleep. Both the openai runtime surface and the ported robot
  code held up
- Speaker volume: hardware PCM at 0 dB (`amixer set -M PCM 100%`, in
  `start_daemon.sh`) + software `VOICE_GAIN` (×1.5, in `src/audio.py`) for
  Marvin's voice — two knobs, both reachable
- ✅ Lights tools verified live (post-cleanup): `get_light_state()` needed
  one fix for pydantic v2 (positional `BaseModel` args no longer allowed —
  now keyword); read + write (`on`/`off`) both confirmed against the
  controller at the hardcoded LAN IP

## 7. ◻ (Optional) Direction of Arrival

After the basics work. `get_DoA()` is blocked only by udev permissions
(ReSpeaker raw USB access, `Errno 13`). Restore the old laptop's udev rules
(see `docs/frisket_notes.md`, the `SUBSYSTEM=="usb" ATTRS{idVendor}=="38fb"`
line) via a small `sudo` install script, then re-enable the DoA-gated body
yaw in `listen_for_wakeword` (currently commented out in `src/audio.py`).

## 8. ◻ (Optional) Wake word modernization

Only if openwakeword proves unmaintained or flaky in practice. Options,
in increasing order of change:

1. **Do nothing** — if openwakeword 0.4.0 works with the new onnxruntime,
   keep it. Existing models keep working, zero porting cost.
2. **Bump openwakeword** to the latest release — the `Model().predict()`
   API has been stable across releases; re-verify models still load.
3. **Add a "hey reachy" model** to the existing stack — someone trained one:
   https://huggingface.co/spaces/luisomoreau/hey_reachy_wake_word_detection
   (drop-in `.onnx` into `models/`, thematic upgrade only)
4. **Swap the engine**:
   - *microWakeWord* (Home Assistant's, actively maintained, ONNX,
     16 kHz streaming) — open source, small adaptation layer needed
   - *Porcupine* (Picovoice) — best accuracy and Pi/ARM64 support, custom
     wake words on the free personal tier, but closed-source engine +
     access key (philosophy/deployment trade-off to weigh)

Constraints: `models/` holds user-trained/third-party assets — never delete
them; any swap must keep the assistant's audio path (SDK LOCAL media,
float32 16 kHz stereo chunks via `reachy.media.get_audio_sample()`) as
the input contract.

## 9. ⏳ Pi 5 supervisor

- ✅ Built: `run_reachy_supervisor.py` (daemon + main.py, exit-42 → USB
  reset → restart; SIGTERM forwarded as SIGINT for graceful sleep) +
  `script/marvin.service` (as kevin, on boot, `Restart=on-failure`) +
  `script/install_service.sh` (also deploys the sudoers rule and the
  `.asoundrc` ALSA pin — without a PipeWire session, the SDK's default
  pulse/auto audio path fails headless)
- ✅ Verified live: service installed and running as kevin; mic held via
  the asoundrc ALSA pin (journal: "Using .asoundrc audio"); **one real
  exit-42 recovery caught** (12:33: wedged mic detected → USB reset →
  card re-enumeration wait → healthy restart, stable since). Also hardened
  after the first boot test failed (missing asoundrc + deaf pipeline with
  no error): no-data watchdog in `listen_for_wakeword`, and the supervisor
  waits for the USB card + restores the asoundrc pin at every start
- ◻ Remaining: one clean reboot cycle with the hardened code
- Context: the zero-audio failure recurred (twice in one day), which
  promoted this from optional to required
