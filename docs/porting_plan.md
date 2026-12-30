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

If the failure recurs frequently, revisit `run_reachy_supervisor.py` as a
Pi 5 watchdog (it currently embeds the old laptop's reset logic) — the
sequence above is what it should automate.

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

## 5. ◻ Port `main.py` + `src/audio.py`

The big one. Two library surfaces changed:

- **reachy-mini 1.2.13 → 1.16.0**: connect via daemon (localhost, auto),
  `media_backend="no_media"` (documented direct-hardware mode), movement
  via `goto_target`/`set_target_*` (check sync vs `async_*`), wake/sleep is
  owned by our client (`wake_up()` on start, `goto_sleep()` on exit),
  `RecordedMoves` API for emotions library
- **openai Realtime API**: verify `client.realtime.connect`,
  `conn.session.update`, event names (`conversation.item.input_audio_transcription.*`
  etc.) and all `openai.types.realtime` imports against the installed SDK
  version; fix all call sites in one pass (`src/audio.py` is the hot spot)
- Keep the old async structure for now (targeted edits, not a rewrite);
  the old TODO about restructuring the coroutine handling can come later

## 6. ◻ End-to-end run

- `.env` with `OPENAI_API_KEY` (never commit)
- `uv run python main.py` → wake word → conversation → robot behaviors

## 7. ◻ (Optional) Wake word modernization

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
them; any swap must keep the assistant's audio path (PyAudio 16 kHz mono
chunks) as the input contract.
