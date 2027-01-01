# AGENTS.md

## Project Overview

A voice assistant for a **Reachy Mini Lite** robot (Pollen Robotics). The robot is a head-only unit with antennas, screen face, speaker, and a mic array. It does **not** have a built-in Raspberry Pi — it is tethered to a host computer.

**Current situation (migration in progress):**
- The project was originally developed ~a year ago on a laptop ("Frisket") and worked end-to-end.
- Since then, the `reachy-mini` SDK and the `openai` Python library have had **considerable breaking updates**. This codebase needs to be brought up to the current versions of both.
- We are now running on a **Raspberry Pi 5** so the robot can be portable. The old hardware-specific bits (e.g. resetting the laptop's *internal* USB hub) may not apply or may need Pi 5 equivalents.

## Hardware / Environment

- Host: Raspberry Pi 5 (aarch64, running Raspberry Pi OS), hostname `marvin`
- **This Pi is dedicated to this assistant — it runs nothing else.** Hardcoding to this machine (paths, IPs, card names) is fine and expected. Production mode: systemd service `marvin` runs `run_reachy_supervisor.py` as **kevin** on boot (no root process; the USB reset uses a scoped sudoers rule — `script/sudoers-marvin`, installed by `script/install_service.sh`)
- Robot: Reachy Mini Lite, connected via USB through the robot's internal hub: motor-bus serial (QinHeng CH343 `1a86:55d3` → `/dev/ttyACM0`), audio (`38fb:1001`), camera (`38fb:1002`)
- The Lite has the **full 9-motor set** (body_rotation ID 10, stewart_1-6 IDs 11-16, antennas IDs 17/18) — "Lite" only means no built-in Pi. The SDK's stock `hardware_config.yaml` works as-is.
- **Power: the robot has its own separate power supply, independent of the USB connection. There is a physical power button.** USB devices (serial/audio/camera) can enumerate and look "alive" even when motor power is off — if no motors respond on the bus, check that the robot is actually powered on before debugging anything else.
- Audio: USB mic array (Direction of Arrival supported), speaker output through the robot
- USB permissions: the `dialout` group covers the serial port on the Pi 5 (no udev rules needed so far). The old-laptop udev rules that fixed DoA `USBError Errno 13` are preserved in `docs/frisket_notes.md` in case audio permissions act up again
- System packages required for the Python deps: `script/install_system_deps.sh` (portaudio, cairo/gobject headers, GStreamer typelibs)

## Tooling

- **uv** for dependency management (`uv sync`, `uv run ...`)
- Python **3.11–3.12** (`requires-python = ">=3.11,<3.13"` in `pyproject.toml`; the SDK docs recommend 3.12 — uv manages the interpreter)
- Uses `dotenv` — secrets (OpenAI API key) live in a `.env` file that is **not** committed
- IDE: PyCharm (`.idea/` is gitignored, don't commit it)

## Architecture

- `main.py` — main entry point. Runs the conversation loop over the OpenAI **Realtime API** (`gpt-realtime`): streams mic audio in, plays model audio out, drives robot behaviors (emotion moves, antenna wiggles, lights) in response to events.
- `src/audio.py` — audio plumbing: wake word detection (OpenWakeWord), sending audio to OpenAI and to the speaker, session config for the realtime API, conversation modes (voice/text).
- `tools/` — robot effect tool handlers exposed to the model via MCP-style function tools: `lights.py` (LED state via flux_led), `emotions.py` (recorded moves from `pollen-robotics/reachy-mini-emotions-library`).
- `script/` — operational helpers: `install_system_deps.sh` (one-time apt packages), `start_daemon.sh` (daemon bringup + speaker volume; the webrtcsink ERROR in its log is expected Pi 5 noise), `reset_reachy_usb.sh` (USB hub reset — the zero-audio mic failure remedy), `test_connection.py` (motors + antenna wiggle), `test_local_media.py` (LOCAL audio backend), `test_wakeword.py` (mic + wake word), `test_realtime.py` (OpenAI realtime, no robot), `test_behaviors.py` (all main.py robot call sites), `print_audio_sample.sh` (mic level check), `scan_motor_bus.py` (raw motor-bus probe).
- `run_reachy_supervisor.py` — always-on mode (fresh Pi 5 version): runs the daemon + `main.py`; when `main.py` exits 42 (zero audio), it resets the robot's USB hub (via the scoped sudoers rule) and restarts everything. Production mode is the systemd unit `script/marvin.service` (as kevin, on boot, `Restart=on-failure`). `systemctl stop marvin` shuts down gracefully (robot goes to sleep).
- `models/` — local OpenWakeWord `.onnx` models.

## Running

```bash
sudo ./script/install_system_deps.sh       # one-time: system packages (see script header)
uv sync                                    # install deps (reachy-mini pinned at 1.16.0)
uv run ./script/start_daemon.sh            # start the daemon (foreground; Ctrl+C to stop)
uv run python script/test_connection.py    # sanity check: connect + antenna wiggle
uv run python main.py                      # assistant (⚠ NOT yet ported to the new SDK)
```

**Failure policy** — `main.py` exits with code 42 (`ZeroAudioError`: all-zero samples = "stuck mic", the recurring wedged-device failure: mic silent, motors fine) → supervisor USB-resets and restarts, max 3 consecutive attempts (a healthy 10-minute run re-arms the count), then dies. Exit 43 (`NoAudioDataError`: sound card delivering *nothing at all*) is a sound-card problem a reset can't fix → the supervisor **dies by design** (clean exit, systemd does not restart it) for manual investigation. Any other exit → systemd `Restart=on-failure` retry. Manual stuck-mic remedy: `sudo ./script/reset_reachy_usb.sh`.

## Current Work: Porting to new library versions

The step-by-step status lives in **`docs/porting_plan.md`** (checklist: env ✅, mic capture, speaker, wake word, porting `main.py`/`src/audio.py`, end-to-end, optional wake-word modernization). Update it as steps are verified.

When making changes, assume the goal is to get this running on current versions:

- **`pyproject.toml` is updated and verified: `reachy-mini==1.16.0`, Python 3.11–3.12, and `uv sync` builds the full stack** (requires the system packages from `script/install_system_deps.sh` first). The project `.venv` connects to the robot.
- System packages needed for the new SDK (installed via `script/install_system_deps.sh`): cairo/gobject dev headers (pycairo/pygobject builds), `gir1.2-gstreamer-1.0` + `gir1.2-gst-plugins-base-1.0` (Gst/GstApp/GstPbutils typelibs), `portaudio19-dev`.
- **Daemon-first workflow** (the `spawn_daemon=True` path is unreliable here): start the daemon with `uv run ./script/start_daemon.sh` (media enabled; the webrtcsink ERROR in its log is expected on the Pi 5), wait for `mDNS service registered` in its log, then connect from Python. `ReachyMini()` defaults to localhost-first auto-connect, which works.
- **Connect with `ReachyMini(media_backend="local")`** — audio stays coupled via `reachy.media` (client-side GStreamer): `get_audio_sample()` returns float32 stereo chunks at 16 kHz (10 ms), `push_audio_sample()` plays float32, DoA is available (needs udev rules for raw USB access). Verified by `script/test_local_media.py`. The daemon must run WITH media for this. Fallback if ever needed: `no_media` + PyAudio (the daemon then releases the devices).
- **Gotcha:** `reachy.media.get_audio_sample()` **blocks up to 20 ms** (GStreamer appsink pull) — never poll it on the asyncio event loop; pull from a thread (see `send_audio_openai` and `listen_for_wakeword` in `src/audio.py`). It starved the whole loop until we moved the producer to a thread + queue.
- **Gotcha:** robot speaker volume = TWO ALSA PCM playback controls on the "Reachy Mini Audio" card (stereo `PCM,0` + mono `PCM,1`); udev's `alsactl restore` at boot and the daemon's init often leave them at ~-20 dB, so the supervisor sets both to `SPEAKER_PCM_LEVEL` (85%, dB-mapped) after the daemon is up and verifies. The card *number* can shift between boots, so find it by name, not number.
- **Gotcha (systemd/headless):** there is no PipeWire session under systemd (even as kevin), so the SDK's default `pulsesink`/`autoaudiosrc` path fails (openal/pulse errors in the log, mic silently absent). Fix: `script/asoundrc` defines `reachymini_audio_src`/`reachymini_audio_sink` PCMs → the SDK pins to `alsasrc`/`alsasink` directly. Installed to `~/.asoundrc` by `install_service.sh`; the supervisor also verifies/restores it at every startup (it vanished once between a working run and a reboot, cause unknown). The sink goes through **dmix** so the SDK's `play_sound` playbins (emotion sounds, beeps) can share the speaker with the always-open streaming voice pipeline — without it they fail with "Device is busy" (the card is 16 kHz S16_LE-only, hence the pinned dmix slave). Trade-off: this bypasses the software AEC (`webrtcdsp`) — watch for echo self-triggering in voice mode.
- **Gotcha (boot order):** the robot's USB audio card enumerates *later* than the serial port at boot — the supervisor waits for it (up to 90 s) before starting `main.py`, otherwise the assistant comes up deaf with no error.
- Working connection test: `script/test_connection.py`. Bus-level debug tool: `script/scan_motor_bus.py` (pings motor IDs 0-40 over rustypot — use when motors don't respond).
- API notes vs the old code: `goto_target(head=create_head_pose(...), antennas=..., body_yaw=..., duration=..., method=...)` is still the main movement API; `set_target_antenna_joint_positions` takes a **list** `[left, right]` and is sync; `ReachyMini` methods mix sync commands and `async_*` coroutines — check signatures in `reachy_mini/reachy_mini.py`. Wake/sleep: our Python client owns it — `wake_up()` on connect / `goto_sleep()` on exit (see the SDK lifecycle-contract page).
- **`openai`**: unpinned. The Realtime API surface (`client.realtime.connect`, `conn.session.update`, event types like `conversation.item.input_audio_transcription.*`) has changed across openai SDK releases and is imported directly from `openai.types.realtime` / `openai.resources.realtime` — verify all of those imports and event names against the current SDK.
- **Pi 5 specifics**: audio devices, USB reset, hub watchdog, and process supervision all need to be revalidated on the new hardware.

## Reference docs

- SDK docs live on Hugging Face: https://huggingface.co/docs/reachy_mini/ — **versioned, including v1.2.13 (what the old code was written against) and v1.16.0 (current)**
- Agent-friendly page index: `https://huggingface.co/docs/reachy_mini/v1.16.0/llms.txt` (append `.md` to a page's path to fetch it as Markdown)
- Product-level getting started: https://pollen-robotics.com/reachy-mini/getting-started/
- Pollen's own repo AGENTS.md (SDK conventions from the source): https://github.com/pollen-robotics/reachy_mini/blob/main/AGENTS.md
- Note: the "Reachy Mini Control" desktop app may not work on ARM64 (Pi 5) — the Python SDK is a fully supported alternative (that's our path)
- Most useful pages: `SDK/quickstart`, `SDK/core-concept` (safety limits!), `SDK/python-sdk` (movement/audio APIs, media backend options), `SDK/lifecycle-contract` (wake/sleep ownership)

## Conventions

- Prefer targeted edits over rewrites; this is a working-ish codebase being ported, not greenfield.
- **Git authorship:** commits made by the coding agent are authored as `Pi Agent <kevin.macdermid@gmail.com>` (use `git -c user.name="Pi Agent" -c user.email="kevin.macdermid@gmail.com" commit ...`); the repo config holds Kevin's identity for human commits.
- **Keep the project simple and maintainable.** When a fix would be brittle or hacky, stop and suggest options/compromises instead of implementing a workaround — discuss the trade-off rather than accumulating cleverness.
- Keep secrets in `.env`; never hardcode API keys.
- When a dependency bump changes an API, fix all call sites in one pass (`src/audio.py` is the hot spot for both reachy-mini and openai).
- The wake word model set and `models/` directory are user-trained/third-party assets — don't delete them.
