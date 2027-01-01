# Marvin — Reachy Mini Assistant

A voice assistant for the **Reachy Mini Lite** (Pollen Robotics), hosted on a
**Raspberry Pi 5** so the robot is portable. Say **"hey marvin"** to wake him —
he then hears you and answers out loud through the OpenAI Realtime API, and
drives robot behaviors (emotion moves, antenna wiggles, lights) as the
conversation goes.

The Reachy Mini Lite is the tethered version — no built-in computer, all
intelligence runs on the host (the Pi 5).

## Hardware setup

1. **Power the robot from a wall outlet** using its power supply, and turn it
   on with its power button. The USB cable is data-only: the robot's USB
   devices will enumerate even when motor power is off, so "plugged in" is not
   the same as "on".
2. Connect the USB cable from the robot to the Pi 5.
3. Your user needs to be in the `dialout` (motor bus) and `audio` (mic and
   speaker) groups — the default `pi` user already is.

## Installation (one-time, on a fresh Pi)

1. **System packages** (headers and typelibs needed to build the Python
   dependencies):

   ```bash
   sudo ./script/install_system_deps.sh
   ```

2. **uv** (Python dependency manager), if not already installed:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   It lands in `~/.local/bin` — log out and back in (or add that to your
   `PATH`) so `uv` is found.

3. **Python environment** (creates `.venv` from the lockfile, Python 3.12):

   ```bash
   uv sync
   ```

4. **OpenAI key** — create a `.env` file in the project root (not committed):

   ```
   OPENAI_API_KEY=sk-...
   ```

5. **The systemd service** — starts on power-up, runs as your user:

   ```bash
   sudo ./script/install_service.sh
   ```

   This installs the unit, a scoped sudoers rule (so the service can reset
   the robot's USB hub without a password — see Troubleshooting), and an
   `.asoundrc` that pins the robot's audio to ALSA (needed because there is
   no desktop audio session under systemd). The service also re-checks and
   reinstalls the `.asoundrc` at every startup, so it can't silently go
   missing.

## Running

**Production (recommended — this Pi is dedicated to Marvin):**

```bash
sudo systemctl start marvin      # start now (also auto-starts on power-up)
journalctl -u marvin -f          # watch the logs
sudo systemctl stop marvin       # graceful stop (robot goes to sleep)
```

The service runs a supervisor that brings up the robot daemon and the
assistant, and self-recovers from the USB "zero audio" failure (mic goes
silent → USB hub reset → everything restarts).

**Foreground (for debugging):**

```bash
uv run ./script/start_daemon.sh              # daemon, in its own terminal
uv run python script/test_connection.py      # sanity check: antennas wiggle
uv run python main.py                        # assistant, in another terminal
```

Then say "hey marvin". Ctrl+C puts the robot to sleep and exits.

## How it fits together

- The daemon (`reachy-mini-daemon`) owns the hardware: motors over the serial
  bus, camera, mic/speaker status. It logs a webrtcsink ERROR on the Pi 5
  (WebRTC media server can't start — Rust GStreamer plugin unavailable for
  ARM64); that's harmless for us, only remote/WebRTC clients would care.
- The assistant connects with `media_backend="local"` — audio stays coupled
  through `reachy.media` (client-side GStreamer): mic in via
  `get_audio_sample()` (16 kHz float32 stereo), speaker out via
  `push_audio_sample()`. Verified by `script/test_local_media.py`.
- Audio devices are pinned by name in `~/.asoundrc` (`reachymini_audio_src`/
  `reachymini_audio_sink`) — the SDK's GStreamer pipeline opens them directly,
  which is what makes audio work headless under systemd.

## Troubleshooting

- **No motors detected / motors silent:** check the robot's power supply and
  power button first (see Hardware setup). To probe the motor bus directly:
  `uv run python script/scan_motor_bus.py`.
- **Mic goes silent (the "zero audio" failure):** in service mode the
  supervisor handles this automatically (watch `journalctl -u marvin`). To do
  it by hand: stop the daemon, `sudo ./script/reset_reachy_usb.sh`, restart
  the daemon, then check the mic with `script/print_audio_sample.sh`.
- **Logs:** `journalctl -u marvin` (service) or the terminal (foreground).
- **Docs:** the SDK reference lives at
  https://huggingface.co/docs/reachy_mini/ (v1.16.0 is what this project now
  runs against).
- **Old laptop setup notes** (udev rules for DoA USB permission errors,
  internal hub resets) are preserved in `docs/frisket_notes.md` — some may
  apply to the Pi 5 if similar issues appear.
