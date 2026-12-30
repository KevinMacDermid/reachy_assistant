# Reachy Mini Assistant

A voice assistant for the **Reachy Mini Lite** (Pollen Robotics), hosted on a
**Raspberry Pi 5** so the robot is portable. Streams mic audio to the OpenAI
Realtime API, plays the model's voice through the robot's speaker, and drives
robot behaviors (emotion moves, antenna wiggles, lights) in response to the
conversation.

The Reachy Mini Lite is the tethered version — no built-in computer, all
intelligence runs on the host (the Pi 5).

## Hardware setup

1. **Power the robot from a wall outlet** using its power supply, and turn it
   on with its power button. The USB cable is data-only: the robot's USB
   devices will enumerate even when motor power is off, so "plugged in" is not
   the same as "on".
2. Connect the USB cable from the robot to the Pi 5.
3. Your user needs to be in the `dialout` group to access the motor bus
   (`/dev/ttyACM0`) — the default `pi` user already is.

## Installation

One-time system packages (headers and typelibs needed to build the Python
dependencies):

```bash
sudo ./script/install_system_deps.sh
```

Then the Python environment:

```bash
uv sync
```

Finally, create a `.env` file in the project root (not committed) with your
OpenAI key:

```
OPENAI_API_KEY=sk-...
```

## Running

1. Start the robot daemon (leave it running in its own terminal):

   ```bash
   uv run ./script/start_daemon.sh
   ```

2. Sanity-check the connection (robot connects, antennas wiggle):

   ```bash
   uv run python script/test_connection.py
   ```

3. Run the assistant:

   ```bash
   uv run python main.py
   ```

> **Porting status:** the connection layer is verified on the Pi 5 with
> `reachy-mini` 1.16.0, but `main.py` itself has not yet been ported off the
> year-old SDK/OpenAI APIs. The step-by-step plan lives in
> `docs/porting_plan.md`.

## How it fits together

- The daemon (`reachy-mini-daemon`) owns the hardware: motors over the serial
  bus, camera, mic/speaker.
- The assistant connects as a client and runs its own audio path
  (PyAudio + OpenWakeWord for the wake word, in `models/`), so it asks the
  daemon for `media_backend="no_media"` — the documented mode that releases
  the mic/camera for direct access.
- The robot's WebRTC media server is intentionally not used; building the
  required GStreamer Rust plugin on the Pi is only worth it for SDK
  camera/streaming features (see the
  [GStreamer installation docs](https://huggingface.co/docs/reachy_mini/v1.16.0/SDK/gstreamer-installation)
  if that changes).

## Troubleshooting

- **No motors detected / motors silent:** check the robot's power supply and
  power button first (see Hardware setup). To probe the motor bus directly:
  `uv run python script/scan_motor_bus.py`.
- **Docs:** the SDK reference lives at
  https://huggingface.co/docs/reachy_mini/ (versioned; v1.2.13 is what this
  project was originally written against, v1.16.0 is current).
- **Old laptop setup notes** (udev rules for DoA USB permission errors,
  internal hub resets, sudoers for the reset script) are preserved in
  `docs/frisket_notes.md` — some may apply to the Pi 5 if similar issues
  appear.
