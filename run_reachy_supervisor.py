#!/usr/bin/env python3
"""Marvin supervisor for the Pi 5: daemon + assistant with self-recovery.

Production mode: the systemd service (script/marvin.service, installed by
script/install_service.sh) runs this as kevin on boot. Also fine to run in
a foreground terminal for debugging (Ctrl+C stops everything cleanly).

Recovery: main.py exits with code 42 (ZERO_AUDIO_EXIT_CODE) on the "stuck
mic" signature — the mic streams digital silence while everything else
works. That is the ONLY self-recovery: stop the daemon, reset the robot's
USB hub (script/reset_reachy_usb.sh via sudo — passwordless through the
scoped sudoers rule in /etc/sudoers.d/marvin), restart everything. Capped
at MAX_CONSECUTIVE_RESETS in a row; a healthy 10-minute run clears the
count. Everything else dies by design (clean exit 0, so systemd does not
restart): exit 43 (no audio data at all — sound card issue a reset can't
fix), or the audio card never appearing. Unexpected crashes (any other
exit code) are returned to systemd, whose Restart=on-failure retries the
whole stack after 10s.

At startup (and after each USB reset) the supervisor waits for the robot's
USB audio card to enumerate — it comes up late at boot — and re-installs
the ~/.asoundrc audio pin if it has gone missing (without that pin the
SDK's pipeline falls back to session audio, which is deaf under systemd).

Note: deliberately does NOT import main.py — that would load the wake
word model and emotion dataset into the supervisor process too.
"""
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
VENV_BIN = PROJECT / ".venv" / "bin"
DAEMON_BIN = VENV_BIN / "reachy-mini-daemon"
PYTHON_BIN = VENV_BIN / "python"
MAIN_PY = PROJECT / "main.py"
RESET_SCRIPT = PROJECT / "script" / "reset_reachy_usb.sh"
ASOUNDRC_SRC = PROJECT / "script" / "asoundrc"
ASOUNDRC_DST = Path.home() / ".asoundrc"

DAEMON_PORT = 8000
DAEMON_READY_TIMEOUT = 60
AUDIO_CARD_TIMEOUT = 90  # s — the USB audio card enumerates late at boot

ZERO_AUDIO_EXIT_CODE = 42  # stuck mic (all-zero samples) → USB reset + restart
NO_AUDIO_DATA_EXIT_CODE = 43  # no samples at all → die, reset won't help
MAX_CONSECUTIVE_RESETS = 3  # give up if the stuck mic survives this many resets
HEALTHY_RUN_SECONDS = 600.0  # a run this long clears the reset counter
SPEAKER_PCM_LEVEL = "85%"  # mapped (dB-linear) level; keep in sync with start_daemon.sh

daemon_proc: subprocess.Popen | None = None
assistant_proc: subprocess.Popen | None = None
shutting_down = False


def log(msg: str) -> None:
    print(f"[supervisor] {msg}", flush=True)


def set_speaker_volume() -> bool:
    """Set the Reachy card's PCM playback controls, and verify it stuck.

    The card exposes TWO PCM playback controls (stereo 'PCM,0' and mono
    'PCM,1'); udev's alsactl restore at boot and the daemon's own init
    leave them at whatever the last shutdown stored (often ~-20 dB), so
    both are set here. The card number shifts between boots, so find it
    by name.
    """
    try:
        out = subprocess.run(["aplay", "-l"], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            if "Reachy Mini Audio" in line:
                card = line.split("card ")[1].split(":")[0]
                set_raw: str | None = None
                for idx in ("0", "1"):
                    r = subprocess.run(
                        ["amixer", "-c", card, "set", "-M", f"PCM,{idx}",
                         SPEAKER_PCM_LEVEL, "unmute"],
                        capture_output=True, text=True, timeout=10)
                    # amixer's set output reports the raw value it wrote —
                    # the mapped % and displayed raw % differ on this card.
                    m = re.search(r"Playback (\d+) \[", r.stdout)
                    if m:
                        set_raw = m.group(1)
                # Verify: at boot, a race with udev's alsactl restore (or the
                # mixer controls not being exposed yet) can silently undo
                # the set — surfacing that here beats a mysteriously quiet robot.
                got = subprocess.run(
                    ["amixer", "-c", card, "get", "PCM,0"],
                    capture_output=True, text=True, timeout=10).stdout
                m = re.search(r"Playback (\d+) \[", got)
                if set_raw is None or m is None or m.group(1) != set_raw:
                    log(f"WARNING: speaker PCM not at {SPEAKER_PCM_LEVEL} after set:\n{got}")
                    return False
                return True
        log("WARNING: Reachy Mini Audio card not found; speaker volume not set")
    except Exception as e:
        log(f"WARNING: speaker volume setup failed: {e}")
    return False


def audio_card_present() -> bool:
    try:
        out = subprocess.run(["aplay", "-l"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return False
    return "Reachy Mini Audio" in out


def wait_for_audio_card(timeout: float = AUDIO_CARD_TIMEOUT) -> bool:
    """At boot the robot's USB audio card enumerates late (after the serial
    port and camera). Starting the assistant before it exists produces a
    deaf pipeline that never errors — wait for it instead."""
    if audio_card_present():
        return True
    log("waiting for Reachy Mini Audio card to enumerate...")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not shutting_down:
        if audio_card_present():
            log("audio card present")
            return True
        time.sleep(2)
    return False


def ensure_audio_ready() -> bool:
    """Make sure the assistant can actually hear before it starts:
    card enumerated, .asoundrc pin in place, volume set.

    The SDK pins its GStreamer pipeline to ALSA only when ~/.asoundrc
    defines reachymini_audio_src/sink — without it the pipeline falls back
    to session audio (PipeWire/Pulse), which is deaf under systemd. The
    file went missing once between a working run and a reboot (cause
    unknown), so it is verified and restored here rather than trusted."""
    if not wait_for_audio_card():
        log("FATAL: audio card never appeared")
        return False
    try:
        dst_text = ASOUNDRC_DST.read_text()
    except OSError:
        dst_text = ""
    if dst_text != ASOUNDRC_SRC.read_text():
        shutil.copyfile(ASOUNDRC_SRC, ASOUNDRC_DST)
        log("installed/updated ~/.asoundrc")
    set_speaker_volume()
    return True


def wait_daemon_ready(timeout: float = DAEMON_READY_TIMEOUT) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if shutting_down:
            return False
        try:
            with socket.create_connection(("127.0.0.1", DAEMON_PORT), timeout=2):
                time.sleep(2)  # settle: motor init etc.
                return True
        except OSError:
            time.sleep(1)
    return False


def start_daemon() -> subprocess.Popen | None:
    proc = subprocess.Popen([str(DAEMON_BIN)], cwd=PROJECT)
    if not wait_daemon_ready():
        proc.terminate()
        return None
    # After the daemon is up: udev's alsactl restore at boot and the
    # daemon's own audio init can leave the speaker volume low — set it
    # last so it sticks.
    set_speaker_volume()
    log("daemon ready")
    return proc


def stop_daemon() -> None:
    global daemon_proc
    if daemon_proc is not None and daemon_proc.poll() is None:
        daemon_proc.terminate()
        try:
            daemon_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            daemon_proc.kill()
    # Belt and braces: free the port if some other instance holds it
    subprocess.run(["fuser", "-k", f"{DAEMON_PORT}/tcp"], capture_output=True)
    time.sleep(2)
    daemon_proc = None


def run_assistant() -> int:
    """Run main.py (inheriting our stdout/stderr) and return its exit code."""
    global assistant_proc
    assistant_proc = subprocess.Popen([str(PYTHON_BIN), "-u", str(MAIN_PY)], cwd=PROJECT)
    return assistant_proc.wait()


def handle_sigterm(signum, frame) -> None:
    """systemctl stop: forward SIGTERM to main.py as SIGINT so it shuts down
    gracefully (goto_sleep, media teardown) instead of dying mid-stream."""
    global shutting_down
    shutting_down = True
    if assistant_proc is not None and assistant_proc.poll() is None:
        assistant_proc.send_signal(signal.SIGINT)


def main() -> int:
    global daemon_proc
    signal.signal(signal.SIGTERM, handle_sigterm)
    if not ensure_audio_ready():
        log("FATAL: audio not ready (sound card missing) — dying for manual "
            "investigation (no auto-restart, by design)")
        return 0

    daemon_proc = start_daemon()
    if daemon_proc is None:
        log("FATAL: daemon did not become ready")
        return 1

    consecutive_resets = 0
    while not shutting_down:
        log("starting main.py")
        run_started = time.monotonic()
        rc = run_assistant()
        if shutting_down:
            break
        if rc == ZERO_AUDIO_EXIT_CODE:
            if time.monotonic() - run_started >= HEALTHY_RUN_SECONDS:
                consecutive_resets = 0  # long healthy run — re-arm the count
            consecutive_resets += 1
            if consecutive_resets > MAX_CONSECUTIVE_RESETS:
                log(f"stuck mic persists after {MAX_CONSECUTIVE_RESETS} USB resets "
                    "— dying for manual investigation (no auto-restart, by design)")
                return 0
            log(f"main.py exited 42 (zero audio) — USB reset + restart "
                f"({consecutive_resets}/{MAX_CONSECUTIVE_RESETS})")
            stop_daemon()
            # sudo: NOPASSWD for exactly this script via /etc/sudoers.d/marvin
            reset = subprocess.run(["sudo", str(RESET_SCRIPT)], timeout=60)
            if reset.returncode != 0:
                log("FATAL: USB reset failed (sudoers rule missing?) — dying")
                return 0
            if not ensure_audio_ready():
                log("FATAL: audio not ready after reset — dying for manual investigation")
                return 0
            daemon_proc = start_daemon()
            if daemon_proc is None:
                log("FATAL: daemon did not come back after reset")
                return 1
            continue
        if rc == NO_AUDIO_DATA_EXIT_CODE:
            log("main.py exited 43 (no audio data — sound card issue, a USB "
                "reset won't help) — dying for manual investigation")
            return 0
        log(f"main.py exited with {rc} — stopping supervisor "
            "(systemd Restart=on-failure applies)")
        return rc

    log("shutdown requested")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        # Foreground run: Ctrl+C hit the whole process group, so main.py
        # already got SIGINT and shut itself down
        log("Ctrl+C — shutting down")
        sys.exit(130)
    finally:
        stop_daemon()
