#!/usr/bin/env python3
"""Marvin supervisor for the Pi 5: daemon + assistant with self-recovery.

Production mode: the systemd service (script/marvin.service, installed by
script/install_service.sh) runs this as kevin on boot. Also fine to run in
a foreground terminal for debugging (Ctrl+C stops everything cleanly).

Recovery: main.py exits with code 42 (ZERO_AUDIO_EXIT_CODE) when the mic
streams digital silence — the recurring USB-wedging failure on this Pi.
The supervisor then stops the daemon, resets the robot's USB hub
(script/reset_reachy_usb.sh via sudo — passwordless through the scoped
sudoers rule in /etc/sudoers.d/marvin), restarts the daemon, and
restarts the assistant. Any other exit stops the supervisor; systemd's
Restart=on-failure brings the whole stack back after 10s.

Note: deliberately does NOT import main.py — that would load the wake
word model and emotion dataset into the supervisor process too.
"""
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

DAEMON_PORT = 8000
DAEMON_READY_TIMEOUT = 60

ZERO_AUDIO_EXIT_CODE = 42  # keep in sync with main.py

daemon_proc: subprocess.Popen | None = None
assistant_proc: subprocess.Popen | None = None
shutting_down = False


def log(msg: str) -> None:
    print(f"[supervisor] {msg}", flush=True)


def set_speaker_volume() -> None:
    """The Reachy card's PCM control; the card number shifts between boots."""
    try:
        out = subprocess.run(["aplay", "-l"], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            if "Reachy Mini Audio" in line:
                card = line.split("card ")[1].split(":")[0]
                subprocess.run(
                    ["amixer", "-c", card, "set", "-M", "PCM", "100%", "unmute"],
                    capture_output=True, timeout=10)
                return
        log("WARNING: Reachy Mini Audio card not found; speaker volume not set")
    except Exception as e:
        log(f"WARNING: speaker volume setup failed: {e}")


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
    set_speaker_volume()

    daemon_proc = start_daemon()
    if daemon_proc is None:
        log("FATAL: daemon did not become ready")
        return 1

    while not shutting_down:
        log("starting main.py")
        rc = run_assistant()
        if shutting_down:
            break
        if rc == ZERO_AUDIO_EXIT_CODE:
            log("main.py exited 42 (zero audio) — USB reset + restart")
            stop_daemon()
            # sudo: NOPASSWD for exactly this script via /etc/sudoers.d/marvin
            reset = subprocess.run(["sudo", str(RESET_SCRIPT)], timeout=60)
            if reset.returncode != 0:
                log("FATAL: USB reset failed (sudoers rule missing?) — stopping")
                return 1
            daemon_proc = start_daemon()
            if daemon_proc is None:
                log("FATAL: daemon did not come back after reset")
                return 1
            continue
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
