#!/usr/bin/env python3
"""Quick connectivity test for the Reachy Mini Lite on the Pi 5.

Starts from an already-running daemon (see start_daemon in script/), connects
with media disabled, prints current joint positions and wiggles the antennas.
"""
import asyncio
import time

from reachy_mini import ReachyMini


def main() -> None:
    print("Connecting to Reachy Mini daemon on localhost...")
    reachy = ReachyMini(media_backend="no_media")
    print(f"Connected! connection_mode={reachy.connection_mode}")

    print("Current joint positions (head, body):")
    print(reachy.get_current_joint_positions())

    print("Present antenna positions [left, right]:")
    print(reachy.get_present_antenna_joint_positions())

    print("Wiggling antennas...")
    for left, right in ((-10.0, 10.0), (10.0, -10.0), (0.0, 0.0)):
        reachy.set_target_antenna_joint_positions([left, right])
        time.sleep(0.5)

    print("Done.")


if __name__ == "__main__":
    main()
