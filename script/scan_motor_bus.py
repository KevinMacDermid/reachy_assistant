#!/usr/bin/env python3
"""Scan the Reachy Mini Lite motor bus and report which motor IDs respond.

Pings IDs 0-40 on /dev/ttyACM0 @ 1Mbaud using rustypot (Feetech protocol).
If nothing responds, it's a power/bus problem; if IDs respond but differ
from the expected set (10-18), it's a configuration mismatch.
"""
import sys

import rustypot

PORT = "/dev/ttyACM0"
BAUDRATE = 1_000_000
ID_RANGE = range(0, 41)


def scan(controller_cls, model_name: str) -> list[int]:
    try:
        ctl = controller_cls(PORT, BAUDRATE, 0.1)
    except Exception as e:
        print(f"{model_name}: could not open port: {e}")
        return []
    found = []
    for motor_id in ID_RANGE:
        try:
            pos = ctl.read_present_position(motor_id)
            if pos is not None:
                found.append(motor_id)
                print(f"  {model_name} id={motor_id}: present_position={pos}")
        except Exception:
            pass
    return found


if __name__ == "__main__":
    print(f"Scanning {PORT} @ {BAUDRATE} baud, IDs {ID_RANGE.start}-{ID_RANGE.stop - 1}")
    print("Expected for full Reachy Mini: 10-18 (body_rotation, stewart 1-6, antennas)")

    sts = scan(rustypot.Sts3215PyController, "STS3215")
    scs = scan(rustypot.Scs0009PyController, "SCS0009")

    if not sts and not scs:
        print("\nNo motors responded at all.")
        print("Likely causes: robot not powered (motors need the power supply,")
        print("not just USB data), wrong baudrate, or a serial chip issue.")
        sys.exit(1)

    print(f"\nResponding IDs (STS3215): {sts}")
    print(f"Responding IDs (SCS0009): {scs}")
