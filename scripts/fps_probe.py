"""Find out which part of the macro drags Roblox's frame rate down.

Each mode does one thing and nothing else: no detection, no GUI. Watch
Shift+F5 in Roblox while it runs.

    python3 scripts/fps_probe.py --click-hz 15   # toggle the left button 15x/s
    python3 scripts/fps_probe.py --hz 15         # grab the screen 15x/s

For --click-hz: start a reel by hand, rest the cursor on the game, then run
it. It counts down 3 s, then presses and releases the left button the way the
macro does (one Quartz button event per change, ~half the time held) for 10 s.
Try 5, 15 and 30: if the game's FPS falls as the rate rises, the cost is the
game handling each press.

--hold-ms H --gap-ms G presses for H ms and releases for G ms, repeatedly,
to tell a stutter on every press from one on presses after a long release.

Add --method session / source / pid to try other ways of sending the
button; see click() for what each one changes.

Ctrl+C stops it early, and the button is always released on exit.
"""

import argparse
import sys
import time


def grab(hz: float, seconds: float) -> None:
    import mss

    with mss.mss() as sct:
        mon = sct.monitors[1]
        region = {
            "left": mon["left"] + mon["width"] // 3,
            "top": mon["top"] + int(mon["height"] * 0.84),
            "width": mon["width"] // 3,
            "height": max(20, mon["height"] // 30),
        }
        print(f"grabbing {region['width']}x{region['height']} at {hz:g}/s for {seconds:g}s")
        period = 1.0 / hz
        end = time.perf_counter() + seconds
        grabs, cost = 0, 0.0
        while time.perf_counter() < end:
            started = time.perf_counter()
            sct.grab(region)
            cost += time.perf_counter() - started
            grabs += 1
            time.sleep(max(0.0, period - (time.perf_counter() - started)))
    print(f"{grabs} grabs, {cost / max(grabs, 1) * 1000:.1f} ms each on average")


def _roblox_pid(Quartz):
    windows = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID
    )
    for w in windows or []:
        if "roblox" in str(w.get("kCGWindowOwnerName", "")).lower():
            return int(w["kCGWindowOwnerPID"])
    return None


def click(hold_s: float, gap_s: float, seconds: float, method: str) -> None:
    """Toggle the button using one of several ways of sending it.

    hid      what the macro does now: an event with no source, posted at the
             HID tap, which is where real hardware events enter
    session  the same event posted at the session tap instead
    source   at the HID tap, but from a real HID-state event source and with
             a click count set, so it looks more like a physical button
    pid      sent straight to the Roblox process, skipping system-wide routing
    """
    if sys.platform != "darwin":
        sys.exit("--click-hz is for macOS")
    import Quartz

    source = None
    if method == "source":
        source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
    pid = None
    if method == "pid":
        pid = _roblox_pid(Quartz)
        if pid is None:
            sys.exit("could not find a Roblox window")
        print(f"sending to Roblox pid {pid}")

    def button(down: bool) -> None:
        loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        kind = Quartz.kCGEventLeftMouseDown if down else Quartz.kCGEventLeftMouseUp
        event = Quartz.CGEventCreateMouseEvent(source, kind, loc, Quartz.kCGMouseButtonLeft)
        if method == "source":
            Quartz.CGEventSetIntegerValueField(event, Quartz.kCGMouseEventClickState, 1)
        if method == "pid":
            Quartz.CGEventPostToPid(pid, event)
        elif method == "session":
            Quartz.CGEventPost(Quartz.kCGSessionEventTap, event)
        else:
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)

    for n in (3, 2, 1):
        print(f"starting in {n}… (cursor on the game)")
        time.sleep(1.0)
    print(f"[{method}] press {hold_s*1000:.0f} ms, release {gap_s*1000:.0f} ms, for {seconds:g}s")
    end = time.perf_counter() + seconds
    changes = 0
    try:
        while time.perf_counter() < end:
            button(True)
            time.sleep(hold_s)
            button(False)
            time.sleep(gap_s)
            changes += 2
    finally:
        button(False)
    print(f"{changes} button changes")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, default=0.0, help="screen grabs per second")
    ap.add_argument("--click-hz", type=float, default=0.0, help="button changes per second")
    ap.add_argument("--hold-ms", type=float, default=0.0, help="press length, with --gap-ms")
    ap.add_argument("--gap-ms", type=float, default=0.0, help="release length, with --hold-ms")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--method", default="hid", choices=["hid", "session", "source", "pid"],
                    help="how button events are sent (see click())")
    args = ap.parse_args()

    try:
        if args.hold_ms > 0 and args.gap_ms > 0:
            click(args.hold_ms / 1000, args.gap_ms / 1000, args.seconds, args.method)
        elif args.click_hz > 0:
            half = 1.0 / args.click_hz
            click(half, half, args.seconds, args.method)
        elif args.hz > 0:
            grab(args.hz, args.seconds)
        else:
            ap.print_help()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
