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


def click(hz: float, seconds: float) -> None:
    if sys.platform != "darwin":
        sys.exit("--click-hz is for macOS")
    import Quartz

    def button(down: bool) -> None:
        loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        kind = Quartz.kCGEventLeftMouseDown if down else Quartz.kCGEventLeftMouseUp
        event = Quartz.CGEventCreateMouseEvent(None, kind, loc, Quartz.kCGMouseButtonLeft)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)

    for n in (3, 2, 1):
        print(f"starting in {n}… (cursor on the game)")
        time.sleep(1.0)
    print(f"toggling the left button {hz:g}x/s for {seconds:g}s")
    period = 1.0 / hz
    held = False
    end = time.perf_counter() + seconds
    changes = 0
    try:
        while time.perf_counter() < end:
            held = not held
            button(held)
            changes += 1
            time.sleep(period)
    finally:
        button(False)
    print(f"{changes} button changes")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, default=0.0, help="screen grabs per second")
    ap.add_argument("--click-hz", type=float, default=0.0, help="button changes per second")
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()

    try:
        if args.click_hz > 0:
            click(args.click_hz, args.seconds)
        elif args.hz > 0:
            grab(args.hz, args.seconds)
        else:
            ap.print_help()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
