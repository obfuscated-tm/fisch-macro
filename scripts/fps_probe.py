"""Find out whether screen grabs alone drag Roblox's frame rate down.

Grabs a small strip of the screen at a fixed rate and does nothing else: no
clicks, no detection, no GUI. Reel by hand in Roblox while it runs and watch
Shift+F5. If the game's FPS drops the way it does under the macro, the screen
grabs are the cost; if it stays put, something else in the macro is.

    python3 scripts/fps_probe.py              # 15 grabs/s for 30 s
    python3 scripts/fps_probe.py --hz 60
    python3 scripts/fps_probe.py --hz 0       # just wait, as a baseline

Ctrl+C stops it early.
"""

import argparse
import time

import mss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, default=15.0, help="grabs per second (0 = none)")
    ap.add_argument("--seconds", type=float, default=30.0)
    args = ap.parse_args()

    with mss.mss() as sct:
        mon = sct.monitors[1]
        region = {
            "left": mon["left"] + mon["width"] // 3,
            "top": mon["top"] + int(mon["height"] * 0.84),
            "width": mon["width"] // 3,
            "height": max(20, mon["height"] // 30),
        }
        print(f"grabbing {region['width']}x{region['height']} at {args.hz:g}/s "
              f"for {args.seconds:g}s — reel by hand and watch Shift+F5")

        period = 1.0 / args.hz if args.hz > 0 else None
        end = time.perf_counter() + args.seconds
        grabs, grab_time = 0, 0.0
        try:
            while time.perf_counter() < end:
                started = time.perf_counter()
                if period is not None:
                    sct.grab(region)
                    grab_time += time.perf_counter() - started
                    grabs += 1
                    time.sleep(max(0.0, period - (time.perf_counter() - started)))
                else:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            pass

    if grabs:
        print(f"{grabs} grabs, {grab_time / grabs * 1000:.1f} ms each on average")
    else:
        print("no grabs (baseline)")


if __name__ == "__main__":
    main()
