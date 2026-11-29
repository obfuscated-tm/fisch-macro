"""Reeling must not cost the game its frame rate.

Two things did. The reel loop grabbed the screen back to back with no pause,
and on macOS every grab has the window server composite and read back the
screen. And every hold or release went through pyautogui, which on macOS posts
a mouse-move event and sleeps ~20 ms around each button change.

These tests pin the two fixes: the loop waits out the rest of a tick, and on
macOS the button goes straight to Quartz as a single event.
"""

import pathlib
import sys
import time
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


# src.controller imports pyautogui at module scope, which needs a display.
# A stand-in with the attributes the controller touches is enough here.
class _FailSafe(Exception):
    pass


_fake_pyautogui = types.SimpleNamespace(
    FAILSAFE=True,
    PAUSE=0.0,
    FAILSAFE_POINTS=[(0, 0)],
    FailSafeException=_FailSafe,
    calls=[],
)
_fake_pyautogui.mouseDown = lambda *a, **k: _fake_pyautogui.calls.append("down")
_fake_pyautogui.mouseUp = lambda *a, **k: _fake_pyautogui.calls.append("up")


@pytest.fixture
def controller_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyautogui", _fake_pyautogui)
    sys.modules.pop("src.controller", None)
    import src.controller as module
    yield module
    sys.modules.pop("src.controller", None)


class _Point:
    def __init__(self, x, y):
        self.x, self.y = x, y


def _fake_quartz(cursor=(400, 300)):
    posted = []
    q = types.SimpleNamespace(
        kCGEventLeftMouseDown="down",
        kCGEventLeftMouseUp="up",
        kCGMouseButtonLeft=0,
        kCGHIDEventTap="hid",
        posted=posted,
    )
    q.CGEventCreate = lambda source: None
    q.CGEventGetLocation = lambda event: _Point(*cursor)
    q.CGEventCreateMouseEvent = lambda src, kind, loc, button: (kind, loc.x, loc.y)
    q.CGEventPost = lambda tap, event: posted.append(event)
    return q


def test_macos_hold_and_release_post_one_button_event_each(controller_module, monkeypatch):
    quartz = _fake_quartz()
    monkeypatch.setattr(controller_module.sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    _fake_pyautogui.calls.clear()

    ctl = controller_module.Controller()
    ctl.mouse_hold()
    ctl.mouse_hold()          # already held: nothing more is sent
    ctl.mouse_release()

    assert quartz.posted == [("down", 400, 300), ("up", 400, 300)]
    assert _fake_pyautogui.calls == [], "pyautogui's slow path should not run"


def test_macos_failsafe_corner_still_stops_a_press(controller_module, monkeypatch):
    quartz = _fake_quartz(cursor=(0, 0))
    monkeypatch.setattr(controller_module.sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "Quartz", quartz)

    ctl = controller_module.Controller()
    with pytest.raises(_FailSafe):
        ctl.mouse_hold()
    assert quartz.posted == []


def test_release_is_posted_even_in_the_failsafe_corner(controller_module, monkeypatch):
    quartz = _fake_quartz(cursor=(0, 0))
    monkeypatch.setattr(controller_module.sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "Quartz", quartz)

    ctl = controller_module.Controller()
    ctl._mouse_held = True
    ctl.mouse_release()
    assert quartz.posted == [("up", 0, 0)]
    assert ctl._mouse_held is False


def test_other_platforms_keep_pyautogui(controller_module, monkeypatch):
    monkeypatch.setattr(controller_module.sys, "platform", "linux")
    _fake_pyautogui.calls.clear()

    ctl = controller_module.Controller()
    ctl.mouse_hold()
    ctl.mouse_release()
    assert _fake_pyautogui.calls == ["down", "up"]


def test_reel_tick_waits_out_the_rest_of_the_frame():
    from src.config import Settings
    from src.macro import MacroEngine

    settings = Settings()
    settings.reel_max_fps = 50.0
    started = time.perf_counter() - 0.005          # 5 ms of work done
    remaining = MacroEngine._reel_tick_remaining(settings, started)
    assert 0.010 < remaining <= 0.015

    slow = time.perf_counter() - 0.05              # already over budget
    assert MacroEngine._reel_tick_remaining(settings, slow) == 0.0

    settings.reel_max_fps = 0.0                    # cap disabled
    assert MacroEngine._reel_tick_remaining(settings, started) == 0.0


def test_button_changes_respect_the_minimum_dwell(monkeypatch):
    from src.config import Settings
    from src.macro import MacroEngine

    engine = MacroEngine.__new__(MacroEngine)
    engine._button_state = False
    engine._last_button_change = 0.0
    settings = Settings()
    settings.min_button_dwell_seconds = 0.15

    clock = [100.0]
    monkeypatch.setattr("src.macro.time.perf_counter", lambda: clock[0])

    assert engine._dwell_gated(True, settings) is True      # first change goes through
    clock[0] += 0.05
    assert engine._dwell_gated(False, settings) is True     # too soon: stays held
    clock[0] += 0.11
    assert engine._dwell_gated(False, settings) is False    # dwell elapsed

    settings.min_button_dwell_seconds = 0.0
    assert engine._dwell_gated(True, settings) is True      # no floor: immediate
