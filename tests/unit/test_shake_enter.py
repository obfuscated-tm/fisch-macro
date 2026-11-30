"""Auto shake presses Return, which makes Fisch shake for you.

Clicking the SHAKE circle needed it detected and located, and did not work.
"""

import pathlib
import sys
import time
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402
from src.macro import MacroEngine  # noqa: E402


class FakeController:
    def __init__(self):
        self.keys = []
        self.clicks = []

    def press_key(self, key="return", hold_seconds=0.03):
        self.keys.append(key)

    def mouse_click(self, x=None, y=None, jitter_px=0.0):
        self.clicks.append((x, y))


def _engine():
    eng = MacroEngine.__new__(MacroEngine)
    eng.controller = FakeController()
    eng._hunt_started_at = None
    eng._last_shake_click_time = 0.0
    eng._last_shake_press_time = 0.0
    eng._emit_log = lambda *_a, **_k: None
    return eng


NOTHING = SimpleNamespace(shake_pos=None, shake_confidence=0.0)
PROMPT = SimpleNamespace(shake_pos=(500, 300), shake_confidence=0.9)


def test_enter_is_the_default():
    assert Settings().shake_method == "enter"


def test_presses_return_without_a_detected_prompt():
    eng = _engine()
    settings = Settings(humanize=False)
    assert eng._try_click_shake(settings, NOTHING) is False
    assert eng.controller.keys == ["return"]
    assert eng.controller.clicks == []


def test_presses_are_spaced_by_the_interval():
    eng = _engine()
    settings = Settings(humanize=False, shake_enter_interval_seconds=0.125)
    eng._try_click_shake(settings, NOTHING)
    eng._try_click_shake(settings, NOTHING)
    assert len(eng.controller.keys) == 1
    eng._last_shake_press_time = time.time() - 0.2
    eng._try_click_shake(settings, NOTHING)
    assert len(eng.controller.keys) == 2


def test_a_detected_prompt_still_feeds_the_hunt_watchdog():
    eng = _engine()
    eng._hunt_started_at = time.time() - 60.0
    eng._try_click_shake(Settings(humanize=False), PROMPT)
    assert time.time() - eng._hunt_started_at < 1.0


def test_off_means_off():
    eng = _engine()
    eng._try_click_shake(Settings(shake_enabled=False), PROMPT)
    assert eng.controller.keys == [] and eng.controller.clicks == []


def test_click_mode_still_clicks():
    eng = _engine()
    settings = Settings(humanize=False, shake_method="click")
    assert eng._try_click_shake(settings, PROMPT) is True
    assert eng.controller.clicks and eng.controller.keys == []
