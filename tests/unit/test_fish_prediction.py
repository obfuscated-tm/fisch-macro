"""The predicted fish must not jump around on detector glitches.

The detector sometimes reports a glyph or a split segment as the fish for a
frame or two. Before, that jump went straight into the aim point and, through
a 5-sample velocity, into a lead of up to 0.12 of the track -- more than half
of a narrow bar. These pin the guards that stop it.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.reel_controller import ControlParams, ReelController  # noqa: E402

DT = 1 / 60


def _feed(ctrl, xs, t0=0.0, **kw):
    out = []
    for i, x in enumerate(xs):
        out.append(ctrl.decide(x, 0.5, now=t0 + i * DT, **kw))
    return out


def test_a_short_latch_never_reaches_the_aim_point():
    ctrl = ReelController(ControlParams())
    readings = [0.5] * 8 + [0.58, 0.58] + [0.5] * 5      # two-frame glyph latch
    aims = [d.fish_projected for d in _feed(ctrl, readings)]
    assert max(abs(a - 0.5) for a in aims) < 0.01


def test_clean_motion_passes_through_without_lag():
    ctrl = ReelController(ControlParams())
    xs = [0.4 + 0.004 * i for i in range(12)]
    last = _feed(ctrl, xs)[-1]
    assert abs(last.fish_projected - xs[-1]) < 1e-9


def test_lead_is_capped_by_the_bar_width():
    ctrl = ReelController(ControlParams(lead_seconds=0.5))
    xs = [0.2 + 0.03 * i for i in range(12)]              # 1.8 tracks/s
    last = _feed(ctrl, xs, bar_width=0.2)[-1]
    assert abs(last.fish_projected - xs[-1]) <= 0.25 * 0.2 + 1e-9


def test_history_is_dropped_after_a_long_gap():
    ctrl = ReelController(ControlParams(lead_seconds=0.07))
    _feed(ctrl, [0.2] * 6)
    after = ctrl.decide(0.7, 0.5, now=1.0)                # fish reappears elsewhere
    assert after.fish_velocity == 0.0
    assert after.fish_projected == 0.7
