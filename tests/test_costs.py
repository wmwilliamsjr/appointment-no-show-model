"""Run with:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from costs import best_threshold, breakeven_probability, net_savings, threshold_sweep  # noqa: E402

Y = [1, 1, 0, 0, 1, 0]
P = [0.9, 0.6, 0.55, 0.2, 0.1, 0.05]


def test_net_savings_hand_calculation():
    # threshold 0.5 calls 3 patients: 2 real no-shows (TP) and 1 who would come (FP)
    r = net_savings(Y, P, 0.5, slot_cost=200, call_cost=4, call_effect=0.25)
    assert (r["calls"], r["true_pos"], r["false_pos"], r["missed_no_shows"]) == (3, 2, 1, 1)
    assert r["dollars_saved"] == pytest.approx(2 * 0.25 * 200)    # 100
    assert r["net"] == pytest.approx(100 - 3 * 4)                  # 88


def test_threshold_above_one_calls_nobody():
    assert net_savings(Y, P, 1.01)["calls"] == 0


def test_sweep_finds_best_threshold():
    sweep = threshold_sweep(Y, P, slot_cost=200, call_cost=4, call_effect=0.25)
    assert len(sweep) == 101
    best = best_threshold(sweep)
    assert best["net"] == pytest.approx(sweep["net"].max())
    assert best["net"] >= 88


def test_breakeven_probability():
    assert breakeven_probability(196, 3, 0.25) == pytest.approx(3 / 49)