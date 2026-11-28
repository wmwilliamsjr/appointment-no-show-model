"""Turn model predictions into dollars: who should get a reminder call?"""
import numpy as np
import pandas as pd


def net_savings(y_true, prob, threshold: float, slot_cost: float = 196.0,
                call_cost: float = 3.0, call_effect: float = 0.25) -> dict:
    """Call every patient whose predicted no-show chance is >= threshold.
    A call costs `call_cost`; for real no-shows it prevents `call_effect` of the misses,
    and each prevented miss saves `slot_cost`. Returns counts and net dollars."""
    y = np.asarray(y_true).astype(int)
    flagged = np.asarray(prob) >= threshold
    tp = int((flagged & (y == 1)).sum())          # called, would have no-showed
    fp = int((flagged & (y == 0)).sum())          # called, would have come anyway
    calls = tp + fp
    saved = tp * call_effect * slot_cost
    cost = calls * call_cost
    return {"threshold": threshold, "calls": calls, "true_pos": tp, "false_pos": fp,
            "missed_no_shows": int(((~flagged) & (y == 1)).sum()),
            "dollars_saved": saved, "call_cost": cost, "net": saved - cost}


def threshold_sweep(y_true, prob, thresholds=None, **assumptions) -> pd.DataFrame:
    """Net dollars at every threshold from 0.00 to 1.00."""
    if thresholds is None:
        thresholds = np.round(np.arange(0, 1.0001, 0.01), 2)
    return pd.DataFrame([net_savings(y_true, prob, th, **assumptions) for th in thresholds])


def best_threshold(sweep: pd.DataFrame) -> pd.Series:
    """Row with the highest net savings."""
    return sweep.loc[sweep["net"].idxmax()]


def breakeven_probability(slot_cost: float = 196.0, call_cost: float = 3.0, call_effect: float = 0.25) -> float:
    """A call pays for itself when p * call_effect * slot_cost > call_cost."""
    return call_cost / (call_effect * slot_cost)