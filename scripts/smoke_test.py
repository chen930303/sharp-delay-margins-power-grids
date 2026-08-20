#!/usr/bin/env python3
"""Fast analytical and simulation smoke tests for CI/local use."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from modal import CRITICAL_DELAY, characteristic, continue_root
from certificate import certified_decay_rate, certified_delay_bound, small_gain_weight
from packet_traces import build_ring_events, sample_effective_age
from switching_emt import simulate_switching_emt


def main() -> None:
    before = continue_root(0.95 * CRITICAL_DELAY)
    at = continue_root(CRITICAL_DELAY)
    after = continue_root(1.05 * CRITICAL_DELAY)
    assert before.real < 0.0 < after.real
    assert abs(at.real) < 1.0e-10
    assert abs(characteristic(at, CRITICAL_DELAY)) < 1.0e-11
    events = build_ring_events(10, 2.0, 3901)
    rows = sample_effective_age(events, 2.0)
    age = np.asarray([row["effective_delay_s"] for row in rows])
    assert np.all(age >= -1.0e-12)
    assert np.max(age) < 1.0
    coupling = np.asarray([[0.0, 0.20], [0.20, 0.0]])
    communication = np.asarray([[0.0, 0.30], [0.30, 0.0]])
    q = np.asarray([0.90, 0.90])
    inertia = np.ones(2)
    total_damping = np.full(2, 2.10)
    weight = small_gain_weight(q, coupling, communication)
    rate_zero, _, gain_zero = certified_decay_rate(
        0.0, inertia, total_damping, q, coupling, communication, weight
    )
    rate_one, _, _ = certified_decay_rate(
        1.0, inertia, total_damping, q, coupling, communication, weight
    )
    assert gain_zero < 1.0
    assert 0.0 < rate_one < rate_zero
    age_budget, _ = certified_delay_bound(
        0.99 * rate_one, inertia, total_damping, q, coupling, communication, weight
    )
    assert age_budget > 1.0
    emt = simulate_switching_emt(events[0], horizon=0.005, step=2.0e-6,
                                 disturbance_time=1.0)
    assert np.all(np.isfinite(emt.phase_current_a))
    assert emt.metrics["switching_frequency_hz"] == 10_000.0
    print("Smoke tests passed.")


if __name__ == "__main__":
    main()
