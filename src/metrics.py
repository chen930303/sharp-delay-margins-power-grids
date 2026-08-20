"""Metrics and tidy-data helpers used by every validation script."""

from __future__ import annotations

import numpy as np


def settling_time(
    time: np.ndarray,
    signal: np.ndarray,
    start: float,
    tolerance: float,
) -> float:
    envelope = np.max(np.abs(signal), axis=1)
    eligible = np.flatnonzero(time >= start)
    suffix_max = np.maximum.accumulate(envelope[::-1])[::-1]
    settled = eligible[suffix_max[eligible] <= tolerance]
    return float(time[settled[0]]) if settled.size else float("nan")


def network_metrics(
    time: np.ndarray,
    angle: np.ndarray,
    frequency: np.ndarray,
    control: np.ndarray,
    step_time: float,
    tail_start: float,
    operating_angle: np.ndarray | None = None,
) -> dict[str, float]:
    dt = float(time[1] - time[0])
    rocof = np.diff(frequency, axis=0) / dt
    error_separation = np.max(angle, axis=1) - np.min(angle, axis=1)
    if operating_angle is None:
        total_angle = angle
    else:
        total_angle = angle + np.asarray(operating_angle, dtype=float)[None, :]
    total_separation = np.max(total_angle, axis=1) - np.min(total_angle, axis=1)
    effort_integrand = np.sum(control**2, axis=1)
    return {
        "frequency_nadir_rad_s": float(np.min(frequency)),
        "max_abs_frequency_rad_s": float(np.max(np.abs(frequency))),
        "max_abs_rocof_rad_s2": float(np.max(np.abs(rocof))),
        "settling_time_1e-3_s": settling_time(time, frequency, step_time, 1.0e-3),
        "max_angle_error_spread_rad": float(np.max(error_separation)),
        "max_total_phase_separation_rad": float(np.max(total_separation)),
        "peak_supplementary_power_pu": float(np.max(np.abs(control))),
        "control_effort_pu2_s": float(np.trapezoid(effort_integrand, time)),
        "tail_max_frequency_rad_s": float(
            np.max(np.abs(frequency[time >= tail_start]))
        ),
        "final_max_angle_error_rad": float(np.max(np.abs(angle[-1]))),
        "stable_phase_security": float(np.max(total_separation) < np.pi / 2),
    }


def tidy_trajectory(
    case_name: str,
    controller: str,
    buses: np.ndarray,
    time: np.ndarray,
    angle: np.ndarray,
    frequency: np.ndarray,
    control: np.ndarray,
    stride: int,
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for k in range(0, time.size, stride):
        for node, bus in enumerate(buses):
            rows.append(
                {
                    "case": case_name,
                    "controller": controller,
                    "time_s": float(time[k]),
                    "node_index": node + 1,
                    "source_bus": int(bus),
                    "angle_error_rad": float(angle[k, node]),
                    "frequency_error_rad_s": float(frequency[k, node]),
                    "supplementary_power_pu": float(control[k, node]),
                }
            )
    return rows
