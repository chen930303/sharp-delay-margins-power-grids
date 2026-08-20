#!/usr/bin/env python3
"""Run every experiment and regenerate all data and figures."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np

from averaged_converter import simulate_averaged_converter
from certificate import certified_decay_rate, small_gain_weight
from matpower import MATPOWER_COMMIT, RAW_BASE, kron_reduced_case, load_case
from metrics import network_metrics, tidy_trajectory
from modal import (
    CRITICAL_DELAY,
    characteristic,
    continue_root,
    exact_margin,
    simulate_scalar_dde,
)
from packet_traces import LinkEvents, build_ring_events, maximum_effective_age, sample_effective_age
from phasor import simulate_phasor
from switching_emt import simulate_switching_emt


CONTROLLERS = (
    "primary_only",
    "conventional_async_secondary",
    "dapi",
    "proposed_operating_point",
    "proposed_robust",
)

DAPI_GAIN_GRID = (0.10, 0.20, 0.40, 0.80, 1.20)
DAPI_CANDIDATES = tuple(
    (integral_gain, consensus_gain)
    for integral_gain in DAPI_GAIN_GRID
    for consensus_gain in DAPI_GAIN_GRID
)


def calibrate_dapi(matpower_dir: Path | None) -> dict:
    """Tune the benchmark once on a synchronous case39 training scenario."""
    source = load_case("case39", ROOT / "data/raw/cache", matpower_dir)
    reduced = kron_reduced_case(source)
    horizon = 25.0
    emission = np.arange(0.020, horizon + 0.010, 0.020)
    node_count = reduced["coupling"].shape[0]
    synchronous = [
        LinkEvents((receiver - 1) % node_count, receiver, emission, emission,
                   emission.size, 0)
        for receiver in range(node_count)
    ]
    rows = []
    for integral_gain, consensus_gain in DAPI_CANDIDATES:
        result = simulate_phasor(
            reduced["coupling"], reduced["operating_angle_rad"], synchronous,
            "dapi", horizon=horizon, step=0.004,
            dapi_integral_gain=integral_gain,
            dapi_consensus_gain=consensus_gain,
        )
        metrics = network_metrics(
            result.time, result.angle, result.frequency, result.control,
            step_time=1.0, tail_start=20.0,
            operating_angle=reduced["operating_angle_rad"],
        )
        rows.append({
            "integral_gain": integral_gain,
            "consensus_gain": consensus_gain,
            "training_case": "case39_synchronous_no_delay",
            **metrics,
        })
    feasible = [row for row in rows if np.isfinite(row["settling_time_1e-3_s"])
                and row["stable_phase_security"] == 1.0]
    if not feasible:
        raise RuntimeError("No feasible DAPI calibration candidate")
    selected = min(feasible, key=lambda row: (row["settling_time_1e-3_s"], row["control_effort_pu2_s"]))
    for row in rows:
        row["selected"] = int(row is selected)
    write_csv(ROOT / "data/processed/dapi_calibration.csv", rows)
    return {
        "integral_gain": selected["integral_gain"],
        "consensus_gain": selected["consensus_gain"],
        "protocol": "minimum 1e-3 settling time among phase-secure candidates on synchronous case39; effort breaks ties",
        "candidate_count": len(rows),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def configure_plots() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 9.5,
            "axes.titlesize": 9.5,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def modal_validation() -> dict:
    factors = (0.95, 1.00, 1.05)
    root_rows = []
    trajectory_rows = []
    delay_rows = []
    traces = {}
    for factor in factors:
        delay = factor * CRITICAL_DELAY
        value = continue_root(delay)
        root_rows.append(
            {
                "tau_over_tau_cr": factor,
                "delay_s": delay,
                "root_real_s_inv": value.real,
                "root_imag_s_inv": value.imag,
                "characteristic_residual": abs(characteristic(value, delay)),
            }
        )
        time, position, velocity = simulate_scalar_dde(delay)
        traces[factor] = (time, position, velocity)
        for k in range(0, time.size, 10):
            trajectory_rows.append(
                {
                    "tau_over_tau_cr": factor,
                    "time_s": float(time[k]),
                    "position": float(position[k]),
                    "velocity_s_inv": float(velocity[k]),
                }
            )
        delay_rows.extend(
            {
                "tau_over_tau_cr": factor,
                "time_s": float(value),
                "delay_s": delay,
            }
            for value in np.arange(0.0, 250.0 + 0.05 / 2, 0.05)
        )
    write_csv(ROOT / "data/processed/modal_root_continuation.csv", root_rows)
    write_csv(ROOT / "data/processed/modal_trajectories.csv", trajectory_rows)
    write_csv(ROOT / "data/processed/modal_delay_trajectories.csv", delay_rows)

    figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)
    axes[0].axhline(0.0, color="#555555", linewidth=0.8)
    axes[0].plot(
        [row["tau_over_tau_cr"] for row in root_rows],
        [row["root_real_s_inv"] for row in root_rows],
        "o-",
        color="#8b1e3f",
        linewidth=1.5,
    )
    axes[0].set_xlabel(r"Delay ratio, $\tau/\tau_{\rm cr}$")
    axes[0].set_ylabel(r"Continued root real part (s$^{-1}$)")
    axes[0].set_title("Independent root continuation")
    for factor, (time, position, _) in traces.items():
        axes[1].semilogy(
            time,
            np.maximum(np.abs(position), 1.0e-9),
            linewidth=1.2,
            label=rf"$\tau={factor:.2f}\tau_{{\rm cr}}$",
        )
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Absolute modal coordinate")
    axes[1].set_title("Time-domain sign check")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(True, which="both", color="#d4d4d4", linewidth=0.5)
        axis.spines[["top", "right"]].set_visible(False)
    for extension in ("pdf", "png"):
        figure.savefig(
            ROOT / f"figures/modal_boundary_validation.{extension}",
            dpi=300 if extension == "png" else None,
            bbox_inches="tight",
        )
    plt.close(figure)

    mu_critical = (1.0 + np.sqrt(1.0 - 0.8**2)) / (2.0 * 0.8**2)
    inertia = np.linspace(mu_critical + 1.0e-4, 4.0, 700)
    margin = np.asarray([exact_margin(value) for value in inertia])
    fig, ax = plt.subplots(figsize=(6.7, 3.25), constrained_layout=True)
    ax.axvspan(0.45, mu_critical, color="#d9ead3", alpha=0.85)
    ax.plot(inertia, margin, color="#1f4e79", linewidth=2.1)
    ax.axvline(mu_critical, color="#9c2f2f", linestyle="--", linewidth=1.4)
    ax.set(xlim=(0.45, 4.0), ylim=(0.0, 3.25))
    ax.set_xlabel(r"Normalized virtual inertia, $\mu=M\lambda/D^2$")
    ax.set_ylabel(r"Exact normalized delay margin, $\tau_{\rm cr}\lambda/D$")
    ax.set_title(r"Theorem-generated inertia--delay map ($\kappa=0.8$)")
    ax.grid(True, color="#cccccc", linewidth=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    for extension in ("pdf", "png"):
        fig.savefig(
            ROOT / f"figures/inertia_delay_design_map.{extension}",
            dpi=300 if extension == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)
    return {"critical_delay_s": CRITICAL_DELAY, "roots": root_rows}


def run_network_case(
    case_name: str,
    horizon: float,
    step: float,
    refined_step: float,
    seed: int,
    matpower_dir: Path | None,
    dapi_tuning: dict,
) -> tuple[dict, dict]:
    source_case = load_case(case_name, ROOT / "data/raw/cache", matpower_dir)
    reduced = kron_reduced_case(source_case)
    coupling = reduced["coupling"]
    buses = reduced["generator_bus"]
    operating_angle = reduced["operating_angle_rad"]
    events = build_ring_events(coupling.shape[0], horizon, seed)
    delay_rows = sample_effective_age(events, horizon)
    write_csv(ROOT / f"data/processed/{case_name}_packet_delay_trace.csv", delay_rows)

    all_metrics = []
    all_trajectory = []
    results = {}
    for controller in CONTROLLERS:
        result = simulate_phasor(
            coupling,
            operating_angle,
            events,
            controller,
            horizon=horizon,
            step=step,
            dapi_integral_gain=dapi_tuning["integral_gain"],
            dapi_consensus_gain=dapi_tuning["consensus_gain"],
        )
        results[controller] = result
        metrics = network_metrics(
            result.time,
            result.angle,
            result.frequency,
            result.control,
            step_time=1.0,
            tail_start=horizon - 5.0,
            operating_angle=operating_angle,
        )
        all_metrics.append(
            {
                "case": case_name,
                "controller": controller,
                "integration_step_s": step,
                "node_count": coupling.shape[0],
                **metrics,
            }
        )
        export_controllers = (
            CONTROLLERS
            if case_name == "case39"
            else ("dapi", "proposed_operating_point", "proposed_robust")
        )
        if controller in export_controllers:
            stride = max(1, int(round(0.020 / step)))
            all_trajectory.extend(
                tidy_trajectory(
                    case_name,
                    controller,
                    buses,
                    result.time,
                    result.angle,
                    result.frequency,
                    result.control,
                    stride,
                )
            )

    refined = simulate_phasor(
        coupling,
        operating_angle,
        events,
        "proposed_robust",
        horizon=horizon,
        step=refined_step,
    )
    nominal = results["proposed_robust"]
    convergence = {
        "case": case_name,
        "nominal_step_s": step,
        "refined_step_s": refined_step,
        "final_angle_vector_max_difference_rad": float(
            np.max(np.abs(nominal.angle[-1] - refined.angle[-1]))
        ),
        "final_frequency_vector_max_difference_rad_s": float(
            np.max(np.abs(nominal.frequency[-1] - refined.frequency[-1]))
        ),
    }
    write_csv(ROOT / f"data/processed/{case_name}_metrics.csv", all_metrics)
    write_csv(ROOT / f"data/processed/{case_name}_trajectories.csv", all_trajectory)

    parameter_rows = []
    proposed = results["proposed_robust"]
    for node, bus in enumerate(buses):
        parameter_rows.append(
            {
                "case": case_name,
                "node_index": node + 1,
                "source_bus": int(bus),
                "inertia": float(np.linspace(0.75, 1.25, len(buses))[node]),
                "physical_damping": 0.08,
                "anchor_gain": 0.80 if node % 5 == 0 else 0.0,
                "communication_gain": 0.75,
                "robust_q": float(proposed.robust_q[node]),
                "operating_q": float(proposed.operating_q[node]),
                "robust_added_damping": float(proposed.certified_damping[node]),
                "operating_added_damping": float(proposed.operating_damping[node]),
            }
        )
    write_csv(ROOT / f"data/processed/{case_name}_parameters.csv", parameter_rows)

    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), constrained_layout=True)
    sampled_time = np.unique([row["time_s"] for row in delay_rows])
    delay_matrix = np.asarray(
        [row["effective_delay_s"] for row in delay_rows], dtype=float
    ).reshape(sampled_time.size, coupling.shape[0])
    max_delay = np.max(delay_matrix, axis=1)
    mean_delay = np.mean(delay_matrix, axis=1)
    axes[0].plot(sampled_time, max_delay, color="#9c2f2f", label="Maximum")
    axes[0].plot(sampled_time, mean_delay, color="#1f4e79", label="Mean")
    axes[0].set_title("Replayed packet age")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Effective delay (s)")
    axes[0].legend(frameon=False)
    colors = {
        "primary_only": "#6c757d",
        "conventional_async_secondary": "#9c2f2f",
        "dapi": "#7b4ab5",
        "proposed_operating_point": "#2a7f62",
        "proposed_robust": "#1f4e79",
    }
    labels = {
        "primary_only": "Primary only",
        "conventional_async_secondary": "No certified damping",
        "dapi": "Matched-damping DAPI",
        "proposed_operating_point": "Proposed, operating-point",
        "proposed_robust": "Proposed, robust",
    }
    for controller in CONTROLLERS:
        result = results[controller]
        axes[1].semilogy(
            result.time,
            np.maximum(np.max(np.abs(result.frequency), axis=1), 1.0e-8),
            color=colors[controller],
            linewidth=1.2,
            label=labels[controller],
        )
    axes[1].set_title("Maximum frequency error")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel(r"Error (rad s$^{-1}$)")
    axes[1].legend(frameon=False, fontsize=7)
    proposed = results["proposed_robust"]
    for trajectory in proposed.frequency.T:
        axes[2].plot(proposed.time, trajectory, linewidth=0.55, alpha=0.70)
    axes[2].set_title("All robust trajectories")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel(r"Frequency error (rad s$^{-1}$)")
    for axis in axes:
        axis.grid(True, which="both", color="#d4d4d4", linewidth=0.45)
        axis.spines[["top", "right"]].set_visible(False)
    for extension in ("pdf", "png"):
        figure.savefig(
            ROOT / f"figures/{case_name}_packet_validation.{extension}",
            dpi=300 if extension == "png" else None,
            bbox_inches="tight",
        )
    plt.close(figure)

    trace_stats = {
        "case": case_name,
        "maximum_effective_delay_s": maximum_effective_age(events, horizon),
        "sampled_maximum_effective_delay_s": float(
            max(row["effective_delay_s"] for row in delay_rows)
        ),
        "mean_effective_delay_s": float(
            np.mean([row["effective_delay_s"] for row in delay_rows])
        ),
        "emitted_packets": int(sum(link.emitted_packets for link in events)),
        "dropped_packets": int(sum(link.dropped_packets for link in events)),
    }
    source = {
        "case": case_name,
        "upstream_url": f"{RAW_BASE}/{case_name}.m",
        "sha256": source_case["sha256"],
        "matpower_commit": MATPOWER_COMMIT,
        "generator_node_count": int(coupling.shape[0]),
        "normalization_scale": float(reduced["normalization_scale"][0]),
    }
    return {
        "metrics": all_metrics,
        "convergence": convergence,
        "trace": trace_stats,
    }, source


def decay_rate_validation(matpower_dir: Path | None) -> dict:
    """Evaluate the new communication-age--decay-rate certificate."""
    rows = []
    summaries = {}
    colors = {"case39": "#1f4e79", "case118": "#9c2f2f"}
    figure, axis = plt.subplots(figsize=(6.7, 3.25), constrained_layout=True)
    for case_name in ("case39", "case118"):
        source_case = load_case(case_name, ROOT / "data/raw/cache", matpower_dir)
        reduced = kron_reduced_case(source_case)
        coupling = reduced["coupling"]
        operating_angle = reduced["operating_angle_rad"]
        node_count = coupling.shape[0]
        inertia = np.linspace(0.75, 1.25, node_count)
        physical_damping = np.full(node_count, 0.08)
        anchor = np.zeros(node_count)
        anchor[::5] = 0.80
        communication_gain = 0.75
        communication = np.zeros_like(coupling)
        for receiver in range(node_count):
            sender = (receiver - 1) % node_count
            communication[receiver, sender] = communication_gain
        angle_difference = operating_angle[:, None] - operating_angle[None, :]
        operating_coupling = coupling * np.cos(angle_difference)
        robust_q = anchor + np.sum(coupling, axis=1) + communication_gain
        operating_q = anchor + np.sum(operating_coupling, axis=1) + communication_gain
        added_damping = np.maximum(
            0.0, 2.0 * np.sqrt(inertia * robust_q) - physical_damping
        ) + 0.05
        total_damping = physical_damping + added_damping
        weight = small_gain_weight(operating_q, operating_coupling, communication)
        delay_bounds = np.linspace(0.0, 1.20, 61)
        rates = []
        zero_ratio = None
        for delay_bound in delay_bounds:
            rate, _, ratio = certified_decay_rate(
                float(delay_bound), inertia, total_damping, operating_q,
                operating_coupling, communication, weight,
            )
            zero_ratio = ratio
            rates.append(rate)
            rows.append({
                "case": case_name,
                "delay_bound_s": float(delay_bound),
                "certified_decay_rate_s_inv": rate,
                "weighted_static_gain_ratio": ratio,
                "minimum_local_pole_s_inv": float(np.min(
                    (total_damping - np.sqrt(total_damping**2 - 4.0 * inertia * operating_q))
                    / (2.0 * inertia)
                )),
            })
        rates_array = np.asarray(rates)
        axis.plot(delay_bounds, rates_array, color=colors[case_name], linewidth=2.0,
                  label=case_name)
        summaries[case_name] = {
            "weighted_static_gain_ratio": float(zero_ratio),
            "certified_rate_at_zero_delay_s_inv": float(rates_array[0]),
            "certified_rate_at_0p90_s_s_inv": float(rates_array[45]),
            "certified_rate_at_1p20_s_s_inv": float(rates_array[-1]),
            "minimum_weight": float(np.min(weight)),
            "maximum_weight": float(np.max(weight)),
        }
    write_csv(ROOT / "data/processed/certified_decay_rate.csv", rows)
    axis.set_xlabel(r"Admissible information-age bound, $H$ (s)")
    axis.set_ylabel(r"Certified decay rate, $\eta_{\rm cert}$ (s$^{-1}$)")
    axis.set_title("Worst-case communication age versus certified recovery rate")
    axis.grid(True, color="#cccccc", linewidth=0.55)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    for extension in ("pdf", "png"):
        figure.savefig(ROOT / f"figures/certified_decay_rate.{extension}",
                       dpi=300 if extension == "png" else None,
                       bbox_inches="tight")
    plt.close(figure)
    return summaries


def switching_emt_validation() -> dict:
    events = build_ring_events(10, 2.0, 3901)
    result = simulate_switching_emt(events[0])
    refined = simulate_switching_emt(events[0], step=1.0e-6)
    result.metrics.update({
        "refined_integration_step_s": 1.0e-6,
        "step_halving_tail_frequency_difference_rad_s": abs(
            result.metrics["tail_max_frequency_error_rad_s"]
            - refined.metrics["tail_max_frequency_error_rad_s"]),
        "step_halving_peak_current_difference_pu": abs(
            result.metrics["maximum_current_pu_peak"]
            - refined.metrics["maximum_current_pu_peak"]),
        "step_halving_minimum_dc_voltage_difference_pu": abs(
            result.metrics["minimum_dc_voltage_pu"]
            - refined.metrics["minimum_dc_voltage_pu"]),
    })
    write_csv(ROOT / "data/processed/switching_emt_metrics.csv", [result.metrics])
    rows = []
    for k in range(result.time.size):
        rows.append({
            "time_s": float(result.time[k]),
            "frequency_error_rad_s": float(result.frequency_error[k]),
            "angle_error_rad": float(result.angle_error[k]),
            "active_power_pu": float(result.active_power_pu[k]),
            "dc_voltage_pu": float(result.dc_voltage_pu[k]),
            "current_peak_pu": float(result.current_pu[k]),
            "phase_a_current_a": float(result.phase_current_a[k]),
            "phase_a_bridge_voltage_v": float(result.phase_voltage_v[k]),
            "upper_switch_a": int(result.switch_a[k]),
        })
    write_csv(ROOT / "data/processed/switching_emt_trajectories.csv", rows)
    delay_rows = []
    for instant in np.arange(0.0, 2.0 + 0.001 / 2, 0.001):
        source = events[0].held_source_time(float(instant))
        delay_rows.append({"time_s": float(instant), "source_timestamp_s": source,
                           "effective_delay_s": float(instant - source)})
    write_csv(ROOT / "data/processed/switching_emt_delay_trace.csv", delay_rows)

    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), constrained_layout=True)
    # The complete 10-us trajectories remain in CSV.  The two slow/envelope
    # panels are decimated only for rendering so that vector-PDF backends do
    # not receive hundreds of thousands of nearly collinear path vertices.
    display = slice(None, None, 10)
    axes[0].plot(result.time[display], result.frequency_error[display],
                 color="#1f4e79", linewidth=1.0)
    axes[0].axvline(0.50, color="#777777", linestyle="--", linewidth=0.7)
    axes[0].axvspan(1.05, 1.15, color="#ead1dc", alpha=0.75)
    axes[0].set_title("Outer-loop frequency")
    axes[0].set_ylabel(r"Error (rad s$^{-1}$)")
    axes[1].plot(result.time[display], result.current_pu[display],
                 color="#9c2f2f", linewidth=0.85)
    axes[1].axhline(1.20, color="#333333", linestyle="--", linewidth=0.75, label="Limiter")
    axes[1].plot(result.time[display], result.dc_voltage_pu[display],
                 color="#2a7f62", linewidth=0.85, label=r"$v_{dc}$")
    axes[1].set_title("Current and DC link")
    axes[1].set_ylabel("Per unit")
    axes[1].legend(frameon=False, fontsize=7)
    zoom = (result.time >= 1.30) & (result.time <= 1.34)
    axes[2].plot(result.time[zoom], result.phase_voltage_v[zoom] / 400.0,
                 color="#6c757d", linewidth=0.45, label=r"$v_a/400$")
    axes[2].plot(result.time[zoom], result.phase_current_a[zoom] / 100.0,
                 color="#1f4e79", linewidth=0.8, label=r"$i_a/100$")
    axes[2].set_title("Explicit PWM waveform")
    axes[2].set_ylabel("Scaled waveform")
    axes[2].legend(frameon=False, fontsize=7)
    for axis in axes:
        axis.set_xlabel("Time (s)")
        axis.grid(True, color="#d4d4d4", linewidth=0.45)
        axis.spines[["top", "right"]].set_visible(False)
    for extension in ("pdf", "png"):
        figure.savefig(ROOT / f"figures/switching_emt_validation.{extension}",
                       dpi=300 if extension == "png" else None,
                       bbox_inches="tight")
    plt.close(figure)
    return result.metrics


def averaged_validation(matpower_dir: Path | None) -> dict:
    source_case = load_case("case39", ROOT / "data/raw/cache", matpower_dir)
    reduced = kron_reduced_case(source_case)
    events = build_ring_events(10, 30.0, 3901)
    result = simulate_averaged_converter(
        reduced["coupling"], reduced["operating_angle_rad"], events,
        horizon=30.0,
    )
    metrics = network_metrics(
        result.time,
        result.angle,
        result.frequency,
        result.delivered_power,
        step_time=1.0,
        tail_start=12.0,
        operating_angle=reduced["operating_angle_rad"],
    )
    metrics.update(
        {
            "saturation_fraction": result.saturation_fraction,
            "minimum_dc_voltage_pu": float(np.min(result.dc_voltage_pu)),
            "maximum_dc_voltage_pu": float(np.max(result.dc_voltage_pu)),
        }
    )
    rows = []
    stride = 10
    for k in range(0, result.time.size, stride):
        for node in range(result.angle.shape[1]):
            rows.append(
                {
                    "time_s": float(result.time[k]),
                    "node_index": node + 1,
                    "angle_error_rad": float(result.angle[k, node]),
                    "frequency_error_rad_s": float(result.frequency[k, node]),
                    "commanded_power_pu": float(result.command[k, node]),
                    "delivered_power_pu": float(result.delivered_power[k, node]),
                    "dc_voltage_pu": float(result.dc_voltage_pu[k, node]),
                }
            )
    write_csv(ROOT / "data/processed/averaged_converter_trajectories.csv", rows)
    write_csv(ROOT / "data/processed/averaged_converter_metrics.csv", [metrics])

    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
    axes[0].plot(result.time, result.frequency, linewidth=0.65)
    axes[0].set_title("Frequency states")
    axes[0].set_ylabel(r"Error (rad s$^{-1}$)")
    axes[1].plot(result.time, result.delivered_power, linewidth=0.65)
    axes[1].axhline(0.05, color="#9c2f2f", linestyle="--", linewidth=0.8)
    axes[1].axhline(-0.05, color="#9c2f2f", linestyle="--", linewidth=0.8)
    axes[1].set_title("Delivered active power")
    axes[1].set_ylabel("Power (p.u.)")
    axes[2].plot(result.time, result.dc_voltage_pu, linewidth=0.65)
    axes[2].set_title("DC-energy proxy")
    axes[2].set_ylabel("DC voltage (p.u.)")
    for axis in axes:
        axis.set_xlabel("Time (s)")
        axis.grid(True, color="#d4d4d4", linewidth=0.45)
        axis.spines[["top", "right"]].set_visible(False)
    for extension in ("pdf", "png"):
        figure.savefig(
            ROOT / f"figures/averaged_converter_validation.{extension}",
            dpi=300 if extension == "png" else None,
            bbox_inches="tight",
        )
    plt.close(figure)
    return metrics


def write_data_dictionary() -> None:
    rows = [
        {"file_pattern": "modal_root_continuation.csv", "unit_of_observation": "delay factor", "description": "Continued characteristic root and residual around the exact crossing"},
        {"file_pattern": "modal_trajectories.csv", "unit_of_observation": "time and delay factor", "description": "Scalar DDE modal position and velocity"},
        {"file_pattern": "modal_delay_trajectories.csv", "unit_of_observation": "time and delay factor", "description": "Constant-delay inputs used in scalar DDE replay"},
        {"file_pattern": "case*_packet_delay_trace.csv", "unit_of_observation": "time and directed link", "description": "Held source timestamp and effective information age"},
        {"file_pattern": "case*_trajectories.csv", "unit_of_observation": "time, controller, node", "description": "Downsampled angle, frequency and supplementary power trajectories"},
        {"file_pattern": "case*_metrics.csv", "unit_of_observation": "controller", "description": "Performance, effort and phase-security metrics"},
        {"file_pattern": "case*_parameters.csv", "unit_of_observation": "node", "description": "Inertia, gains, q values and certified damping"},
        {"file_pattern": "certified_decay_rate.csv", "unit_of_observation": "case and admissible delay bound", "description": "Fixed-weight uniform exponential decay-rate certificate"},
        {"file_pattern": "averaged_converter_trajectories.csv", "unit_of_observation": "time and node", "description": "Filtered, saturated power-actuator stress-test trajectories"},
        {"file_pattern": "dapi_calibration.csv", "unit_of_observation": "candidate gain pair", "description": "Fixed-grid synchronous-training sweep for the matched-damping DAPI benchmark"},
        {"file_pattern": "switching_emt_*.csv", "unit_of_observation": "time or experiment", "description": "Explicit two-level PWM bridge, LCL filter and DC-link EMT stress test"},
        {"file_pattern": "validation_summary.json", "unit_of_observation": "experiment", "description": "Machine-readable roll-up and integration convergence checks"},
    ]
    write_csv(ROOT / "data/data_dictionary.csv", rows)


def json_safe(value):
    """Replace non-finite NumPy/Python floats by JSON null."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--matpower-data-dir",
        type=Path,
        default=None,
        help="Optional local MATPOWER data directory containing case39.m and case118.m",
    )
    args = parser.parse_args()
    configure_plots()
    modal_summary = modal_validation()
    dapi = calibrate_dapi(args.matpower_data_dir)
    case39, source39 = run_network_case("case39", 25.0, 0.002, 0.001, 3901, args.matpower_data_dir, dapi)
    case118, source118 = run_network_case("case118", 40.0, 0.004, 0.002, 11801, args.matpower_data_dir, dapi)
    averaged = averaged_validation(args.matpower_data_dir)
    decay_rate = decay_rate_validation(args.matpower_data_dir)
    switching_emt = switching_emt_validation()
    write_csv(ROOT / "data/raw/source_manifest.csv", [source39, source118])
    write_data_dictionary()
    summary = json_safe({
        "modal": modal_summary,
        "case39": case39,
        "case118": case118,
        "averaged_converter": averaged,
        "certified_decay_rate": decay_rate,
        "dapi_calibration": dapi,
        "switching_emt": switching_emt,
    })
    (ROOT / "data/processed/validation_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
