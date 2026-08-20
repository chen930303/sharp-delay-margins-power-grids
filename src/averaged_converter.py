"""Switching-averaged power-actuator stress test for the reduced controller.

This model adds a frequency-measurement filter, a finite-bandwidth saturated
active-power actuator, and a DC-energy proxy.  It is intentionally labelled a
software stress test, not an EMT or controller-in-the-loop experiment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from packet_traces import LinkEvents


@dataclass
class AveragedResult:
    time: np.ndarray
    angle: np.ndarray
    frequency: np.ndarray
    command: np.ndarray
    delivered_power: np.ndarray
    dc_voltage_pu: np.ndarray
    saturation_fraction: float
    certified_damping: np.ndarray


def simulate_averaged_converter(
    coupling: np.ndarray,
    operating_angle: np.ndarray,
    events: list[LinkEvents],
    controller: str = "proposed_robust",
    horizon: float = 15.0,
    step: float = 0.001,
    load_step_time: float = 1.0,
) -> AveragedResult:
    node_count = coupling.shape[0]
    time = np.arange(0.0, horizon + step / 2, step)
    angle = np.empty((time.size, node_count))
    frequency = np.empty_like(angle)
    measured_frequency = np.empty_like(angle)
    delivered = np.empty_like(angle)
    dc_voltage = np.empty_like(angle)
    command = np.empty_like(angle)

    index = np.arange(node_count, dtype=float)
    angle[0] = 0.04 * np.sin(1.3 * index + 0.1)
    angle[0] -= np.mean(angle[0])
    frequency[0] = 0.004 * np.cos(0.9 * index + 0.2)
    frequency[0] -= np.mean(frequency[0])
    measured_frequency[0] = frequency[0]
    delivered[0] = 0.0
    dc_voltage[0] = 1.0

    inertia = np.linspace(0.75, 1.25, node_count)
    physical_damping = np.full(node_count, 0.08)
    anchor = np.zeros(node_count)
    anchor[::5] = 0.80
    communication_gain = 0.75
    robust_q = anchor + np.sum(coupling, axis=1) + communication_gain
    certified_damping = np.maximum(
        0.0, 2.0 * np.sqrt(inertia * robust_q) - physical_damping
    ) + 0.05
    if controller == "proposed_robust":
        added_damping = certified_damping
    elif controller == "conventional_async_secondary":
        added_damping = np.zeros(node_count)
    else:
        raise ValueError(controller)

    measurement_time_constant = 0.015
    actuator_time_constant = 0.025
    dc_time_constant = 0.25
    dc_power_sensitivity = 0.035
    active_power_limit = 0.05
    angle_difference = operating_angle[:, None] - operating_angle[None, :]
    base_electrical = np.sum(coupling * np.sin(angle_difference), axis=1)
    disturbance = np.zeros(node_count)
    disturbance[:2] = -0.045

    def delayed_neighbours(stage_time: float, available_index: int) -> np.ndarray:
        values = np.empty(node_count)
        available_time = time[: available_index + 1]
        for receiver, link in enumerate(events):
            source_time = link.held_source_time(stage_time)
            if source_time <= 0.0:
                values[receiver] = angle[0, link.sender]
            else:
                values[receiver] = np.interp(
                    source_time,
                    available_time,
                    angle[: available_index + 1, link.sender],
                )
        return values

    def derivative(
        stage_time: float,
        stage_angle: np.ndarray,
        stage_frequency: np.ndarray,
        stage_measured: np.ndarray,
        stage_power: np.ndarray,
        stage_dc: np.ndarray,
        available_index: int,
    ) -> tuple[np.ndarray, ...]:
        delayed = delayed_neighbours(stage_time, available_index)
        total_difference = (
            operating_angle[:, None] + stage_angle[:, None]
            - operating_angle[None, :] - stage_angle[None, :]
        )
        electrical = np.sum(coupling * np.sin(total_difference), axis=1) - base_electrical
        unsaturated = (
            -added_damping * stage_measured
            - anchor * stage_angle
            - communication_gain * (stage_angle - delayed)
        )
        saturated = np.clip(unsaturated, -active_power_limit, active_power_limit)
        applied_disturbance = disturbance if stage_time >= load_step_time else 0.0
        return (
            stage_frequency,
            (applied_disturbance - physical_damping * stage_frequency - electrical + stage_power) / inertia,
            (stage_frequency - stage_measured) / measurement_time_constant,
            (saturated - stage_power) / actuator_time_constant,
            -(stage_dc - 1.0) / dc_time_constant - dc_power_sensitivity * stage_power,
            unsaturated,
        )

    for k in range(time.size - 1):
        state = (angle[k], frequency[k], measured_frequency[k], delivered[k], dc_voltage[k])
        d1 = derivative(time[k], *state, k)
        state2 = tuple(value + step * deriv / 2 for value, deriv in zip(state, d1[:5]))
        d2 = derivative(time[k] + step / 2, *state2, k)
        state3 = tuple(value + step * deriv / 2 for value, deriv in zip(state, d2[:5]))
        d3 = derivative(time[k] + step / 2, *state3, k)
        state4 = tuple(value + step * deriv for value, deriv in zip(state, d3[:5]))
        d4 = derivative(time[k] + step, *state4, k)
        next_state = tuple(
            value + step * (a + 2*b + 2*c + d) / 6
            for value, a, b, c, d in zip(state, d1[:5], d2[:5], d3[:5], d4[:5])
        )
        angle[k + 1], frequency[k + 1], measured_frequency[k + 1], delivered[k + 1], dc_voltage[k + 1] = next_state
        command[k] = d1[5]
    command[-1] = derivative(
        time[-1], angle[-1], frequency[-1], measured_frequency[-1],
        delivered[-1], dc_voltage[-1], time.size - 1
    )[5]
    saturation_fraction = float(np.mean(np.abs(command) > active_power_limit))
    return AveragedResult(
        time=time,
        angle=angle,
        frequency=frequency,
        command=command,
        delivered_power=delivered,
        dc_voltage_pu=dc_voltage,
        saturation_fraction=saturation_fraction,
        certified_damping=certified_damping,
    )
