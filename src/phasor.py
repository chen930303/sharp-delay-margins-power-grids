"""Nonlinear Kron-reduced phasor simulation with replayable packet events."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from packet_traces import LinkEvents


@dataclass
class PhasorResult:
    time: np.ndarray
    angle: np.ndarray
    frequency: np.ndarray
    control: np.ndarray
    certified_damping: np.ndarray
    operating_damping: np.ndarray
    robust_q: np.ndarray
    operating_q: np.ndarray
    controller_state: np.ndarray | None = None


def _initial_condition(node_count: int) -> tuple[np.ndarray, np.ndarray]:
    index = np.arange(node_count, dtype=float)
    angle = np.sin(1.7 * index + 0.2) + 0.35 * np.cos(0.31 * index)
    angle -= np.mean(angle)
    angle *= 0.13 / np.max(np.abs(angle))
    frequency = np.cos(1.1 * index + 0.4) - 0.2 * np.sin(0.53 * index)
    frequency -= np.mean(frequency)
    frequency *= 0.015 / np.max(np.abs(frequency))
    return angle, frequency


def _delayed_neighbours(
    stage_time: float,
    available_index: int,
    time: np.ndarray,
    angle: np.ndarray,
    events: list[LinkEvents],
) -> np.ndarray:
    available_time = time[: available_index + 1]
    values = np.empty(len(events), dtype=float)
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


def simulate_phasor(
    coupling: np.ndarray,
    operating_angle: np.ndarray,
    events: list[LinkEvents],
    controller: str,
    horizon: float = 25.0,
    step: float = 0.002,
    load_step_time: float = 1.0,
    load_step_pu: float = 0.040,
    dapi_integral_gain: float = 0.20,
    dapi_consensus_gain: float = 0.20,
) -> PhasorResult:
    node_count = coupling.shape[0]
    time = np.arange(0.0, horizon + step / 2, step)
    angle = np.empty((time.size, node_count), dtype=float)
    frequency = np.empty_like(angle)
    control = np.empty_like(angle)
    controller_state = np.zeros_like(angle) if controller == "dapi" else None
    angle[0], frequency[0] = _initial_condition(node_count)

    inertia = np.linspace(0.75, 1.25, node_count)
    physical_damping = np.full(node_count, 0.08)
    anchor = np.zeros(node_count)
    anchor[::5] = 0.80
    communication_gain = 0.75
    angle_difference = operating_angle[:, None] - operating_angle[None, :]
    cosine_coupling = coupling * np.cos(angle_difference)
    robust_q = anchor + np.sum(coupling, axis=1) + communication_gain
    operating_q = anchor + np.sum(cosine_coupling, axis=1) + communication_gain
    certified_damping = np.maximum(
        0.0, 2.0 * np.sqrt(inertia * robust_q) - physical_damping
    ) + 0.05
    operating_damping = np.maximum(
        0.0, 2.0 * np.sqrt(inertia * operating_q) - physical_damping
    ) + 0.05

    if controller == "proposed_robust":
        added_damping = certified_damping
        active_anchor = anchor
        active_gain = communication_gain
    elif controller == "proposed_operating_point":
        added_damping = operating_damping
        active_anchor = anchor
        active_gain = communication_gain
    elif controller == "conventional_async_secondary":
        added_damping = np.zeros(node_count)
        active_anchor = anchor
        active_gain = communication_gain
    elif controller == "primary_only":
        added_damping = np.zeros(node_count)
        active_anchor = np.zeros(node_count)
        active_gain = 0.0
    elif controller == "dapi":
        # Distributed-averaging PI benchmark.  The communicated quantity is
        # the integral command state; the same packet events and ZOH policy as
        # the proposed controller are used.
        # Match the proposed robust design's local proportional damping so
        # that the comparison isolates the delayed secondary architecture,
        # rather than granting the proposed method extra local actuation.
        added_damping = certified_damping
        active_anchor = np.zeros(node_count)
        active_gain = 0.0
    else:
        raise ValueError(f"Unknown controller: {controller}")

    disturbance_pattern = np.zeros(node_count)
    affected = max(1, node_count // 10)
    disturbance_pattern[:affected] = -load_step_pu / affected
    base_electrical = np.sum(coupling * np.sin(angle_difference), axis=1)

    def derivative(
        stage_time: float,
        stage_angle: np.ndarray,
        stage_frequency: np.ndarray,
        available_index: int,
        stage_integral: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        delayed = _delayed_neighbours(
            stage_time, available_index, time, angle, events
        )
        total_difference = (
            operating_angle[:, None]
            + stage_angle[:, None]
            - operating_angle[None, :]
            - stage_angle[None, :]
        )
        electrical_increment = (
            np.sum(coupling * np.sin(total_difference), axis=1) - base_electrical
        )
        integral_derivative = None
        if controller == "dapi":
            assert stage_integral is not None and controller_state is not None
            delayed_integral = _delayed_neighbours(
                stage_time, available_index, time, controller_state, events
            )
            integral_derivative = (
                dapi_integral_gain * stage_frequency
                + dapi_consensus_gain * (delayed_integral - stage_integral)
            )
            command = -added_damping * stage_frequency - stage_integral
        else:
            command = (
                -added_damping * stage_frequency
                - active_anchor * stage_angle
                - active_gain * (stage_angle - delayed)
            )
        disturbance = disturbance_pattern if stage_time >= load_step_time else 0.0
        acceleration = (
            disturbance
            - physical_damping * stage_frequency
            - electrical_increment
            + command
        ) / inertia
        return stage_frequency, acceleration, command, integral_derivative

    for index in range(time.size - 1):
        current_time = time[index]
        current_angle = angle[index]
        current_frequency = frequency[index]
        current_integral = None if controller_state is None else controller_state[index]
        k1a, k1w, u1, k1p = derivative(
            current_time, current_angle, current_frequency, index, current_integral
        )
        stage_integral = None if current_integral is None else current_integral + step * k1p / 2
        k2a, k2w, _, k2p = derivative(
            current_time + step / 2,
            current_angle + step * k1a / 2,
            current_frequency + step * k1w / 2,
            index,
            stage_integral,
        )
        stage_integral = None if current_integral is None else current_integral + step * k2p / 2
        k3a, k3w, _, k3p = derivative(
            current_time + step / 2,
            current_angle + step * k2a / 2,
            current_frequency + step * k2w / 2,
            index,
            stage_integral,
        )
        stage_integral = None if current_integral is None else current_integral + step * k3p
        k4a, k4w, _, k4p = derivative(
            current_time + step,
            current_angle + step * k3a,
            current_frequency + step * k3w,
            index,
            stage_integral,
        )
        angle[index + 1] = current_angle + step * (
            k1a + 2.0 * k2a + 2.0 * k3a + k4a
        ) / 6.0
        frequency[index + 1] = current_frequency + step * (
            k1w + 2.0 * k2w + 2.0 * k3w + k4w
        ) / 6.0
        if controller_state is not None:
            controller_state[index + 1] = current_integral + step * (
                k1p + 2.0 * k2p + 2.0 * k3p + k4p
            ) / 6.0
        control[index] = u1
    _, _, control[-1], _ = derivative(
        time[-1], angle[-1], frequency[-1], time.size - 1,
        None if controller_state is None else controller_state[-1],
    )

    return PhasorResult(
        time=time,
        angle=angle,
        frequency=frequency,
        control=control,
        certified_damping=certified_damping,
        operating_damping=operating_damping,
        robust_q=robust_q,
        operating_q=operating_q,
        controller_state=controller_state,
    )
