"""Explicit-switching three-phase EMT stress test.

The model is deliberately compact and transparent: a two-level bridge with
carrier PWM feeds an LCL filter and a stiff Thevenin grid.  A virtual-inertia
outer loop receives a delayed neighbour-angle packet stream and drives the
bridge phase.  It is a component-level software EMT experiment, not a
calibrated network EMT model and not HIL/CIL evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from packet_traces import LinkEvents


@dataclass
class EMTResult:
    time: np.ndarray
    frequency_error: np.ndarray
    angle_error: np.ndarray
    active_power_pu: np.ndarray
    dc_voltage_pu: np.ndarray
    current_pu: np.ndarray
    phase_current_a: np.ndarray
    phase_voltage_v: np.ndarray
    switch_a: np.ndarray
    metrics: dict[str, float]


def _ab_to_abc(value: np.ndarray) -> np.ndarray:
    alpha, beta = value
    return np.array(
        [alpha, -0.5 * alpha + np.sqrt(3.0) * beta / 2.0,
         -0.5 * alpha - np.sqrt(3.0) * beta / 2.0]
    )


def _abc_to_ab(value: np.ndarray) -> np.ndarray:
    return np.array(
        [(2.0 * value[0] - value[1] - value[2]) / 3.0,
         (value[1] - value[2]) / np.sqrt(3.0)]
    )


def _triangle(time: float, switching_frequency: float) -> float:
    phase = (time * switching_frequency) % 1.0
    return 4.0 * abs(phase - 0.5) - 1.0


def _remote_angle(source_time: float, event_time: float) -> float:
    if source_time <= event_time:
        return 0.0
    elapsed = source_time - event_time
    return 0.018 * (1.0 - np.exp(-8.0 * elapsed)) * np.exp(-1.8 * elapsed) * np.sin(2.0 * np.pi * 1.4 * elapsed)


def simulate_switching_emt(
    link: LinkEvents,
    horizon: float = 2.00,
    step: float = 2.0e-6,
    disturbance_time: float = 0.50,
) -> EMTResult:
    # Rated quantities and switching power stage.
    frequency_hz = 50.0
    omega_base = 2.0 * np.pi * frequency_hz
    phase_voltage_peak = np.sqrt(2.0) * 400.0 / np.sqrt(3.0)
    dc_nominal = 800.0
    power_base = 100.0e3
    current_base_peak = power_base / (1.5 * phase_voltage_peak)
    switching_frequency = 10.0e3
    l1, r1 = 1.8e-3, 0.06
    capacitor, damping_resistance = 20.0e-6, 1.2
    l2, r2 = 0.9e-3, 0.04
    dc_capacitance, dc_source_resistance = 18.0e-3, 0.45
    current_limit_pu = 1.20

    # Outer-loop quantities use per-unit power and rad/s frequency error.
    inertia, physical_damping = 0.75, 0.08
    added_damping, anchor_gain, communication_gain = 1.75, 0.80, 0.75
    initial_power_pu = 0.20
    disturbance_pu = -0.055
    grid_reactance = omega_base * (l1 + l2)
    initial_angle = np.arcsin(
        initial_power_pu * power_base * grid_reactance
        / (1.5 * phase_voltage_peak**2)
    )

    # Export ten samples per 10-kHz switching period so that the archived
    # waveform and the publication figure visibly resolve PWM edges.
    sample_stride = max(1, int(round(10.0e-6 / step)))
    steps = int(round(horizon / step))
    samples = steps // sample_stride + 1
    out_time = np.empty(samples)
    out_frequency = np.empty(samples)
    out_angle = np.empty(samples)
    out_power = np.empty(samples)
    out_dc = np.empty(samples)
    out_current = np.empty(samples)
    out_ia = np.empty(samples)
    out_va = np.empty(samples)
    out_switch = np.empty(samples)

    # Balanced sinusoidal steady-state approximation for reduced start-up bias.
    theta0 = initial_angle
    grid0 = phase_voltage_peak * np.array([1.0, 0.0])
    current_d = initial_power_pu * power_base / (1.5 * phase_voltage_peak)
    current_ab = current_d * np.array([1.0, 0.0])
    jmat = np.array([[0.0, -1.0], [1.0, 0.0]])
    node_voltage = grid0 + r2 * current_ab + l2 * omega_base * (jmat @ current_ab)
    capacitor_voltage = node_voltage.copy()
    capacitor_current = capacitor * omega_base * (jmat @ capacitor_voltage)
    inverter_current = current_ab + capacitor_current
    grid_current = current_ab.copy()
    dc_voltage = dc_nominal
    angle = theta0
    frequency_error = 0.0
    measured_power = initial_power_pu
    power_filter_tau = 1.5e-3
    modulation_clips = 0
    current_limiter_samples = 0

    sample_index = 0
    for k in range(steps + 1):
        now = k * step
        grid_angle = omega_base * now
        # A 100-ms balanced 50% voltage sag is included after the power step
        # to exercise the virtual-impedance current limiter.
        sag = 0.50 if 1.05 <= now < 1.15 else 1.0
        grid_voltage = sag * phase_voltage_peak * np.array([np.cos(grid_angle), np.sin(grid_angle)])

        source_time = link.held_source_time(now)
        remote = _remote_angle(source_time, disturbance_time)
        angle_error = angle - grid_angle - initial_angle
        command = (
            -added_damping * frequency_error
            - anchor_gain * angle_error
            - communication_gain * (angle_error - remote)
        )
        power_input = initial_power_pu + (disturbance_pu if now >= disturbance_time else 0.0)

        # Grid-forming sinusoidal voltage reference with virtual-impedance
        # current limiting.  The reference is subsequently realised by the
        # explicit two-level bridge, not imposed as an averaged source.
        current_pu = np.linalg.norm(inverter_current) / current_base_peak
        overcurrent = max(0.0, current_pu - current_limit_pu)
        if overcurrent > 0.0:
            current_limiter_samples += 1
        virtual_resistance = 0.025 + 2.5 * overcurrent
        voltage_reference = (
            phase_voltage_peak * np.array([np.cos(angle), np.sin(angle)])
            - virtual_resistance * inverter_current
        )
        phase_reference = _ab_to_abc(voltage_reference)
        modulation = 2.0 * phase_reference / dc_voltage
        largest = np.max(np.abs(modulation))
        if largest > 0.96:
            modulation *= 0.96 / largest
            modulation_clips += 1
        carrier = _triangle(now, switching_frequency)
        switches = (modulation >= carrier).astype(float)
        pole_voltage = (switches - 0.5) * dc_voltage
        phase_bridge = pole_voltage - np.mean(pole_voltage)
        bridge_voltage = _abc_to_ab(phase_bridge)

        capacitor_branch_current = inverter_current - grid_current
        filter_node_voltage = capacitor_voltage + damping_resistance * capacitor_branch_current
        d_inverter_current = (
            bridge_voltage - filter_node_voltage - r1 * inverter_current
        ) / l1
        d_capacitor_voltage = capacitor_branch_current / capacitor
        d_grid_current = (
            filter_node_voltage - grid_voltage - r2 * grid_current
        ) / l2
        instantaneous_power = 1.5 * float(np.dot(grid_voltage, grid_current)) / power_base
        d_measured_power = (instantaneous_power - measured_power) / power_filter_tau
        d_frequency = (
            power_input + command - measured_power - physical_damping * frequency_error
        ) / inertia

        phase_inverter_current = _ab_to_abc(inverter_current)
        bridge_power_w = float(np.dot(phase_bridge, phase_inverter_current))
        source_current = (
            initial_power_pu * power_base / dc_nominal
            + (dc_nominal - dc_voltage) / dc_source_resistance
        )
        d_dc_voltage = (source_current - bridge_power_w / max(dc_voltage, 100.0)) / dc_capacitance

        if k % sample_stride == 0:
            out_time[sample_index] = now
            out_frequency[sample_index] = frequency_error
            out_angle[sample_index] = angle_error
            out_power[sample_index] = measured_power
            out_dc[sample_index] = dc_voltage / dc_nominal
            out_current[sample_index] = current_pu
            out_ia[sample_index] = phase_inverter_current[0]
            out_va[sample_index] = phase_bridge[0]
            out_switch[sample_index] = switches[0]
            sample_index += 1
        if k == steps:
            break

        inverter_current += step * d_inverter_current
        capacitor_voltage += step * d_capacitor_voltage
        grid_current += step * d_grid_current
        measured_power += step * d_measured_power
        frequency_error += step * d_frequency
        angle += step * (omega_base + frequency_error)
        dc_voltage += step * d_dc_voltage

    tail = out_time >= horizon - 0.20
    # FFT on an integer five-cycle window of the uniformly sampled phase current.
    fft_window = (out_time >= horizon - 0.10)
    waveform = out_ia[fft_window] - np.mean(out_ia[fft_window])
    spectrum = np.abs(np.fft.rfft(waveform)) * 2.0 / waveform.size
    frequencies = np.fft.rfftfreq(waveform.size, d=step * sample_stride)
    fundamental_index = int(np.argmin(np.abs(frequencies - frequency_hz)))
    fundamental = spectrum[fundamental_index]
    harmonics = spectrum.copy()
    harmonics[:fundamental_index] = 0.0
    harmonics[fundamental_index] = 0.0
    max_harmonic = min(harmonics.size, fundamental_index * 40 + 1)
    thd = float(np.linalg.norm(harmonics[:max_harmonic]) / fundamental)
    metrics = {
        "switching_frequency_hz": switching_frequency,
        "integration_step_s": step,
        "maximum_abs_frequency_error_rad_s": float(np.max(np.abs(out_frequency))),
        "tail_max_frequency_error_rad_s": float(np.max(np.abs(out_frequency[tail]))),
        "maximum_abs_angle_error_rad": float(np.max(np.abs(out_angle))),
        "maximum_current_pu_peak": float(np.max(out_current)),
        "minimum_dc_voltage_pu": float(np.min(out_dc)),
        "maximum_dc_voltage_pu": float(np.max(out_dc)),
        "modulation_clip_fraction": modulation_clips / (steps + 1),
        "current_limiter_fraction": current_limiter_samples / (steps + 1),
        "phase_current_thd_40th": thd,
    }
    return EMTResult(
        time=out_time, frequency_error=out_frequency, angle_error=out_angle,
        active_power_pu=out_power, dc_voltage_pu=out_dc,
        current_pu=out_current, phase_current_a=out_ia,
        phase_voltage_v=out_va, switch_a=out_switch, metrics=metrics,
    )
