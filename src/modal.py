"""Exact modal delay boundary, root continuation, and scalar DDE traces."""

from __future__ import annotations

import numpy as np
from scipy.optimize import root


MASS = 2.0
DAMPING = 1.0
LAPLACIAN_EIGENVALUE = 1.0
DELAYED_GAIN_RATIO = 0.8
CROSSING_FREQUENCY = np.sqrt(0.60)
CRITICAL_DELAY = float(
    np.arctan2(
        DAMPING * CROSSING_FREQUENCY,
        MASS * CROSSING_FREQUENCY**2 - LAPLACIAN_EIGENVALUE,
    )
    / CROSSING_FREQUENCY
)


def characteristic(value: complex, delay: float) -> complex:
    return (
        MASS * value**2
        + DAMPING * value
        + LAPLACIAN_EIGENVALUE
        + DELAYED_GAIN_RATIO
        * LAPLACIAN_EIGENVALUE
        * np.exp(-value * delay)
    )


def continue_root(delay: float) -> complex:
    def residual(parts: np.ndarray) -> np.ndarray:
        value = characteristic(parts[0] + 1j * parts[1], delay)
        return np.asarray([value.real, value.imag])

    solution = root(
        residual,
        np.asarray([0.0, CROSSING_FREQUENCY]),
        method="hybr",
        tol=1.0e-13,
    )
    if not solution.success and np.linalg.norm(solution.fun) > 1.0e-11:
        raise RuntimeError(solution.message)
    return complex(solution.x[0], solution.x[1])


def simulate_scalar_dde(
    delay: float,
    horizon: float = 250.0,
    step: float = 0.005,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    time = np.arange(0.0, horizon + step / 2, step)
    position = np.empty(time.size)
    velocity = np.empty(time.size)
    position[0] = 0.02
    velocity[0] = 0.0

    def history(query: float, available_index: int) -> float:
        if query <= 0.0:
            return 0.02
        return float(np.interp(query, time[: available_index + 1], position[: available_index + 1]))

    def derivative(
        stage_time: float,
        stage_position: float,
        stage_velocity: float,
        available_index: int,
    ) -> tuple[float, float]:
        delayed = history(stage_time - delay, available_index)
        acceleration = -(
            DAMPING * stage_velocity
            + LAPLACIAN_EIGENVALUE * stage_position
            + DELAYED_GAIN_RATIO * LAPLACIAN_EIGENVALUE * delayed
        ) / MASS
        return stage_velocity, acceleration

    for index in range(time.size - 1):
        t = time[index]
        z = position[index]
        v = velocity[index]
        k1z, k1v = derivative(t, z, v, index)
        k2z, k2v = derivative(t + step / 2, z + step * k1z / 2, v + step * k1v / 2, index)
        k3z, k3v = derivative(t + step / 2, z + step * k2z / 2, v + step * k2v / 2, index)
        k4z, k4v = derivative(t + step, z + step * k3z, v + step * k3v, index)
        position[index + 1] = z + step * (k1z + 2*k2z + 2*k3z + k4z) / 6
        velocity[index + 1] = v + step * (k1v + 2*k2v + 2*k3v + k4v) / 6
    return time, position, velocity


def exact_margin(normalized_inertia: float, kappa: float = 0.8) -> float:
    roots = np.roots(
        [normalized_inertia**2, 1.0 - 2.0 * normalized_inertia, 1.0 - kappa**2]
    )
    delays = []
    for value in roots:
        if abs(value.imag) < 1.0e-10 and value.real > 0.0:
            omega = np.sqrt(value.real)
            theta = np.mod(
                np.arctan2(omega, normalized_inertia * omega**2 - 1.0),
                2.0 * np.pi,
            )
            delays.append(theta / omega)
    return float(min(delays)) if delays else float("nan")
