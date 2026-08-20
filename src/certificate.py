"""Computable exponential-rate certificate for the asynchronous design."""

from __future__ import annotations

import numpy as np


def small_gain_weight(q: np.ndarray, coupling: np.ndarray, communication: np.ndarray) -> np.ndarray:
    """Return a positive weight satisfying (C + A)v < Qv.

    The construction solves (Q - C - A)v = 1.  It is valid when the
    anchored interconnection is a nonsingular M-matrix, as assumed in the
    paper.  Explicit residual and positivity checks keep the numerical
    certificate auditable.
    """
    matrix = np.diag(q) - coupling - communication
    weight = np.linalg.solve(matrix, np.ones(q.size))
    residual = q * weight - (coupling + communication) @ weight
    if np.min(weight) <= 0.0 or np.min(residual) <= 0.0:
        raise ValueError("The supplied interconnection does not admit the required positive weight")
    return weight


def local_slow_poles(
    inertia: np.ndarray, total_damping: np.ndarray, q: np.ndarray
) -> np.ndarray:
    """Return the positive magnitudes of the slow overdamped local poles."""
    discriminant = total_damping**2 - 4.0 * inertia * q
    if np.min(discriminant) < -1.0e-10:
        raise ValueError("The node-wise overdamping condition is violated")
    discriminant = np.maximum(discriminant, 0.0)
    return (total_damping - np.sqrt(discriminant)) / (2.0 * inertia)


def weighted_gain_ratio(
    eta: float,
    delay_bound: float,
    inertia: np.ndarray,
    total_damping: np.ndarray,
    q: np.ndarray,
    coupling: np.ndarray,
    communication: np.ndarray,
    weight: np.ndarray,
) -> float:
    """Evaluate max_i [K_eta(H)v]_i/v_i from the manuscript."""
    denominator = inertia * eta**2 - total_damping * eta + q
    if np.min(denominator) <= 0.0:
        return float("inf")
    numerator = coupling @ weight + np.exp(eta * delay_bound) * (communication @ weight)
    return float(np.max(numerator / (denominator * weight)))


def certified_decay_rate(
    delay_bound: float,
    inertia: np.ndarray,
    total_damping: np.ndarray,
    q: np.ndarray,
    coupling: np.ndarray,
    communication: np.ndarray,
    weight: np.ndarray | None = None,
    iterations: int = 80,
) -> tuple[float, np.ndarray, float]:
    """Return the fixed-weight certified decay-rate boundary.

    Every eta strictly below the returned value is a uniform exponential
    decay rate for all measurable link delays in [0, delay_bound].  The third
    return value is the zero-rate weighted gain ratio and must be below one.
    """
    if delay_bound < 0.0:
        raise ValueError("delay_bound must be nonnegative")
    if weight is None:
        weight = small_gain_weight(q, coupling, communication)
    alpha = local_slow_poles(inertia, total_damping, q)
    upper = float(np.min(alpha)) * (1.0 - 1.0e-12)
    ratio_zero = weighted_gain_ratio(
        0.0, delay_bound, inertia, total_damping, q, coupling, communication, weight
    )
    if ratio_zero >= 1.0:
        raise ValueError("The weighted static small-gain condition is not strict")

    if weighted_gain_ratio(
        upper, delay_bound, inertia, total_damping, q, coupling, communication, weight
    ) < 1.0:
        return upper, weight, ratio_zero

    lower = 0.0
    for _ in range(iterations):
        midpoint = 0.5 * (lower + upper)
        ratio = weighted_gain_ratio(
            midpoint,
            delay_bound,
            inertia,
            total_damping,
            q,
            coupling,
            communication,
            weight,
        )
        if ratio < 1.0:
            lower = midpoint
        else:
            upper = midpoint
    return lower, weight, ratio_zero


def certified_delay_bound(
    target_rate: float,
    inertia: np.ndarray,
    total_damping: np.ndarray,
    q: np.ndarray,
    coupling: np.ndarray,
    communication: np.ndarray,
    weight: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Return the information-age budget for a requested exponential rate.

    Every delay bound strictly below the returned value is certified.  An
    infinite value is returned when the fixed interconnection has no delayed
    channel carrying positive weighted gain.
    """
    if target_rate <= 0.0:
        raise ValueError("target_rate must be positive")
    if weight is None:
        weight = small_gain_weight(q, coupling, communication)
    alpha = local_slow_poles(inertia, total_damping, q)
    if target_rate >= float(np.min(alpha)):
        raise ValueError("target_rate must lie below every local slow-pole magnitude")
    denominator = inertia * target_rate**2 - total_damping * target_rate + q
    current_part = coupling @ weight
    delayed_part = communication @ weight
    residual = weight * denominator - current_part
    active = delayed_part > 1.0e-14
    if np.any(residual[~active] <= 0.0):
        raise ValueError("The target rate fails on an instantaneous-only row")
    if not np.any(active):
        return float("inf"), weight
    ratio = residual[active] / delayed_part[active]
    if np.min(ratio) <= 1.0:
        raise ValueError("The target rate is not certified even at zero delay")
    bound = float(np.min(np.log(ratio)) / target_rate)
    return bound, weight
