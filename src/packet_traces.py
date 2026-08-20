"""Deterministic packet-level communication traces with jitter and bursts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinkEvents:
    sender: int
    receiver: int
    arrival_time: np.ndarray
    source_time: np.ndarray
    emitted_packets: int
    dropped_packets: int

    def held_source_time(self, query_time: float) -> float:
        position = int(np.searchsorted(self.arrival_time, query_time, side="right")) - 1
        return 0.0 if position < 0 else float(self.source_time[position])


def build_ring_events(
    node_count: int,
    horizon: float,
    seed: int,
    sample_period: float = 0.020,
) -> list[LinkEvents]:
    """Create one predecessor-to-receiver packet stream per node.

    Latency contains a smooth deterministic component, bounded random jitter,
    two congestion windows, and deterministic packet drops.  The receiver
    rejects out-of-order older time stamps by taking a cumulative maximum.
    """
    rng = np.random.default_rng(seed)
    emission = np.arange(sample_period, horizon + sample_period / 2, sample_period)
    links: list[LinkEvents] = []
    for receiver in range(node_count):
        sender = (receiver - 1) % node_count
        phase = 2.0 * np.pi * receiver / max(node_count, 1)
        smooth = 0.10 + 0.34 * (0.5 + 0.5 * np.sin(0.43 * emission + phase) ** 2)
        jitter = rng.uniform(0.0, 0.08, size=emission.size)
        burst_one = (emission >= 5.0 + 0.12 * (receiver % 4)) & (
            emission <= 5.55 + 0.12 * (receiver % 4)
        )
        burst_two = (emission >= 12.0 + 0.08 * (receiver % 5)) & (
            emission <= 12.85 + 0.08 * (receiver % 5)
        )
        congested = burst_one | burst_two
        extra = np.where(congested, 0.30 + 0.12 * rng.random(emission.size), 0.0)
        drop = congested & (((np.arange(emission.size) + 3 * receiver) % 4) == 0)
        kept_source = emission[~drop]
        kept_arrival = kept_source + smooth[~drop] + jitter[~drop] + extra[~drop]
        order = np.argsort(kept_arrival, kind="stable")
        kept_arrival = kept_arrival[order]
        kept_source = np.maximum.accumulate(kept_source[order])
        useful = np.r_[True, np.diff(kept_source) > 0.0]
        links.append(
            LinkEvents(
                sender=sender,
                receiver=receiver,
                arrival_time=kept_arrival[useful],
                source_time=kept_source[useful],
                emitted_packets=int(emission.size),
                dropped_packets=int(np.count_nonzero(drop)),
            )
        )
    return links


def sample_effective_age(
    links: list[LinkEvents], horizon: float, sample_period: float = 0.020
) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    for time in np.arange(0.0, horizon + sample_period / 2, sample_period):
        for link in links:
            source = link.held_source_time(float(time))
            rows.append(
                {
                    "time_s": float(time),
                    "sender_index": link.sender + 1,
                    "receiver_index": link.receiver + 1,
                    "source_timestamp_s": source,
                    "effective_delay_s": float(time - source),
                    "held_packet": int(source < time - 1.5 * sample_period),
                }
            )
    return rows


def maximum_effective_age(links: list[LinkEvents], horizon: float) -> float:
    """Return the continuous-time supremum of held-packet information age."""
    maximum = 0.0
    for link in links:
        previous_source = 0.0
        for arrival, source in zip(link.arrival_time, link.source_time):
            maximum = max(maximum, float(arrival - previous_source))
            previous_source = float(source)
        maximum = max(maximum, float(horizon - previous_source))
    return maximum
