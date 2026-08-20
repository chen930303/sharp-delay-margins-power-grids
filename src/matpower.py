"""Minimal, auditable reader for the MATPOWER cases used in the study.

Only the bus and branch matrices are required.  The case files are fetched
from an immutable MATPOWER commit; they are not redistributed in this
repository.  A local MATPOWER data directory can be supplied for offline use.
"""

from __future__ import annotations

import hashlib
import re
import urllib.request
from pathlib import Path

import numpy as np


MATPOWER_COMMIT = "2e0ef79a6c4526858ee923491d92781ad4507fb7"
RAW_BASE = (
    "https://raw.githubusercontent.com/MATPOWER/matpower/"
    f"{MATPOWER_COMMIT}/data"
)


def _matrix(text: str, name: str) -> np.ndarray:
    pattern = rf"mpc\.{re.escape(name)}\s*=\s*\[(.*?)\];"
    match = re.search(pattern, text, flags=re.DOTALL)
    if match is None:
        raise ValueError(f"Matrix mpc.{name} was not found")
    rows: list[list[float]] = []
    for raw_line in match.group(1).splitlines():
        line = raw_line.split("%", 1)[0].strip().rstrip(";")
        if line:
            rows.append([float(value) for value in line.split()])
    if not rows:
        raise ValueError(f"Matrix mpc.{name} is empty")
    return np.asarray(rows, dtype=float)


def load_case(
    case_name: str,
    cache_dir: Path,
    matpower_data_dir: Path | None = None,
) -> dict[str, np.ndarray | str]:
    """Load a pinned official MATPOWER case and return bus/branch matrices."""
    if case_name not in {"case39", "case118"}:
        raise ValueError("Only case39 and case118 are used in this repository")
    cache_dir.mkdir(parents=True, exist_ok=True)
    if matpower_data_dir is None:
        path = cache_dir / f"{case_name}-{MATPOWER_COMMIT[:12]}.m"
        if not path.exists():
            url = f"{RAW_BASE}/{case_name}.m"
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = response.read()
            path.write_bytes(payload)
        source = f"{RAW_BASE}/{case_name}.m"
    else:
        path = Path(matpower_data_dir) / f"{case_name}.m"
        source = str(path.resolve())
    payload = path.read_bytes()
    text = payload.decode("utf-8")
    return {
        "bus": _matrix(text, "bus"),
        "branch": _matrix(text, "branch"),
        "source": source,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def kron_reduced_case(case: dict[str, np.ndarray | str]) -> dict[str, np.ndarray]:
    """Form the paper's lossless, tap-free, normalized generator reduction.

    This is deliberately a phasor outer-loop benchmark rather than an AC power
    flow or EMT model.  The operating voltage angles are retained for the
    equilibrium-dependent cosine weights.
    """
    bus = np.asarray(case["bus"], dtype=float)
    branch = np.asarray(case["branch"], dtype=float)
    bus_ids = bus[:, 0].astype(int)
    index_of = {bus_id: index for index, bus_id in enumerate(bus_ids)}
    laplacian = np.zeros((bus.shape[0], bus.shape[0]), dtype=float)

    for row in branch:
        status = int(row[10])
        reactance = float(row[3])
        if status == 0 or reactance <= 0.0:
            continue
        i = index_of[int(row[0])]
        j = index_of[int(row[1])]
        weight = 1.0 / reactance
        laplacian[i, i] += weight
        laplacian[j, j] += weight
        laplacian[i, j] -= weight
        laplacian[j, i] -= weight

    generator = np.flatnonzero(np.isin(bus[:, 1].astype(int), [2, 3]))
    load = np.setdiff1d(np.arange(bus.shape[0]), generator)
    lgg = laplacian[np.ix_(generator, generator)]
    if load.size:
        lgl = laplacian[np.ix_(generator, load)]
        lll = laplacian[np.ix_(load, load)]
        reduced = lgg - lgl @ np.linalg.solve(lll, lgl.T)
    else:
        reduced = lgg
    reduced = 0.5 * (reduced + reduced.T)
    scale = float(np.max(np.diag(reduced)))
    reduced /= scale
    coupling = -reduced
    np.fill_diagonal(coupling, 0.0)
    coupling[coupling < 1.0e-12] = 0.0

    return {
        "coupling": coupling,
        "generator_bus": bus_ids[generator],
        "operating_angle_rad": np.deg2rad(bus[generator, 8]),
        "normalization_scale": np.asarray([scale]),
    }
