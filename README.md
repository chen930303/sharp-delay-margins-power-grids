# Delay--inertia co-design of inverter-dominated smart grids

This repository is the reproducibility package for the manuscript
**“Delay--inertia co-design of inverter-dominated smart grids: exact margins
and asynchronous distributed stabilisation.”** It regenerates the reported
modal root continuation, scalar DDE trajectories, packet-level asynchronous
delay traces, nonlinear Kron-reduced MATPOWER case39/case118 simulations, a
locked DAPI benchmark, and averaged plus explicit-switching converter tests.

## What is—and is not—validated

The executable evidence has five levels:

1. **Exact modal boundary:** independent quasipolynomial root continuation and
   direct DDE simulations at `0.95`, `1.00`, and `1.05` times the analytical
   critical delay.
2. **Network scale and asynchronous packets:** nonlinear outer-loop phasor
   simulations on Kron-reduced case39 and case118 topologies with replayable
   sampling, jitter, burst congestion, packet drops, zero-order holding, and
   out-of-order packet rejection.
3. **Information-matched established baseline:** a matched-damping distributed-averaging PI
   controller is selected from a fixed 25-pair gain grid using only synchronous,
   zero-delay case39, then frozen for both asynchronous test cases.
4. **Certified recovery rate:** a one-dimensional weighted-gain search maps
   the admissible information-age bound to a guaranteed exponential rate.
5. **Converter dynamics:** a switching-averaged surrogate is followed by an
   explicit 10-kHz, two-level PWM bridge with an LCL filter, DC link,
   modulation ceiling, current-limiter activation, and a balanced voltage sag.

The averaged model remains a software stress test. The explicit bridge is a
component-level EMT simulation; it is **not** a calibrated full-network EMT,
hardware-in-the-loop, or controller-in-the-loop experiment. No laboratory or
field data are claimed.

## Reproduce everything

Python 3.12 was used. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python scripts/run_all.py
```

The runner downloads `case39.m` and `case118.m` from the immutable MATPOWER
commit recorded in `src/matpower.py`, verifies their SHA-256 values in the
generated source manifest, and does not redistribute the original case files.
For offline execution with an existing MATPOWER checkout:

```bash
python scripts/run_all.py --matpower-data-dir /path/to/matpower/data
```

Expected runtime is roughly 5–10 minutes on a modern laptop. The case118
simulation and the 2-us switching EMT experiment are intentionally repeated at
half their integration steps.

## Output map

- `data/processed/modal_root_continuation.csv`: continued roots and residuals.
- `data/processed/modal_trajectories.csv`: scalar DDE state trajectories.
- `data/processed/modal_delay_trajectories.csv`: the exact constant-delay inputs.
- `data/processed/case39_packet_delay_trace.csv` and
  `case118_packet_delay_trace.csv`: every replayed link age and held timestamp.
- `data/processed/case39_trajectories.csv` and
  `case118_trajectories.csv`: tidy node-level states and control power.
- `data/processed/case*_metrics.csv`: controller comparisons.
- `data/processed/case*_parameters.csv`: local design quantities and gains.
- `data/processed/certified_decay_rate.csv`: communication-age--recovery-rate
  certificate for case39 and case118.
- `data/processed/dapi_calibration.csv`: all 25 baseline candidates and the
  locked selection.
- `data/processed/averaged_converter_*.csv`: converter-surrogate trajectories
  and metrics.
- `data/processed/switching_emt_trajectories.csv`: resolved bridge voltage,
  current, switch state, DC-link and outer-loop trajectories at 10-us export.
- `data/processed/switching_emt_delay_trace.csv`: the EMT packet-age replay.
- `data/processed/switching_emt_metrics.csv`: EMT and 1-us step-halving checks.
- `data/processed/validation_summary.json`: machine-readable headline results.
- `data/data_dictionary.csv`: dataset-level data dictionary.
- `figures/`: publication-ready PDF and 300 dpi PNG figures.

`validation_summary.xlsx`, supplied with the release, provides a reader-friendly
summary; the CSV files remain the authoritative machine-readable data.

## Determinism and numerical checks

All pseudo-random packet jitter uses fixed seeds. No Monte Carlo claim is made.
The case39 nominal step is 2 ms and the case118 nominal step is 4 ms; each
proposed robust result is recomputed at half that step, with the final-state
difference saved in `validation_summary.json`. CSV numbers are written at
Python's round-trip precision.

## Data provenance

The source topologies are obtained from the official
[MATPOWER repository](https://github.com/MATPOWER/matpower) at a pinned commit.
The case files themselves are not covered by MATPOWER's code license; see the
notices in the upstream files. This repository stores only the source URL,
commit, checksum, reduced parameters, and generated results.

## Citation

Please cite the associated article and this software release. GitHub reads
`CITATION.cff`; after Zenodo mints a DOI, add it to that file and to the paper's
data-availability statement.

Repository: https://github.com/chen930303/sharp-delay-margins-power-grids

## License

Original code in this repository is released under the BSD 3-Clause License.
Upstream MATPOWER case data retain their own provenance and terms.
