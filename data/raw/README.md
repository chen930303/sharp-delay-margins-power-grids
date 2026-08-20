# Raw-source policy

The official MATPOWER `case39.m` and `case118.m` files are fetched at runtime
from the pinned upstream commit recorded in `src/matpower.py`, or read from a
user-supplied local MATPOWER directory. They are not redistributed here.

After a run, `source_manifest.csv` records the exact URL/local path, commit,
SHA-256 checksum, reduced generator-node count, and normalization scale.
`data/raw/cache/` is ignored by Git.
