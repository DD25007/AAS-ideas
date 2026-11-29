# al_hook/ — the AL hook (Phase UB)

Thin wrappers that call our repository's existing AAS / NP3 / Q30 / full-supervision code (`sampling/consistency.py`, `spcl/utils/constrained_clustering.py`, `infra/merge_oracle.py`, `infra/merge_fuse.py`); no copies. One call per epoch, at the point where a base turns clustering output into pseudo-labels.
Modes: `off` (labels unchanged), `aas`, `q30`, `gt`. Status: not yet written (see `reports/phaseUB.md`).
