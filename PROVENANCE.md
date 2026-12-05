# Provenance

- `src/atrace/` was forked on 2026-11-22 from CP-5 (`/workspace/astra_harness_v5_cp5/src/cp5`), build `13686994640183a4`
  (hash rule of CP-5's run_episode.py: sha256 of src/cp5/*.py sorted + scripts/run_episode.py, first 16 hex).
- `scripts/run_episode.py`, `scripts/dev_episode.py`, `scripts/s1_stub.py` were forked from the same build.
- The Python 3.10 environment for these runs is a private copy at `.venv/` (torch 2.10+cu128, MuJoCo 3.2.6).
  On this instance a fresh checkout can reproduce it with `cp -a --reflink=auto /workspace/astra_harness_v5_cp5/.venv/. .venv/`.
  Invoke `.venv/bin/python -m` for package commands. The `third_party` and `artifacts` links provide read-only LIBERO assets and SAM 3.1 weights.
- `src/traceplan/` is new: TRACE (TRACE_method.md v0.1) as changed by TRACE integration.md.
