# Santa 2026 — Tokyo running package (gcp_surge)

Snapshot of the exact code running on the Tokyo server (verified by md5 against
~/santa2026_deploy on 2026-11-29), plus the live best-score archive.

## Files
- `gcp_surge.py` — supervisor/search driver (compiles the C++ engines, downloads inputs, loops rounds R1–R5, checkpoints + auto-submits)
- `crossover.cpp`, `lns.cpp` — engines read from the script's own directory (must sit next to gcp_surge.py)
- `run_gcp.sh` — launcher (env vars: WORKERS, WORKDIR, BASELINE_LB, EXTRA_ARGS)
- `best_archive/` — `best_programs.csv` + `submission.csv` (identical files; verified exact total **126,722**, submitted to Kaggle 2026-11-29 09:02) and `progress.jsonl` (full checkpoint history: 126,976 → 126,975 → 126,722)
- `triwalk.cpp` is NOT here: at startup the supervisor downloads 12 public Kaggle datasets (PUBLIC_DATASETS list in gcp_surge.py) plus the competition puzzles.csv via the kaggle CLI, and finds triwalk.cpp inside them.

## Launch (as on Tokyo)
```
# kaggle CLI must be on PATH (Tokyo uses a venv: PATH=$HOME/squares_tokyo/.venv/bin:$PATH)
WORKERS=1 bash run_gcp.sh
# equivalent direct form:
python3 gcp_surge.py --workdir ~/santa2026_run --workers 1 --baseline-lb 127155 --submit-min-gain 5 --submit-interval-min 30
```
Requires: python3, g++, unzip, kaggle CLI credentials (~/.kaggle/kaggle.json or access_token).

## Seeding from the archive
Before first launch, copy `best_archive/best_programs.csv` and `best_archive/submission.csv`
into the target workdir. On startup the supervisor merges them into its best pool
(it also merges every program CSV found in the downloaded datasets).

## Parallel copy (e.g. ModelScope) — what to change
- Seeds: in `gcp_surge.py` the per-worker seed is
  `seed = 20261128 + cycle*10000000 + r_idx*100000 + idx*137` (worker function, ~line 530).
  Change the base constant `20261128` to a different value so the parallel run explores different seeds.
- No auto-submit: add `--no-auto-submit` (via EXTRA_ARGS="--no-auto-submit" for run_gcp.sh,
  or directly on the python command). Checkpoints still write submission.csv/best_programs.csv locally.
- Workers: `--workers N` (or WORKERS=N for run_gcp.sh). Tokyo currently runs 1.
