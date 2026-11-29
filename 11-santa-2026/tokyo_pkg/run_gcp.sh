#!/usr/bin/env bash
set -euo pipefail

DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="${WORKDIR:-$HOME/santa2026_run}"
WORKERS="${WORKERS:-2}"
BASELINE_LB="${BASELINE_LB:-127155}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

for cmd in python3 g++ unzip kaggle; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "[ERROR] Missing required command: $cmd"
    exit 1
  fi
done

if [ ! -f "$HOME/.kaggle/kaggle.json" ] && [ ! -f "$HOME/.kaggle/access_token" ]; then
  echo "[ERROR] Missing $HOME/.kaggle/kaggle.json"
  exit 1
fi

mkdir -p "$WORKDIR"
PID_FILE="$WORKDIR/surge.pid"

if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "[INFO] Already running with PID $(cat "$PID_FILE")"
  exit 0
fi

echo "[START] Launching Santa 2026 GCP Surge (workers=$WORKERS, baseline=$BASELINE_LB, workdir=$WORKDIR)"
nohup python3 "$DEPLOY_DIR/gcp_surge.py" \
  --workdir "$WORKDIR" \
  --workers "$WORKERS" \
  --baseline-lb "$BASELINE_LB" \
  --submit-min-gain 5 \
  --submit-interval-min 30 \
  $EXTRA_ARGS \
  >> "$WORKDIR/surge.log" 2>&1 &

echo $! > "$PID_FILE"
echo "[OK] PID=$(cat "$PID_FILE") | Log: tail -f $WORKDIR/surge.log"