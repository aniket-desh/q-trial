#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
RUN="$ROOT/runs/confirm_v1"
LOG="$RUN/logs"
mkdir -p "$LOG"

stage() { echo "$(date -Is) $*"; }

wait_sessions() {
  while true; do
    local alive=0
    for session in "$@"; do
      tmux has-session -t "$session" 2>/dev/null && alive=1
    done
    [[ $alive == 0 ]] && return
    sleep 30
  done
}

wait_jobs() {
  local status=0
  for pid in "$@"; do wait "$pid" || status=1; done
  return "$status"
}

stage "waiting for excluded pilots"
wait_sessions confirm-v1-pilot-gpu0 confirm-v1-pilot-gpu1 \
  confirm-v1-pilot-gpu2 confirm-v1-pilot-gpu3
"$PY" -c 'import confirm_measures_v1 as c; c._pilot_gate(0); c._pilot_gate(1)'

stage "building frontier traces"
pids=()
for spec in 0:0:0 0:1:1 1:0:2 1:1:3; do
  IFS=: read -r d worker gpu <<< "$spec"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u confirm_measures_v1.py \
    --data-replica "$d" --build-frontier-protocol --traces-only \
    --worker "$worker" --workers 2 > "$LOG/frontier-traces-d$d-w$worker.log" 2>&1 &
  pids+=("$!")
done
wait_jobs "${pids[@]}"

stage "building frontier fragments"
pids=()
for spec in 0:0:0 0:1:1 1:0:2 1:1:3; do
  IFS=: read -r d worker gpu <<< "$spec"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u confirm_measures_v1.py \
    --data-replica "$d" --build-frontier-protocol \
    --worker "$worker" --workers 2 > "$LOG/frontier-fragments-d$d-w$worker.log" 2>&1 &
  pids+=("$!")
done
wait_jobs "${pids[@]}"

stage "finalizing own-shard protocols"
CUDA_VISIBLE_DEVICES=0 "$PY" -u confirm_measures_v1.py --data-replica 0 \
  --build-frontier-protocol --finalize > "$LOG/frontier-finalize-d0.log" 2>&1 & p0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" -u confirm_measures_v1.py --data-replica 1 \
  --build-frontier-protocol --finalize > "$LOG/frontier-finalize-d1.log" 2>&1 & p1=$!
CUDA_VISIBLE_DEVICES=2 "$PY" -u confirm_measures_v1.py --data-replica 0 \
  --build-spectral-v3-protocol > "$LOG/spectral-v3-d0.log" 2>&1 & p2=$!
CUDA_VISIBLE_DEVICES=3 "$PY" -u confirm_measures_v1.py --data-replica 1 \
  --build-spectral-v3-protocol > "$LOG/spectral-v3-d1.log" 2>&1 & p3=$!
wait_jobs "$p0" "$p1" "$p2" "$p3"

stage "building replica-common protocol"
CUDA_VISIBLE_DEVICES=0 "$PY" -u replica_common_epiplexity_v1.py \
  --build-protocol > "$LOG/replica-common-protocol.log" 2>&1
"$PY" lock_confirm_v1.py --freeze-predictor-protocols
"$PY" lock_confirm_v1.py --check-predictors

stage "launching 64-model fleet"
bash launch_confirm_v1.sh main
wait_sessions confirm-v1-main-gpu0 confirm-v1-main-gpu1 \
  confirm-v1-main-gpu2 confirm-v1-main-gpu3
"$PY" lock_confirm_v1.py > "$LOG/train-fleet-gate.log" 2>&1

stage "computing per-model measures"
pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u run_confirm_measures_v1.py \
    --worker "$gpu" --workers 4 > "$LOG/measures-gpu$gpu.log" 2>&1 &
  pids+=("$!")
done
wait_jobs "${pids[@]}"

stage "computing replica-common measures"
pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u replica_common_epiplexity_v1.py \
    --run-cells --worker "$gpu" --workers 4 > "$LOG/replica-common-gpu$gpu.log" 2>&1 &
  pids+=("$!")
done
wait_jobs "${pids[@]}"

stage "running sealed preflight"
"$PY" confirm_score_v1.py --check-ready

stage "running one-shot sealed evaluation"
CUDA_VISIBLE_DEVICES=0 "$PY" -u confirm_score_v1.py \
  --open-sealed-once > "$LOG/sealed-score.log" 2>&1
touch "$RUN/pipeline_complete"
stage "confirm-v1 complete"
