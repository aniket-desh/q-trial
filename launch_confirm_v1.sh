#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
RUN="$ROOT/runs/confirm_v1"
LOG="$RUN/logs"
PYTHON="$ROOT/.venv/bin/python"
[[ -x "$PYTHON" ]] || PYTHON=python3

if [[ ${1:-} == --worker ]]; then
  mode=$2
  gpu=$3
  [[ $mode == main || $mode == pilot ]] || exit 2
  [[ $gpu == 0 || $gpu == 1 || $gpu == 2 || $gpu == 3 ]] || exit 2
  grid="$RUN/grid-$mode.tsv"
  while IFS=$'\t' read -r id assigned cfg; do
    [[ $assigned == "$gpu" ]] || continue
    if [[ -f "$RUN/$id/model.pt" && -f "$RUN/$id/train_manifest.json" ]]; then
      continue
    fi
    mkdir -p "$RUN/$id"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -u "$ROOT/train_confirm_v1.py" $cfg \
      > "$LOG/$id.log" 2>&1 || echo "FAILED $id" >> "$LOG/worker-gpu$gpu.log"
  done < "$grid"
  exit
fi

mode=${1:-main}
[[ $mode == main || $mode == pilot ]] || { echo "usage: $0 [pilot|main]"; exit 2; }
mkdir -p "$LOG"
if [[ $mode == pilot ]]; then
  "$PYTHON" "$ROOT/confirm_zoo_v1.py" --pilot > "$RUN/grid-pilot.tsv"
else
  "$PYTHON" "$ROOT/confirm_zoo_v1.py" > "$RUN/grid-main.tsv"
fi
"$PYTHON" "$ROOT/lock_confirm_v1.py" --freeze
"$PYTHON" "$ROOT/lock_confirm_v1.py" --freeze-predictor-sources
if [[ $mode == main ]]; then
  "$PYTHON" "$ROOT/lock_confirm_v1.py" --freeze-predictor-protocols
fi

for active_mode in pilot main; do
  for gpu in 0 1 2 3; do
    session="confirm-v1-$active_mode-gpu$gpu"
    tmux has-session -t "$session" 2>/dev/null && { echo "$session already exists"; exit 1; }
  done
done
for gpu in 0 1 2 3; do
  session="confirm-v1-$mode-gpu$gpu"
  tmux new-session -d -s "$session" \
    "cd '$ROOT' && bash '$ROOT/launch_confirm_v1.sh' --worker '$mode' '$gpu'"
done
echo "started confirm-v1-$mode-gpu0 through confirm-v1-$mode-gpu3"
