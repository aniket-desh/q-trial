#!/usr/bin/env bash
# Train the whole zoo, one model per GPU at a time.
#
#   ./sweep.sh                        # all configs across every visible GPU
#   NGPU=4 ./sweep.sh                 # limit to 4 GPUs
#   ./sweep.sh --epochs 0.05          # smoke test: extra args pass through to train.py
#
# Configs already holding a result.json are skipped, so re-running resumes.

OUT=${OUT:-runs}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}

mkdir -p "$OUT"
python zoo.py > "$OUT/zoo.tsv"
echo "$(wc -l < "$OUT/zoo.tsv") configs on $NGPU GPUs -> $OUT/"

for gpu in $(seq 0 $((NGPU - 1))); do
  (
    awk -v g="$gpu" -v n="$NGPU" 'NR % n == g' "$OUT/zoo.tsv" |
    while IFS=$'\t' read -r id cfg; do
      if [ -f "$OUT/$id/result.json" ]; then
        echo "skip $id (already done)"
        continue
      fi
      echo "gpu$gpu -> $id"
      CUDA_VISIBLE_DEVICES=$gpu python -u train.py $cfg --out-dir "$OUT/$id" "$@" \
        > "$OUT/$id.log" 2>&1 || echo "FAILED $id -- see $OUT/$id.log"
    done
  ) &
done
wait

echo
echo "done -- now run: python score.py"
