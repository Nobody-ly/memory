#!/usr/bin/env bash
# End-to-end execution script for Reviewer 3 W1 REALTALK 5-baseline comparison
# Run on 211.136.224.67 AFTER restoring personaemp-exp2 and rebuilding venvs
# (see RESTORE_AND_INVENTORY.md).

set -euo pipefail

R=/amax/xidian_ty/Ly/personaemp-exp2
W=$R/reviewer3-baselines-work
JW=$R/v9-judge-align-work
PY_API=$R/releases/exp2-realtalk-v9-code/.venv/bin/python
PY_EVAL=$JW/eval-venv/bin/python

export OMP_NUM_THREADS=8
set -a
. "$R/secrets/realtalk_ours.env"
. "$R/secrets/realtalk_judge.env"
set +a

mkdir -p "$W/profiles" "$W/out" "$W/smoke" "$W/logs"

echo "=== [1/5] Ca-only profiles (stage1, resumable) ==="
"$PY_API" "$W/tools/build_profiles.py" \
  --out-dir "$W/profiles" --model deepseek-v4-flash-0731 --phase stage1 --workers 6

echo "=== [2/5] Dense retrieval indices (RAG, PHF neighbors, AUM budget=8) ==="
"$PY_EVAL" "$W/tools/build_retrieval.py" --profiles-dir "$W/profiles"

echo "=== [3/5] PHF Collaborative Field (Ca-only peers) ==="
"$PY_API" "$W/tools/build_profiles.py" \
  --out-dir "$W/profiles" --model deepseek-v4-flash-0731 --phase phf_field --workers 6

echo "=== [4/5] Full 519-message generation for all 5 baselines ==="
for m in memory rag phf aum humanlm; do
  "$PY_API" "$W/tools/run_baselines.py" \
    --profiles-dir "$W/profiles" \
    --output-dir "$W/out/$m" \
    --method "$m" \
    --model deepseek-v4-flash-0731 \
    --workers 12 > "$W/logs/gen-$m.log" 2>&1 &
done
wait

echo "=== [5a/5] Local 5 metrics (ROUGE-L, BERTScore L17, CardiffNLP Sentiment/Emotion/Intimacy) ==="
"$PY_EVAL" "$W/tools/eval_all8.py" \
  --mode local5 --work-dir "$W" --methods memory,rag,phf,aum,humanlm \
  > "$W/logs/local5.log" 2>&1

echo "=== [5b/5] GPT Judge 3 metrics (paper-align + gpt-4o-mini-2024-07-18, frozen ref reuse) ==="
for m in memory rag phf aum humanlm; do
  "$PY_API" "$JW/tools/judge_arm.py" \
    --gen "$W/out/$m/generated.jsonl" \
    --out "$W/out/judge-$m" \
    --label "$m" \
    --workers 16 \
    --model gpt-4o-mini-2024-07-18 > "$W/logs/judge-$m.log" 2>&1 &
done
wait

echo "=== [6/5] Compile updated Table 2 + speaker-paired statistical tests ==="
"$PY_EVAL" "$W/tools/eval_all8.py" --mode summarize --work-dir "$W"
echo "ALL_REVIEWER3_BASELINES_DONE"
