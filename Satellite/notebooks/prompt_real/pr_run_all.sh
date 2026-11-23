#!/usr/bin/env bash
# Step 2: every run of the plan, in order. Jun runs it inside tmux, so closing the session does not stop it (Jun "i will
# run in tmux. we don't need nohup", 2026-11-09). From Satellite/ with ARC_LLM_API_KEY exported, inside tmux:
#
#   bash notebooks/prompt_real/pr_run_all.sh [--limit N] 2>&1 | tee -a notebooks/prompt_real/run.log
#
# Order: the four default runs (disaster and held-out, each without and with donors), then the same four at low effort,
# which run only the cases whose default reply has no valid answer line. Every case is resumable: launching again skips
# a case with a reply and runs a call error again. PYTHON overrides the interpreter (default: python).
set -u
cd "$(dirname "$0")/../.." || exit 1
PY="${PYTHON:-python}"
LIMIT=()
if [ "${1:-}" = "--limit" ]; then LIMIT=(--limit "$2"); fi
for effort in default low; do
  for run in disaster held_out; do
    for method in without_donors with_donors; do
      echo "=== $(date -Is) run=$run method=$method effort=$effort ${LIMIT[*]+${LIMIT[*]}}"
      "$PY" notebooks/prompt_real/pr_run.py --run "$run" --method "$method" --effort "$effort" ${LIMIT[@]+"${LIMIT[@]}"}
      echo "--- exit $? run=$run method=$method effort=$effort"
    done
  done
done
echo "all runs finished $(date -Is)"
