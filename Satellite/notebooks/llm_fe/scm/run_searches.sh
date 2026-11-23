#!/usr/bin/env bash
# The eight LLM-FE searches in front of her SCM (plan of 2026-11-18), one after another. Jun runs it inside tmux with
# ARC_LLM_API_KEY exported:
#     cd /data/wang/junh/githubs/latent-synthetic-control/Satellite/notebooks/llm_fe/LLMFE
#     bash ../scm/run_searches.sh 2>&1 | tee -a ../run_scm.log
# bash ../scm/run_searches.sh --list   prints what would run, with no model call.
# A search whose folder already holds 21 calls is skipped. A folder with fewer calls is left untouched and named at the
# end, so a half-finished run never mixes with a new one. A search that fails is named at the end and the rest go on.
set -u
cd "$(dirname "$0")/../LLMFE" || exit 1
PY=/data/wang/junh/envs/llmfe/bin/python
notes=()
for m in gpt-oss-120b DeepSeek-V4.1-Flash-thinking-low; do
  for s in sentinel2 sentinel1; do
    for k in p09 p06p09; do
      d="logs/scm_${s}_${k}_${m}"
      if [ -d "$d" ]; then
        n=$(wc -l < "$d/calls.jsonl" 2>/dev/null || echo 0)
        if [ "$n" -ge 21 ]; then echo "skip $d, finished with $n calls"; continue; fi
        echo "skip $d, it holds only $n calls"; notes+=("$d holds $n calls, not run again"); continue
      fi
      if [ "${1:-}" = "--list" ]; then echo "would run $d"; continue; fi
      echo "start $d $(date -Is)"
      if PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 "$PY" ../scm/scm_main.py --sensor "$s" --score "$k" --model "$m"; then
        echo "end $d $(date -Is)"
      else
        echo "failed $d $(date -Is)"; notes+=("$d failed")
      fi
    done
  done
done
for n in "${notes[@]+"${notes[@]}"}"; do echo "note: $n"; done
echo "all searches done"
