#!/usr/bin/env bash
# The four LLM-FE donor-selection searches in front of Yujuan's HLS SCM (plan of 2026-11-20), one after another. Jun runs it inside tmux
# with ARC_LLM_API_KEY exported:
#     cd /data/wang/junh/githubs/latent-synthetic-control/Satellite/notebooks/llm_fe/LLMFE
#     bash ../hls/run_hls_pool_searches.sh 2>&1 | tee -a ../run_hls_pool.log
# bash ../hls/run_hls_pool_searches.sh --list   prints what would run, with no model call.
# A search whose folder already holds 21 calls is skipped; a folder with fewer is left untouched and named at the end.
set -u
cd "$(dirname "$0")/../LLMFE" || exit 1
PY=/data/wang/junh/envs/llmfe/bin/python
notes=()
for m in gpt-oss-120b DeepSeek-V4.1-Flash-thinking-low; do
  for k in a b; do
    d="logs/hls_pool_${k}_${m}"
    if [ -d "$d" ]; then
      n=$(grep -c '"finish_reason": "stop"' "$d/calls.jsonl" 2>/dev/null || echo 0)
      if [ "$n" -ge 21 ]; then echo "skip $d, finished with $n calls"; continue; fi
      echo "skip $d, it holds only $n finished calls"; notes+=("$d holds $n finished calls, not run again"); continue
    fi
    if [ "${1:-}" = "--list" ]; then echo "would run $d"; continue; fi
    echo "start $d $(date -Is)"
    if PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 "$PY" ../hls/hls_main.py --pool --score "$k" --model "$m"; then
      echo "end $d $(date -Is)"
    else
      echo "failed $d $(date -Is)"; notes+=("$d failed")
    fi
  done
done
for n in "${notes[@]+"${notes[@]}"}"; do echo "note: $n"; done
echo "all searches done"
