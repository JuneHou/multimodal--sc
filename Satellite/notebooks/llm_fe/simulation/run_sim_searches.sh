#!/usr/bin/env bash
# The eight LLM-FE searches of the feature arm in front of Yujuan's SCM on her simulated data (plan
# ~/.claude/plans/llmfe-simulation-donor-choice.md), one after another. Jun runs it inside tmux with ARC_LLM_API_KEY
# exported:
#     cd /data/wang/junh/githubs/latent-synthetic-control/Satellite/notebooks/llm_fe/LLMFE
#     bash ../simulation/run_sim_searches.sh 2>&1 | tee -a ../run_sim.log
# bash ../simulation/run_sim_searches.sh --list   prints what would run, with no model call.
# bash ../simulation/run_sim_searches.sh gpt-oss-120b   runs only that model's four searches (also with --list); the
#     other model's searches can run at the same time in a second window, since the two never share a folder.
# A search whose folder already holds 21 calls is skipped; a folder with fewer is left untouched and named at the end.
set -u
list=0; only=""
for arg in "$@"; do
  case "$arg" in
    --list) list=1 ;;
    gpt-oss-120b|DeepSeek-V4.1-Flash-thinking-low) only="$arg" ;;
    *) echo "unknown argument $arg (use --list, gpt-oss-120b or DeepSeek-V4.1-Flash-thinking-low)"; exit 1 ;;
  esac
done
# Without ARC_LLM_API_KEY no search starts and nothing is written (only whether it is set is checked)
if [ "$list" = 0 ] && [ -z "${ARC_LLM_API_KEY:-}" ]; then
  echo "no ARC key: export ARC_LLM_API_KEY in your shell, then rerun (no search started, nothing written)"; exit 1
fi
cd "$(dirname "$0")/../LLMFE" || exit 1
PY=/data/wang/junh/envs/llmfe/bin/python
notes=()
for g in dgp1 dgp2; do
  for m in gpt-oss-120b DeepSeek-V4.1-Flash-thinking-low; do
    if [ -n "$only" ] && [ "$m" != "$only" ]; then continue; fi
    for k in a b; do
      d="logs/sim_${g}_${k}_${m}"
      if [ -d "$d" ]; then
        n=$(grep '"finish_reason": "stop"' "$d/calls.jsonl" 2>/dev/null | grep -vc '"error": '); n=${n:-0}
        if [ "$n" -ge 21 ]; then echo "skip $d, finished with $n calls"; continue; fi
        echo "skip $d, it holds only $n finished calls"; notes+=("$d holds $n finished calls, not run again"); continue
      fi
      if [ "$list" = 1 ]; then echo "would run $d"; continue; fi
      echo "start $d $(date -Is)"
      if PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 "$PY" ../simulation/sim_main.py --dgp "$g" --score "$k" --model "$m"; then
        echo "end $d $(date -Is)"
      else
        echo "failed $d $(date -Is)"; notes+=("$d failed")
      fi
    done
  done
done
for n in "${notes[@]+"${notes[@]}"}"; do echo "note: $n"; done
echo "all searches done"
