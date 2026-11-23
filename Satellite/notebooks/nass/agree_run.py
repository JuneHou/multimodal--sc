"""Run the agreement reading: each model reads the weekly Virginia crop reports of one month and names the month's crop
condition. Jun runs it with ARC_LLM_API_KEY exported; the key reaches the call through lb_lib.api_key, as in step 2.

    python notebooks/nass/agree_run.py [--models ...] [--effort default|low] [--limit N]

Call settings are step 2's (notebooks/prompt_real/pr_run.py): one user message, no system message, temperature 0, seed
0, no length field (every ARC call streamed), timeout 600 seconds, HTTP 429 and 503 retried five times 60 seconds apart.
Effort default sends no reasoning_effort field. One record per call goes to agreement/<model>_<effort>.jsonl. A month is
skipped when its last record at this effort holds a reply; a record that ended in a call error is run again. With
--effort low only the months whose default record holds a reply without a valid answer run, and never a reply cut at 30
minutes. --limit N runs the first N months (May first).
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone

import agree_lib as ag

sys.path.insert(0, str(ag.SAT / "notebooks" / "llm_band_sc"))
import lb_lib as lb             # noqa: E402
import lb_skill_run             # noqa: E402

SEED, TIMEOUT = 0, 600


def run(models, effort, limit):
    prompts = ag.prompts()[:limit] if limit else ag.prompts()
    key = lb.api_key("arc")
    for model in models:
        out = ag.record_path(model, effort)
        out.parent.mkdir(parents=True, exist_ok=True)
        done = ag.pr_lib.last_records(out)
        default = ag.pr_lib.last_records(ag.record_path(model, "default"))
        call = lb_skill_run.make_call(model, SEED, key, None if effort == "default" else effort, TIMEOUT, None)
        for p in prompts:
            pid = p["prompt_id"]
            r = done.get(pid)
            if r and not r.get("error"):
                print(f"{model} {pid} {effort}: has a reply, skipped", flush=True)
                continue
            if effort == "low":
                d = default.get(pid)
                if d is None or d.get("error") or d.get("ok") or ag.pr_lib.is_cut(d):
                    why = "missing" if d is None else "cut at 30 minutes" if ag.pr_lib.is_cut(d) else "answered or call error"
                    print(f"{model} {pid} low: default record {why}, skipped", flush=True)
                    continue
            rec = {"prompt_id": pid, "month": p["month"], "weeks": p["weeks"], "model": model, "effort": effort,
                   "prompt": p["prompt"], "max_tokens": None, "seed": SEED,
                   "time": datetime.now(timezone.utc).isoformat()}
            t0 = time.time()
            try:
                content, usage = call([{"role": "user", "content": p["prompt"]}])
                ans, why = ag.parse_answer(content)
                rec.update(content=content, reasoning=usage.get("reasoning"), usage=usage, answer=ans, reason=why,
                           ok=ans is not None, error=None)
            except Exception as e:                      # a call error is recorded and run again next time
                rec.update(content=None, reasoning=None, usage=None, answer=None, reason=None, ok=False,
                           error=repr(e)[:2000])
            rec["seconds"] = round(time.time() - t0, 1)
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            u = rec["usage"] or {}
            print(f"{model} {pid} {effort}: answer={rec['answer']} finish={u.get('finish_reason')} "
                  f"streamed={u.get('streamed')} {rec['seconds']}s error={rec['error']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(ag.MODELS))
    ap.add_argument("--effort", default="default", choices=ag.EFFORTS)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    run(a.models, a.effort, a.limit)


if __name__ == "__main__":
    main()
