"""Run one step 2 run and method for the named models and effort. Jun runs it with ARC_LLM_API_KEY exported; nothing
here reads a key file. Normally launched through pr_run_all.sh.

    python notebooks/prompt_real/pr_run.py --run disaster|held_out --method without_donors|with_donors
                                           [--models ...] [--effort default|low] [--limit N]

Call settings are step 1's (prompt_only/pc_run.py): one user message, no system message, temperature 0, seed 0, no length
field (every ARC call streamed), timeout 600 seconds, HTTP 429 and 503 retried five times 60 seconds apart. Effort default
sends no reasoning_effort field. One record per call goes to <run>/<method>/<model>_<effort>.jsonl. A case is skipped
when its last record at this effort holds a reply; a record that ended in a call error is run again. With --effort low
only the cases whose default record holds a reply without a valid answer line run.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone

import pr_lib as pr

sys.path.insert(0, str(pr.HERE.parent / "llm_band_sc"))
import lb_lib as lb             # noqa: E402
import lb_skill_run             # noqa: E402

SEED, TIMEOUT = 0, 600


def run(run_name, method, models, effort, limit):
    prompts = [json.loads(l) for l in pr.PROMPTS.read_text().splitlines()]
    prompts = [p for p in prompts if p["run"] == run_name and p["method"] == method]
    if limit:
        prompts = prompts[:limit]
    key = lb.api_key("arc")
    for model in models:
        out = pr.record_path(run_name, method, model, effort)
        out.parent.mkdir(parents=True, exist_ok=True)
        done = pr.last_records(out)
        default = pr.last_records(pr.record_path(run_name, method, model, "default"))
        call = lb_skill_run.make_call(model, SEED, key, None if effort == "default" else effort, TIMEOUT, None)
        for p in prompts:
            pid = p["prompt_id"]
            r = done.get(pid)
            if r and not r.get("error"):
                print(f"{model} {pid} {effort}: has a reply, skipped", flush=True)
                continue
            if effort == "low":
                d = default.get(pid)
                if d is None or d.get("error") or d.get("ok") or pr.is_cut(d):
                    why = "missing" if d is None else "cut at 30 minutes" if pr.is_cut(d) else "answered or call error"
                    print(f"{model} {pid} low: default record {why}, skipped", flush=True)
                    continue
            rec = {"prompt_id": pid, "run": run_name, "method": method, "site": p["site"], "donors": p["donors"],
                   "model": model, "effort": effort, "prompt": p["prompt"], "max_tokens": None, "seed": SEED,
                   "time": datetime.now(timezone.utc).isoformat()}
            t0 = time.time()
            try:
                content, usage = call([{"role": "user", "content": p["prompt"]}])
                cf = pr.parse(content, p["asked_months"])
                rec.update(content=content, reasoning=usage.get("reasoning"), usage=usage, counterfactual=cf,
                           ok=cf is not None, error=None)
            except Exception as e:                      # a call error is recorded and run again next time
                rec.update(content=None, reasoning=None, usage=None, counterfactual=None, ok=False, error=repr(e)[:2000])
            rec["seconds"] = round(time.time() - t0, 1)
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            u = rec["usage"] or {}
            print(f"{model} {pid} {effort}: ok={rec['ok']} finish={u.get('finish_reason')} "
                  f"streamed={u.get('streamed')} {rec['seconds']}s error={rec['error']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, choices=pr.RUNS)
    ap.add_argument("--method", required=True, choices=pr.METHODS)
    ap.add_argument("--models", nargs="+", default=list(pr.MODELS))
    ap.add_argument("--effort", default="default", choices=pr.EFFORTS)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    run(a.run, a.method, a.models, a.effort, a.limit)


if __name__ == "__main__":
    main()
