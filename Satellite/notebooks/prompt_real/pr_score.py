"""Score every step 2 case and write results/scores.csv, one row per run, method, model and target.

    python notebooks/prompt_real/pr_score.py        from Satellite/

value is the mean over the asked months of the target's observed NDVI minus the model's counterfactual (step 1's ATT
formula). In the held-out run the true value is 0, so value is the bias. In the disaster run there is no truth, so value
is the estimated effect. status is answered, cut at 30 min, call error or no answer line. One run per case.
"""
import pandas as pd

import pr_lib as pr


def status(run, method, model, site):
    rec, eff = pr.chosen(run, method, site, model)
    if rec is not None:
        return rec, eff, "answered"
    r = pr.last_records(pr.record_path(run, method, model, "default")).get(pr.prompt_id(run, method, site))
    if r is None:
        return None, None, "missing"
    if r.get("error"):
        return None, None, "call error"
    if pr.is_cut(r):
        return None, None, "cut at 30 min"
    return None, None, "no answer line"


def main():
    treat = pr.series(pr.TREAT)
    rows = []
    for run in pr.RUNS:
        for method in pr.METHODS:
            for model in pr.MODELS:
                for site in pr.TARGETS:
                    rec, eff, st = status(run, method, model, site)
                    rows.append({"run": run, "method": method, "model": model, "site": site, "status": st,
                                 "effort": eff, "n_donors": len(rec["donors"]) if rec else None,
                                 "value": pr.effect(run, site, treat, rec["counterfactual"]) if rec else None})
    pr.RESULTS.mkdir(exist_ok=True)
    d = pd.DataFrame(rows)
    d.to_csv(pr.RESULTS / "scores.csv", index=False)
    print(d.groupby(["run", "method", "model", "status"]).size().to_string())


if __name__ == "__main__":
    main()
