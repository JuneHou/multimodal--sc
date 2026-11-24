"""hls_eval -- the predictions behind the two HLS tables (plan of 2026-11-19, "Two tables"), LLM-FE in front of Yujuan's
HLS SCM (her augsynth call of notebooks/HLS/02_ascm_hls_2y.R). No model call. Runs in /data/wang/junh/envs/satellite:
    python hls_eval.py

Table 2, July to September 2024 held out: the prompt held-out answers and the four LLM-FE arms, each fitted on months
before July 2024. Table 1, after the hurricane: her SCM and her SHC read from her provided tables (HLS Test results/,
never rerun), the prompt disaster answers and the four LLM-FE arms fitted on her window (months before October 2024).

LLM-FE arms follow notebooks/llm_fe/scm/scm_eval.py, which follows LLM-FE's evaluation.ipynb:
  1. the three programs of best search score (heapq.nlargest(3) over the scores in sample order, the starting program
     among the candidates, a program without a score set to -1000000.0);
  2. each program applied one case at a time exactly as the task file's evaluate applies it (by_case, identifiers by
     position, the same JSON table into hls_lib.read_table); gate E1: this path on the search's own months reproduces the
     recorded search score of every chosen program;
  3. her SCM call (hls_lib.fit) on the program's columns, the prediction being her weights times the donors' observed
     NDVI; a program that raises is left out, as evaluation.ipynb's `except: continue`;
  4. the predictions of the programs that ran averaged per target and month (np.mean over the programs).
Her SHC is her "selected" pool, the pool her script summarises (04_shc_hls_2y.py, lines 444 and 445).

Her SCM fitted before July 2024 (2026-11-23, Jun "a. add collaborator's results"): her own call (hls_fit.R) on NDVI
alone with her donors, fitted on the months before July 2024, for the held-out tables; gate E4 shows the same call on
her window reproduces her table.

Before Helene (table "before", SCM rows, 2026-11-23): the counterfactual of July to September 2024 from the fits on her
window, months inside every fit, read from her table for her SCM (scm_counterfactual, post False) and weights times
the donors' NDVI for the others, averaged over an arm's three programs.

Donor choice (plan of 2026-11-20, SCM rows only): every control complete on the target's grid is a candidate
(hls_lib.pool_of), and hls_lib.select_donors picks the ten closest to the target over the window's fit months.
  donors chosen by NDVI      her SCM call on NDVI alone with the ten candidates of lowest NDVI distance;
  LLM-FE donor choice arms   the four pool searches (LLMFE/logs/hls_pool_<k>_<model>), steps 1 to 4 above with every
                             candidate as the program's input and the ten donors chosen on each program's columns
                             (gate E1 with hls_lib.search_score pool=True). Search b with DeepSeek holds 15
                             programs, the server having gone down after 17 answered calls (kept, Jun "1. b",
                             2026-11-23).

One comparison target for every method: the observed NDVI of the treatment file
(HLS/treatment/monthly/treatment_site_month_2yr.csv) for each target and month. Gate E3 records the largest difference
between that value and the observed column of her SCM table, her SHC table and her monthly panel.
Gate E2: her SCM table holds exactly the months of her grid that hls_lib fits on, so an LLM-FE arm's window after the
hurricane is her SCM's window.

Writes target_hls.csv (target, month, observed, on_her_scm_grid), predictions_hls.csv (one row per table, method,
target and month), hls_eval.log.
"""
import glob
import heapq
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SAT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SAT / "notebooks" / "prompt_real"))
import hls_lib as H  # noqa: E402
import pr_lib as pr  # noqa: E402

LOGS = HERE.parent / "LLMFE" / "logs"
MODELS = ["gpt-oss-120b", "DeepSeek-V4.1-Flash-thinking-low"]
SEARCHES = ["a", "b"]
FIRST = {"a": "2024-06", "b": "2024-03"}                 # the task file's evaluate
HELD = ["2024-07", "2024-08", "2024-09"]
AFTER = [f"2024-{m}" for m in ("10", "11", "12")] + [f"2025-{m:02d}" for m in range(1, 10)]   # her post months
BEFORE = ["2024-07-01", "2024-08-01", "2024-09-01"]       # the last months before Helene, inside her fit window
HER = SAT / "HLS Test results"
METHOD_NAME = {"without_donors": "target alone", "with_donors": "with donors"}
NDVI_CHOSEN = "donors chosen by NDVI"                   # plan of 2026-11-20, her SCM call on NDVI alone
HER_HELD = "her SCM, fitted before July 2024"             # Jun 2026-11-23 "a. add collaborator's results"
POOL_ARM = "LLM-FE donor choice"                        # plan of 2026-11-20, the four pool searches


def best_three(folder):
    """evaluation.ipynb cell 1, as scm_eval.best_three."""
    s = {}
    for f in glob.glob(str(folder / "samples" / "samples_*.json")):
        d = json.load(open(f))
        s[d["sample_order"]] = d
    order = sorted(s)
    data = [-1000000.0 if s[k]["score"] is None else s[k]["score"] for k in order]
    picked = heapq.nlargest(3, range(len(data)), key=data.__getitem__)
    return [s[order[i]] for i in picked]


def plain(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    return v


def apply_program(function_text, rows):
    """The task file's evaluate (by_case and the JSON table) on the given rows, outside LLM-FE's sandbox."""
    ns = {"pd": pd, "np": np}
    exec(function_text, ns)
    ids = H.ID_COLUMNS
    parts = []
    for _, case in rows.groupby("case_id", sort=True):
        case = case.sort_values(["role", "site_id", "month"], ascending=[False, True, True]).reset_index(drop=True)
        out = ns["modify_features"](case.copy())
        if len(out) != len(case):
            raise ValueError("the program returned a different number of rows")
        out = out.drop(columns=[c for c in ids if c in out.columns]).reset_index(drop=True)
        parts.append(pd.concat([case[ids], out], axis=1))
    X = pd.concat(parts, ignore_index=True)
    d = X.to_dict(orient="split")
    table = {"columns": [str(c) for c in d["columns"]], "data": [[plain(v) for v in row] for row in d["data"]]}
    return H.read_table(json.dumps(table))


def main():
    log, rows, picks = [], [], []
    targets = H.targets()
    assert list(targets) == list(pr.TARGETS)

    # the one comparison target
    tr = pd.read_csv(SAT / "HLS/treatment/monthly/treatment_site_month_2yr.csv", float_precision="round_trip")
    obs = {(s, p[:7]): float(v) for s, p, v in zip(tr.site_id, tr.period, tr.ndvi)}
    her_scm = pd.read_csv(HER / "ascm/monthly/tables/conus_random10_site_effects.csv", float_precision="round_trip")
    her_shc = pd.read_csv(HER / "shc/monthly/tables/site_paths.csv", float_precision="round_trip")
    her_shc = her_shc[her_shc.pool == "selected"]
    grid = H.panel()["grid"]

    # gate E2: her SCM table months are her grid's months
    for t in targets:
        assert sorted(her_scm[her_scm.site == t].date) == grid[t], t
    log.append(f"E2 ok: her SCM table holds exactly the months of her grid at all {len(targets)} targets")

    tgt = []
    for t in targets:
        for m in HELD + AFTER:
            assert np.isfinite(obs[(t, m)]), (t, m)
            tgt.append({"target": t, "month": m, "observed": obs[(t, m)], "on_her_scm_grid": m + "-01" in grid[t]})
    pd.DataFrame(tgt).to_csv(HERE / "target_hls.csv", index=False)

    # gate E3: the observed values of her tables and her panel against the comparison target
    d_scm = max(abs(o - obs[(s, d[:7])]) for s, d, o in zip(her_scm.site, her_scm.date, her_scm.observed)
                if s in targets and d[:7] in HELD + AFTER)
    d_shc = max(abs(o - obs[(s, d[:7])]) for s, d, o in zip(her_shc.site, her_shc.calendar_date, her_shc.observed)
                if s in targets and d[:7] in HELD + AFTER)
    d_pan = max(abs(H.panel()["ndvi"][(t, m + "-01")] - obs[(t, m)]) for t in targets for m in HELD + AFTER
                if (t, m + "-01") in H.panel()["ndvi"])
    log.append(f"E3: largest |observed - comparison target| over July 2024 to September 2025: her SCM table {d_scm:.2g}, "
               f"her SHC table {d_shc:.2g}, her monthly panel {d_pan:.2g}")

    def add(table, method, t, m, v):
        rows.append({"table": table, "method": method, "target": t, "month": m, "prediction": float(v)})

    def add_before(method, fits):
        """Counterfactual of July to September 2024 from fits on her window (months before October 2024): weights
        times the donors' NDVI, averaged over the fits (the three programs of an arm), as her table gives hers."""
        p = H.panel()
        for t in targets:
            for m in BEFORE:
                add("before", method, t, m[:7],
                    np.mean([sum(w * p["ndvi"][(u, m)] for u, w in f[t]["weights"].items()) for f in fits]))

    # her rows, read from her provided tables only
    for r in her_scm[her_scm.site.isin(targets) & her_scm.post].itertuples():
        add("after", "her SCM", r.site, r.date[:7], r.scm_counterfactual)
    for r in her_scm[her_scm.site.isin(targets) & her_scm.date.isin(BEFORE)].itertuples():
        add("before", "her SCM", r.site, r.date[:7], r.scm_counterfactual)
    for r in her_shc[her_shc.site.isin(targets) & (her_shc.period == "post")].itertuples():
        add("after", "her SHC", r.site, r.calendar_date[:7], r.counterfactual)

    # her SCM call on NDVI alone with her donors (hls_fit.R, her fit_unit), fitted on the months before July 2024, for
    # the held-out tables (Jun 2026-11-23 "a. add collaborator's results"). Gate E4: the same call on her own window
    # (months before October 2024) gives her table's weights and counterfactuals.
    p = H.panel()
    hw = pd.read_csv(HER / "ascm/monthly/tables/conus_random10_site_donor_weights.csv", dtype={"site": str, "donor": str},
                     float_precision="round_trip")
    eff = H.fit(H.program_input("effect"), "effect")
    dw = max(abs(eff[t]["weights"][u] - w) for t in targets for u, w in zip(hw[hw.site == t].donor, hw[hw.site == t].scm_weight))
    dc = max(abs(sum(w * p["ndvi"][(u, d)] for u, w in eff[t]["weights"].items()) - v)
             for t in targets for d, v in zip(her_scm[her_scm.site == t].date, her_scm[her_scm.site == t].scm_counterfactual))
    assert dw < 1e-9 and dc < 1e-9, (dw, dc)
    log.append(f"E4 ok: her call on her own window gives her weights (largest difference {dw:.2g}) and her "
               f"counterfactuals at every month of her grid (largest difference {dc:.2g})")
    fin = H.fit(H.program_input("final"), "final")
    for t in targets:
        for m, v in fin[t]["pred"].items():
            add("held_out", HER_HELD, t, m[:7], v)

    # prompt answers
    for run, table in (("held_out", "held_out"), ("disaster", "after")):
        for method in pr.METHODS:
            for model in pr.MODELS:
                for t in targets:
                    rec, _ = pr.chosen(run, method, t, model)
                    if rec is None:
                        continue
                    for m, v in rec["counterfactual"].items():
                        add(table, f"prompt, {METHOD_NAME[method]}, {model}", t, m, v)

    # LLM-FE arms
    search_in = H.program_input("a")
    window_in = {"final": H.program_input("final"), "effect": H.program_input("effect")}
    for model in MODELS:
        for k in SEARCHES:
            folder = LOGS / f"hls_{k}_{model}"
            arm = f"LLM-FE, {model}, search {k}"
            chosen = best_three(folder)
            fits = {"final": [], "effect": []}
            for d in chosen:
                r = H.search_score(apply_program(d["function"], search_in[search_in.month < FIRST[k]]), k)
                assert abs(-r["rmse"] - d["score"]) < 1e-9, (folder.name, d["sample_order"], r["rmse"], d["score"])
                for w in fits:
                    try:
                        res = H.fit(apply_program(d["function"], window_in[w]), w)
                    except Exception as exc:                          # evaluation.ipynb: except: continue
                        log.append(f"{folder.name} sample {d['sample_order']} raised in window {w}: {exc}")
                        picks.append({"arm": arm, "sample": d["sample_order"], "search_score": d["score"],
                                      "window": w, "used": False})
                        continue
                    picks.append({"arm": arm, "sample": d["sample_order"], "search_score": d["score"],
                                  "window": w, "used": True})
                    fits[w].append(res)
            log.append(f"E1 ok: {folder.name} samples {[d['sample_order'] for d in chosen]} reproduce their search "
                       f"scores {[round(d['score'], 6) for d in chosen]}")
            for w, table in (("final", "held_out"), ("effect", "after")):
                assert fits[w], (arm, w)
                for t in targets:
                    months = sorted(fits[w][0][t]["pred"])
                    assert all(sorted(f[t]["pred"]) == months for f in fits[w])
                    for m in months:
                        add(table, arm, t, m[:7], np.mean([f[t]["pred"][m] for f in fits[w]]))
            add_before(arm, fits["effect"])

    # donor choice (plan of 2026-11-20): every candidate as input, ten donors chosen per target by hls_lib.select_donors
    # on the window's fit months, then her SCM call on the chosen donors
    pool_search = H.program_input("a", pool=True)
    pool_in = {"final": H.program_input("final", pool=True), "effect": H.program_input("effect", pool=True)}
    for w, table in (("final", "held_out"), ("effect", "after")):
        res = H.fit(pool_in[w], w, donors=H.select_donors(pool_in[w], w))    # NDVI alone, the input's only series
        if w == "effect":
            add_before(NDVI_CHOSEN, [res])
        for t in targets:
            for m, v in res[t]["pred"].items():
                add(table, NDVI_CHOSEN, t, m[:7], v)
    for model in MODELS:
        for k in SEARCHES:
            folder = LOGS / f"hls_pool_{k}_{model}"
            arm = f"{POOL_ARM}, {model}, search {k}"
            chosen = best_three(folder)
            fits = {"final": [], "effect": []}
            for d in chosen:
                r = H.search_score(apply_program(d["function"], pool_search[pool_search.month < FIRST[k]]), k, pool=True)
                assert abs(-r["rmse"] - d["score"]) < 1e-9, (folder.name, d["sample_order"], r["rmse"], d["score"])
                for w in fits:
                    try:
                        X = apply_program(d["function"], pool_in[w])
                        res = H.fit(X, w, donors=H.select_donors(X, w))
                    except Exception as exc:                          # evaluation.ipynb: except: continue
                        log.append(f"{folder.name} sample {d['sample_order']} raised in window {w}: {exc}")
                        picks.append({"arm": arm, "sample": d["sample_order"], "search_score": d["score"],
                                      "window": w, "used": False})
                        continue
                    picks.append({"arm": arm, "sample": d["sample_order"], "search_score": d["score"],
                                  "window": w, "used": True})
                    fits[w].append(res)
            log.append(f"E1 ok: {folder.name} samples {[d['sample_order'] for d in chosen]} reproduce their search "
                       f"scores {[round(d['score'], 6) for d in chosen]}")
            for w, table in (("final", "held_out"), ("effect", "after")):
                assert fits[w], (arm, w)
                for t in targets:
                    months = sorted(fits[w][0][t]["pred"])
                    assert all(sorted(f[t]["pred"]) == months for f in fits[w])
                    for m in months:
                        add(table, arm, t, m[:7], np.mean([f[t]["pred"][m] for f in fits[w]]))
            add_before(arm, fits["effect"])

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "predictions_hls.csv", index=False)
    pd.DataFrame(picks).to_csv(HERE / "programs_hls.csv", index=False)
    (HERE / "hls_eval.log").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    print(out.groupby(["table", "method"]).size().to_string())


if __name__ == "__main__":
    main()
