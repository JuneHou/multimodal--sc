"""program_analysis -- what the LLM-FE programs chosen for the HLS tables compute, and which of their columns can move her
SCM weights (Jun 2026-11-20: "the LLM-FE generate a script for the feature improvement, can we analyze it?"). No model
call. Runs in /data/wang/junh/envs/satellite:  python program_analysis.py

Her SCM call with several series (augsynth 0.2.0, combine_outcomes, combine_method "avg") standardizes each column by
the mean and SD of the donors' values over the fit months and averages the standardized columns into one series; the
weights balance the target against its donors on that one series. Each case (a target and its donors) is fitted alone,
so every column is sorted within each case, on the rows of window final (months before July 2024):
  same       equal for every site of the case in each month (counts, calendar terms, case or month averages)
  empty      no spread among the donors, or no value
  summary    one value per site, the same in every month (site mean, SD, minimum, maximum over the fit months)
  site_rel   NDVI minus, or over, a value of the site's own (its mean over the fit months)
  month_rel  NDVI minus, or over, a value shared by all sites of the case in that month
  ndvi_fn    rises with the row's NDVI wherever NDVI is not negative, in every case (Spearman 0.999 or more): NDVI
             itself, shifts, kNDVI, powers, logs, roots; fold counts those among them that do not rise with NDVI in
             the one case with negative NDVI (target T0035, two donors), where a square or absolute value makes a
             negative NDVI look like a positive one
  other      everything else (ranks, lags, month-to-month changes, products with calendar terms)
Test: her SCM refitted without the "same" columns; the largest change of any donor weight.
Writes program_analysis.csv and program_analysis.log.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hls_eval as E  # noqa: E402
import hls_lib as H  # noqa: E402

KINDS = ["same", "empty", "summary", "site_rel", "month_rel", "ndvi_fn", "other"]


def spread_zero(frame, col, keys):
    s = frame.groupby(keys)[col].agg(lambda x: np.nanmax(x) - np.nanmin(x) if x.notna().any() else 0.0)
    return bool(np.nanmax(s.to_numpy()) < 1e-12)


def kind(X, c):
    v = X[c].astype(float)
    if v.isna().all() or not np.isfinite(v[X.role == "donor"].std()) or v[X.role == "donor"].std() == 0:
        return "empty"
    F = X[["case_id", "site_id", "month", "ndvi"]].assign(v=v)
    if spread_zero(F, "v", ["case_id", "month"]):
        return "same"
    if spread_zero(F, "v", ["case_id", "site_id"]):
        return "summary"
    diff = F.assign(d=F.v - F.ndvi, r=F.v / F.ndvi)
    for keys, name in ((["case_id", "site_id"], "site_rel"), (["case_id", "month"], "month_rel")):
        if spread_zero(diff, "d", keys) or spread_zero(diff, "r", keys):
            return name
    rho = []
    for _, g in F[F.ndvi >= 0].groupby("case_id"):
        ok = g.v.notna()
        rho.append(spearmanr(g.v[ok], g.ndvi[ok]).correlation if ok.sum() > 2 and g.v[ok].nunique() > 1 else 0.0)
    if min(rho) >= 0.999:
        return "ndvi_fn"
    return "other"


def main():
    X0 = H.program_input("final")
    rows, log = [], []
    for model in E.MODELS:
        for k in E.SEARCHES:
            for d in E.best_three(E.LOGS / f"hls_{k}_{model}"):
                X = E.apply_program(d["function"], X0)
                feats = H.feature_columns(X)
                kinds = {c: kind(X, c) for c in feats}
                keep = [c for c in feats if kinds[c] != "same"]
                full, part = H.fit(X, "final"), H.fit(X[H.ID_COLUMNS + keep], "final")
                dw = max(abs(full[t]["weights"][u] - part[t]["weights"][u]) for t in full for u in full[t]["weights"])
                same_nan = sum(int(X[c].isna().any()) for c in feats if kinds[c] == "same")
                neg = X[X.case_id == "T0035"]
                fold = sum(int(spearmanr(neg[c].astype(float), neg.ndvi, nan_policy="omit").correlation < 0.999)
                           for c in feats if kinds[c] == "ndvi_fn")
                row = {"model": model, "search": k, "sample": d["sample_order"], "search_score": d["score"],
                       "columns": len(feats), **{x: sum(v == x for v in kinds.values()) for x in KINDS},
                       "ndvi_fn_folding_negative": fold, "same_columns_with_gaps": same_nan, "max_weight_change_without_same": dw}
                rows.append(row)
                log.append(f"{model} search {k} sample {d['sample_order']}: " +
                           "; ".join(f"{x}: {[c for c in feats if kinds[c] == x]}" for x in KINDS[2:]))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "program_analysis.csv", index=False)
    text = t.to_string(index=False) + "\n\n" + "\n".join(log) + "\n"
    (HERE / "program_analysis.log").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
