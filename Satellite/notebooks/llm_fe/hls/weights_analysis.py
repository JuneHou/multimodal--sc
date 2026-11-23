"""weights_analysis -- how the donor weights of her SCM change when the LLM-FE programs' columns are added (Jun
2026-11-20: "how the weights change with the LLM-FE added compare with other methods. not just bias"). SCM methods only
(SHC has no donors, Jun 2026-11-20 "never put together with SCM"). No model call.
Runs in /data/wang/junh/envs/satellite after hls_eval.py:  python weights_analysis.py

Window: her own, the months of her grid before October 2024, her donors (the window of Table 1). Her SCM weights are read
from her provided table (HLS Test results/ascm/monthly/tables/conus_random10_site_donor_weights.csv, scm_weight), never
refitted. An LLM-FE arm's weights are the mean of its three chosen programs' weights; its counterfactual is that mean
times the donors' NDVI, the same as the mean of the three counterfactuals (gate W1 against predictions_hls.csv). Gate
W2: her weights times the donors' NDVI of her panel give her scm_counterfactual.
Prompt methods with donors return a counterfactual and no weight vector, so they have no row here.

Per target and method:
  n_eff     1 / sum(w^2), the effective number of donors (averaged site by site)
  top       the donor of largest weight, and that weight
  moved     half the sum over donors of |w - w_her|, the share of weight on different donors than hers (0 = her
            weights, 1 = none of her donors' weight kept)
Writes weights_hls.csv (one row per method, target and donor), weights_summary.md, weights_analysis.log.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hls_eval as E  # noqa: E402
import hls_lib as H  # noqa: E402

HER = HERE.parents[2] / "HLS Test results" / "ascm" / "monthly" / "tables"


def main():
    targets = H.targets()
    p = H.panel()
    log, rows = [], []
    hw = pd.read_csv(HER / "conus_random10_site_donor_weights.csv", dtype={"site": str, "donor": str},
                     float_precision="round_trip")
    weights = {"her SCM": {t: dict(zip(hw[hw.site == t].donor, hw[hw.site == t].scm_weight)) for t in targets}}
    for t in targets:
        assert sorted(weights["her SCM"][t]) == sorted(H.donors_of(t)), t

    # gate W2: her weights reproduce her counterfactual
    se = pd.read_csv(HER / "conus_random10_site_effects.csv", float_precision="round_trip")
    d2 = 0.0
    for r in se[se.site.isin(targets) & se.post].itertuples():
        w = weights["her SCM"][r.site]
        d2 = max(d2, abs(sum(x * p["ndvi"][(u, r.date)] for u, x in w.items()) - r.scm_counterfactual))
    log.append(f"W2: her weights times her donors' NDVI against her scm_counterfactual, max |d| {d2:.2g}")

    pred = pd.read_csv(HERE / "predictions_hls.csv", dtype={"target": str}, float_precision="round_trip")
    X0 = H.program_input("effect")
    for model in E.MODELS:
        for k in E.SEARCHES:
            arm = f"LLM-FE, {model}, search {k}"
            fits = []
            for d in E.best_three(E.LOGS / f"hls_{k}_{model}"):
                try:
                    fits.append(H.fit(E.apply_program(d["function"], X0), "effect"))
                except Exception as exc:                          # as hls_eval.py
                    log.append(f"{arm} sample {d['sample_order']} raised: {exc}")
            weights[arm] = {t: {u: float(np.mean([f[t]["weights"][u] for f in fits])) for u in fits[0][t]["weights"]}
                            for t in targets}
            # gate W1: the mean weights give the arm's counterfactuals of predictions_hls.csv
            q = pred[(pred.table == "after") & (pred.method == arm)]
            d1 = max(abs(sum(x * p["ndvi"][(u, m + "-01")] for u, x in weights[arm][t].items()) - v)
                     for t, m, v in zip(q.target, q.month, q.prediction))
            log.append(f"W1: {arm}, mean weights times donors' NDVI against its counterfactuals, max |d| {d1:.2g}")

    summary = []
    for method, W in weights.items():
        for t in targets:
            her = weights["her SCM"][t]
            for u, x in W[t].items():
                rows.append({"method": method, "target": t, "donor": u, "weight": x, "her_weight": her[u]})
        per = []
        for t in targets:
            w = W[t]
            top = max(w, key=w.get)
            her_top = max(weights["her SCM"][t], key=weights["her SCM"][t].get)
            per.append({"n_eff": 1 / sum(x * x for x in w.values()), "top_w": w[top], "same_top": top == her_top,
                        "moved": 0.5 * sum(abs(w[u] - weights["her SCM"][t][u]) for u in w)})
        per = pd.DataFrame(per)
        summary.append({"method": method, "n_eff": per.n_eff.mean(), "top_w": per.top_w.mean(),
                        "same_top": int(per.same_top.sum()), "moved": per.moved.mean(), "moved_max": per.moved.max()})
    pd.DataFrame(rows).to_csv(HERE / "weights_hls.csv", index=False)
    s = pd.DataFrame(summary)

    by_target = pd.DataFrame(rows)
    out = ["Weights of her SCM and of the four LLM-FE arms, her window (months before October 2024), her donors, 15 "
           "targets. Mean over the targets; moved is half the sum of |weight - her weight| over the donors.\n",
           "| method | effective donors | largest weight | same largest donor as hers | weight moved, mean | "
           "weight moved, largest |", "|---|---|---|---|---|---|"]
    for r in s.itertuples():
        out.append(f"| {r.method} | {r.n_eff:.2f} | {r.top_w:.3f} | {r.same_top} of 15 | {r.moved:.3f} | "
                   f"{r.moved_max:.3f} |")
    out.append("\nWeight moved from her SCM, per target\n")
    arms = [m for m in weights if m != "her SCM"]
    out.append("| target | her largest donor (weight) | " + " | ".join(a.replace("LLM-FE, ", "").replace(
        "-V4.1-Flash-thinking-low", "") for a in arms) + " |")
    out.append("|---|---|" + "---|" * len(arms))
    for t in targets:
        her = weights["her SCM"][t]
        top = max(her, key=her.get)
        cells = []
        for a in arms:
            w = weights[a][t]
            cells.append(f"{0.5 * sum(abs(w[u] - her[u]) for u in w):.3f}")
        out.append(f"| {t} | {top} ({her[top]:.3f}) | " + " | ".join(cells) + " |")
    (HERE / "weights_summary.md").write_text("\n".join(out) + "\n")
    (HERE / "weights_analysis.log").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    print("\n".join(out))


if __name__ == "__main__":
    main()
