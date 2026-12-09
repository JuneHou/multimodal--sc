"""sim_compare -- the MSE table of the feature arm from sim_eval.py's predictions (plan
~/.claude/plans/llmfe-simulation-donor-choice.md), one number per method and DGP, every method scored against her
ground truth. No model call. Runs in /data/wang/junh/envs/satellite after sim_eval.py:  python sim_compare.py

MSE: the mean over periods 41 to 60 of (counterfactual minus Y0_true) squared, her counterfactual RMSE squared
(mc_evaluation_r.R line 95). Her row: her counterfactual_rmse of replication 1 squared, from her own file. ATT error:
the mean over periods 41 to 60 of (Y_observed minus counterfactual) minus the true ATT of -3 (her lines 94 and 101),
reported in a sentence under the table.

Writes results_sim.md, comparison_sim.csv and the registry rows between <!-- simulation comparison rows begin --> and
<!-- simulation comparison rows end --> in ../NUMBERS.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_eval as E  # noqa: E402
import sim_lib as S  # noqa: E402

HER = S.SAT / "data" / "simulation" / "mc_results_r" / "sigma_1.0"
DATE = "2026-12-06"                 # the date the numbers are read, after the eight searches
HER_ROW = "her SCM"
TRUE_ATT = -3.0
DGP_NAME = {"dgp1": "DGP 1", "dgp2": "DGP 2"}


def tag(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s.lower()).strip("_")


def main():
    gt = pd.read_csv(S.DATA / "ground_truth.csv", float_precision="round_trip")
    pred = pd.read_csv(HERE / "predictions_sim.csv", float_precision="round_trip")
    rows, reg = [], []
    src_p = str(HERE / "predictions_sim.csv")
    for dgp in S.DGPS:
        her = pd.read_csv(HER / f"mc_replications_{dgp}.csv", float_precision="round_trip").iloc[0]
        rows.append({"dgp": dgp, "method": HER_ROW, "mse": float(her.counterfactual_rmse) ** 2,
                     "att_error": float(her.att_error)})
        y0 = gt[gt.dgp == dgp].set_index("period").Y0_true
        obs = np.array([S.panel(dgp)["Y"][(S.TREATED, t)] for t in E.POST])
        for method, g in pred[pred.dgp == dgp].groupby("method", sort=False):
            g = g.set_index("period").loc[E.POST, "prediction"].to_numpy()
            rows.append({"dgp": dgp, "method": method, "mse": float(np.mean((g - y0.loc[E.POST].to_numpy()) ** 2)),
                         "att_error": float(np.mean(obs - g) - TRUE_ATT)})
    comp = pd.DataFrame(rows)
    comp.to_csv(HERE / "comparison_sim.csv", index=False)
    methods = [HER_ROW] + [f"{E.ARM}, {m}, search {k}" for m in E.MODELS for k in E.SEARCHES]
    out = ["# LLM-FE in front of her SCM on her simulated data, feature arm", "",
           "Table 1. Counterfactual MSE over periods 41 to 60, one number per method and DGP: the mean over the 20 "
           "periods of (counterfactual minus her Y0_true) squared, on her shipped datasets (sigma 1.0, her replication 1). "
           "Her SCM is her counterfactual RMSE of replication 1 squared, from her mc_replications files. LLM-FE rows are "
           "her SCM on all 29 donors refitted on the columns of the three best programs of the search, fitted on periods 1 "
           "to 40, counterfactuals averaged over the three.", "",
           "| method | DGP 1 | DGP 2 |", "|---|---|---|"]
    for m in methods:
        vals = [comp[(comp.dgp == d) & (comp.method == m)].mse for d in S.DGPS]
        out.append(f"| {m} | " + " | ".join(f"{v.iloc[0]:.4f}" for v in vals) + " |")
        for d, v in zip(S.DGPS, vals):
            how = ("her counterfactual_rmse of replication 1 squared, row 1 of her mc_replications file" if m == HER_ROW
                   else "sim_compare.py, mean of squared error against Y0_true")
            reg.append((f"sim_mse_{d}_{tag(m)}", f"{v.iloc[0]:.4f}", f"counterfactual MSE 41 to 60, {m}, {DGP_NAME[d]}",
                        str(HERE / "comparison_sim.csv"), how))
    att = []
    for m in methods:
        a = [comp[(comp.dgp == d) & (comp.method == m)].att_error.iloc[0] for d in S.DGPS]
        att.append(f"The ATT error of {m} is {a[0]:.4f} in DGP 1 and {a[1]:.4f} in DGP 2.")
        for d, v in zip(S.DGPS, a):
            reg.append((f"sim_atterr_{d}_{tag(m)}", f"{v:.4f}", f"ATT error, {m}, {DGP_NAME[d]}",
                        str(HERE / "comparison_sim.csv"), "sim_compare.py, mean of Y_observed minus counterfactual plus 3"))
    out += ["", "The ATT error is the estimated ATT minus the true ATT of -3. " + " ".join(att)]
    # the design numbers the caption and the sentence name, each checked against her config.json
    cfg_path = S.DATA / "config.json"
    cfg = json.loads(cfg_path.read_text())
    design = [("sim_post_first", E.POST[0], "first_treated_period", "first period scored, her first treated period"),
              ("sim_post_last", E.POST[-1], "T", "last period scored, her last period"),
              ("sim_post_n", len(E.POST), "T_post", "number of periods scored"),
              ("sim_n_donors", len(S.donors("dgp1")), "n_donors", "donors of her SCM in each DGP"),
              ("sim_true_att", TRUE_ATT, "true_ATT", "true ATT of her simulated data")]
    for key, value, field, what in design:
        assert value == cfg[field], (key, value, cfg[field])
        reg.append((key, f"{value:g}", what, str(cfg_path), f"config.json {field}"))
    (HERE / "results_sim.md").write_text("\n".join(out) + "\n")
    reg_path = HERE.parent / "NUMBERS.md"
    text = reg_path.read_text()
    start, end = "<!-- simulation comparison rows begin -->", "<!-- simulation comparison rows end -->"
    block = start + "\n" + "\n".join("| " + " | ".join(r) + f" | {DATE} |" for r in reg) + "\n" + end
    if start in text:
        text = text.split(start)[0].rstrip("\n") + "\n" + block + "\n" + text.split(end)[1].lstrip("\n")
    else:
        text = text.rstrip("\n") + "\n" + block + "\n"
    reg_path.write_text(text)
    print("\n".join(out))


if __name__ == "__main__":
    main()
