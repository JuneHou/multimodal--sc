"""compare_P10 — every method of the Satellite folder that predicted the 27 cells of the notebook 10 monthly data in
August 2024 (P10), each with one number per sensor, all scored from their own predictions against one comparison target
(target_P10.csv). Jun 2026-11-19: "i need see the comparison target which exactly same for all", "a method should has one
nunmber", "rethink and screen all files in satellite folder". No model call.
Runs in /data/wang/junh/envs/satellite after scm_eval.py:  python compare_P10.py

Predictions, read where each experiment stored them:
  her SCM, the four LLM-FE arms, her SHC (notebook 10 code)   results_P10.csv (scm_eval.py)
  rules on the target's own P01 to P09                         notebooks/llm_band_sc/lb_baselines.rule_predictions
  prompt answers, SHC prompt and its variants                  notebooks/llm_band_sc/lb_replies_{shc,abl_*,shc_steps}_*.jsonl
  skills and SkillFoundry profiles                             notebooks/skillfoundry_profile/results/cells_monthly.csv
Score: her notebook 15 Block 10 (cell 20), run unchanged on every method's records against target_P10.csv. A method enters a sensor's table only when
it predicts every band of every target site of that sensor. Writes comparison_P10.csv, results_P10.md and the registry
rows of results_P10.md between <!-- P10 comparison rows begin --> and <!-- P10 comparison rows end --> in ../NUMBERS.md.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NB = HERE.parents[1]
LB = NB / "llm_band_sc"
sys.path.insert(0, str(LB))
import lb_lib as lb  # noqa: E402
import lb_baselines  # noqa: E402

NAME = {"sentinel1": "Sentinel-1", "sentinel2": "Sentinel-2"}
OWN = "SHC"        # the target's own months (Jun 2026-11-19: "own months are SHC donors are SCM, the difference is method")
DON5 = "SCM"
DON10 = "SCM"
DONORS = {}       # method -> number of donors, for the SCM methods
BAND = {lb.disp(b): b for s in lb.SENSORS for b in lb.BANDS[s]}       # display name -> band ("VV-VH" -> "VV_minus_VH")


def collect():
    preds, inputs = {}, {}

    def put(method, inp, sensor, site, band, value):
        preds.setdefault(method, {})[(sensor, site, band)] = float(value)
        inputs[method] = inp

    res = pd.read_csv(HERE / "results_P10.csv", float_precision="round_trip")
    for r in res.itertuples():
        put(r.method, OWN if r.method.startswith("her SHC") else DON10, r.sensor, r.site_id, r.band, r.prediction)
        if not r.method.startswith("her SHC"):
            DONORS[r.method] = 10
    P = [json.loads(l) for l in open(LB / "lb_prompts_shc.jsonl")]
    for p in P:
        for rule, vals in lb_baselines.rule_predictions(p["train"]).items():
            for b, v in vals.items():
                put(f"rule: {rule}", OWN, p["sensor"], p["target_site"], BAND[b], v)
    label = {"shc": "SHC prompt", "abl_noguide": "SHC prompt [noguide]", "abl_anon": "SHC prompt [anon]",
             "abl_nocal": "SHC prompt [nocal]", "abl_rule": "SHC prompt [rule]", "shc_steps": "SHC prompt [steps]",
             "scm": "SCM prompt, five donors"}     # five donors: its own segment (Jun "add the five donot back in another segment, with 10 donors and 5 donors", 2026-11-19)
    # one run per method: the main folder holds the later run of each open-weight model (a copy of runs/run2, as
    # lb_arms.sources states); gpt-5.5 was run only into runs/, so its later run is taken the same way
    extra = {"shc": [LB / "runs/gpt55_run2_2026-09-17/lb_replies_shc_gpt-5.5_low.jsonl"],
             "shc_steps": [LB / "runs/gpt55_steps_run1_2026-09-19/lb_replies_shc_steps_gpt-5.5_low.jsonl"]}
    for exp, lab in label.items():
        for f in sorted(LB.glob(f"lb_replies_{exp}_*.jsonl")) + extra.get(exp, []):
            if exp == "shc" and any(f.name.startswith(f"lb_replies_shc_{x}_") for x in ("configure", "design", "implement", "steps")):
                continue
            last = {}
            for line in open(f):
                r = json.loads(line)
                last[r["prompt_id"]] = r                                   # the last record of a prompt, as lb_score
            for pid, r in last.items():
                eff = r.get("reasoning_effort", "default")
                m = f"{lab}, {r['model']}" + ("" if eff == "low" else f" ({eff} effort)")
                inputs[m] = DON5 if exp == "scm" else OWN
                preds.setdefault(m, {})
                if exp == "scm":
                    DONORS[m] = 5
                if not r.get("ok"):
                    continue
                s, site = _site(pid)
                for b, v in r["values"].items():
                    put(m, DON5 if exp == "scm" else OWN, s, site, BAND[b], v)
    # her early SCM test (scripts/14_test_scm_validation.ipynb, five donors) on the five donors of the SCM prompt, as
    # lb_score.score_scm computes it with her solver and scaler, the prediction put back in band units
    F = pd.read_csv(lb.FEATURES_CSV)
    Q = [json.loads(l) for l in open(LB / "lb_prompts_scm.jsonl")]
    early = "her early SCM test (scripts/14_test_scm_validation), five donors"
    for s in lb.SENSORS:
        cols = lb.FEAT[s]
        d = F[F.sensor == s].copy()
        means, stds = lb.her_scaler(d, cols, lb.PRE)
        d[cols] = (d[cols] - means) / stds
        mat = lambda site, periods: d[d.site_id == site].set_index("seq").reindex(periods)[cols].to_numpy(float)
        for p in [q for q in Q if q["sensor"] == s]:
            site, donors = p["target_site"], p["donors"]
            w = lb.her_solve(mat(site, lb.PRE).reshape(-1), np.column_stack([mat(j, lb.PRE).reshape(-1) for j in donors]))
            pred = w @ np.stack([mat(j, [lb.TARGET])[0] for j in donors])
            native = pred * stds[cols].to_numpy() + means[cols].to_numpy()
            for b, v in zip(lb.BANDS[s], native):
                put(early, DON5, s, site, b, v)
    DONORS[early] = 5
    cm = pd.read_csv(NB / "skillfoundry_profile/results/cells_monthly.csv")
    cm = cm[(cm.status == "processed") & (cm.model != "reference")]
    for r in cm.itertuples():
        kind = "skill" if r.skill.startswith("shc-") else "SkillFoundry profile"
        put(f"{kind} {r.skill}, {r.model}", OWN, r.sensor, r.site_id, r.band, r.synthetic_P10)
    return preds, inputs


def _site(pid):
    s = "sentinel1" if pid.startswith("s1_") else "sentinel2"
    return s, "treatment_" + pid.split("treatment_")[1][:4]


def main():
    """Every method's predictions as her cell 18 records (error = actual - synthetic, squared_error = error ** 2), then
    her notebook 15 Block 10 (cell 20) run unchanged on them through scm_her.block10: per method, sensor, band and target
    site the mean squared error over the held-out months (here August 2024 alone), then per method, sensor and band the
    mean over the target sites, her mean_mse, the number her Block 11 figure plots."""
    sys.path.insert(0, str(HERE))
    import scm_her
    tg = pd.read_csv(HERE / "target_P10.csv", float_precision="round_trip")
    target = {(r.sensor, r.site_id, r.band): r.observed for r in tg.itertuples()}
    preds, inputs = collect()
    records, missing = [], []
    for m, p in preds.items():
        for s in lb.SENSORS:
            keys = [k for k in target if k[0] == s]
            have = [k for k in keys if k in p and np.isfinite(p[k])]
            if len(have) < len(keys):
                n_sites = len({k[1] for k in keys}) - len({k[1] for k in keys if k not in have})
                missing.append((m, s, n_sites, len({k[1] for k in keys})))
                continue
            for k in keys:
                actual, synthetic = target[k], p[k]
                error = float(actual - synthetic)
                records.append({"treatment_id": k[1], "sensor": s, "method": m, "band": k[2],
                                "holdout_month": pd.Timestamp(2024, 8, 1), "actual": float(actual),
                                "synthetic": float(synthetic), "error": error, "squared_error": error ** 2,
                                "evaluation_type": "heldout_P10"})
    summary, printed = scm_her.block10(records)
    summary["design"] = summary.method.map(inputs)
    summary["donors"] = summary.method.map(DONORS)
    assert (summary.n_sites == summary.sensor.map(tg.groupby("sensor").site_id.nunique())).all()
    summary.to_csv(HERE / "comparison_P10.csv", index=False, float_format="%.17g")
    write_doc(summary, missing, tg)


def write_doc(c, missing, tg):
    out, reg = [], []
    src = str(HERE / "comparison_P10.csv")
    out.append("Table 1. The comparison target: each target site's observed value in August 2024 (P10), the one table "
               "every method is scored against (Sentinel-1 in dB; Sentinel-2 reflectance and indices)\n")
    for s in lb.SENSORS:
        bands = lb.BANDS[s]
        w = tg[tg.sensor == s].pivot(index="site_id", columns="band", values="observed")[bands]
        out.append(f"{NAME[s]}\n\n| target site | " + " | ".join(bands) + " |\n|---|" + "---|" * len(bands))
        for site, r in w.iterrows():
            vals = [f"{r[b]:.4f}" for b in bands]
            out.append(f"| {site} | " + " | ".join(vals) + " |")
            for b, v in zip(bands, vals):
                reg.append((f"tg_{s}_{site[-4:]}_{b}", v, f"observed value at P10, {NAME[s]} {site} {b}",
                            str(HERE / "target_P10.csv"), "her notebook 15 loader on the notebook 10 composites"))
        out.append("")
    formula = ("her notebook 15 Block 10 (cell 20) run unchanged on every method's predictions: per target site and "
               "band the squared error of August 2024 (observed from Table 1), then the mean over the target sites "
               "(her mean_mse), in band units; Sentinel-2 values multiplied by 10,000")
    fmt = {"sentinel1": lambda v: f"{v:.4f}", "sentinel2": lambda v: f"{v * 1e4:.2f}"}

    def band_table(sub, s, with_donors):
        bands = lb.BANDS[s]
        idx = ["method", "design", "donors"] if with_donors else ["method", "design"]
        w = sub[sub.sensor == s].pivot_table(index=idx, columns="band", values="mean_mse").reset_index()
        w["g"] = w.design.map(["SCM", "SHC"].index)
        w = w.sort_values((["donors"] if with_donors else []) + ["g", "method"],
                          ascending=([False] if with_donors else []) + [True, True])
        out.append("| method | " + ("donors" if with_donors else "design") + " | " + " | ".join(bands) + " |\n|---|---|"
                   + "---|" * len(bands))
        for _, r in w.iterrows():
            vals = [fmt[s](r[b]) for b in bands]
            out.append(f"| {r['method']} | " + (f"{int(r['donors'])}" if with_donors else r["design"]) + " | "
                       + " | ".join(vals) + " |")
            for b, v in zip(bands, vals):
                reg.append((f"{'don' if with_donors else 'cmp'}_{s}_{b}_{hashlib.md5(r['method'].encode()).hexdigest()[:8]}",
                            v, f"{r['method']}, {NAME[s]} {b}, her notebook 15 mean_mse at P10"
                            + ("" if s == "sentinel1" else ", times 10^4"), src,
                            "scm_her.block10 (her cell 20) on the method's records"))
        out.append("")

    main_rows = c[c.donors != 5]
    for i, s in enumerate(lb.SENSORS):
        n_sites = tg[tg.sensor == s].site_id.nunique()
        out.append(f"Table {i + 2}. {NAME[s]}, {n_sites} target sites, one number per method and band: {formula}\n")
        band_table(main_rows, s, False)
    out.append(f"Table 4. SCM with ten donors and with five donors, one number per method and band: {formula}\n")
    for s in lb.SENSORS:
        out.append(f"{NAME[s]}\n")
        band_table(c[c.donors.notna()], s, True)
    out.append("Not in Tables 2 to 4: methods without a prediction for every band of every target site of a sensor\n")
    out.append("| method | sensor | target sites predicted |\n|---|---|---|")
    for m, s, k, n in sorted(missing, key=lambda x: (x[1], x[0])):
        out.append(f"| {m} | {NAME[s]} | {k} of {n} |")
        reg.append((f"miss_{s}_{hashlib.md5(m.encode()).hexdigest()[:8]}", str(k), f"target sites of {NAME[s]} with a prediction for every "
                    f"band, {m}", src, "methods left out of the tables"))
    (HERE / "results_P10.md").write_text("\n".join(out) + "\n")
    reg_path = HERE.parent / "NUMBERS.md"
    text = reg_path.read_text()
    for a, b in (("<!-- scm eval rows begin -->", "<!-- scm eval rows end -->"),):
        if a in text:
            text = text.split(a)[0].rstrip("\n") + "\n" + text.split(b)[1].lstrip("\n")
    start, end = "<!-- P10 comparison rows begin -->", "<!-- P10 comparison rows end -->"
    block = start + "\n" + "\n".join("| " + " | ".join(r) + " | 2026-11-19 |" for r in reg) + "\n" + end
    if start in text:
        text = text.split(start)[0].rstrip("\n") + "\n" + block + "\n" + text.split(end)[1].lstrip("\n")
    else:
        text = text.rstrip("\n") + "\n" + block + "\n"
    reg_path.write_text(text)
    print("\n".join(out))


if __name__ == "__main__":
    main()
