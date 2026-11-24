"""hls_compare -- the HLS tables from hls_eval.py's predictions, one number per method, every method scored against one
comparison target (target_hls.csv). SCM methods (donors) and SHC methods (the target's own months) are never in one
table (Jun 2026-11-20: "own months is SHC. never put together with SCM again"). No model call.
Runs in /data/wang/junh/envs/satellite after hls_eval.py:
    python hls_compare.py

SCM methods: her SCM, the four LLM-FE arms (her SCM call on the programs' columns), the prompts with donors.
SHC methods: her SHC (selected pool, the pool her script summarises), the prompts with the target alone.

After the hurricane (Tables 1 and 2), the comparison with her results: for each target the mean over the months she
uses of observed minus counterfactual (her effect), then the mean over the 15 targets (Jun's answer "both" to the
option "the mean over the 15 targets of her effect (observed minus counterfactual) over the months she uses",
2026-11-19). Months she uses: her SCM, every month of her grid after September 2024 (her site_effects post rows); her
SHC, October to December 2024 (her site_paths post rows). Gate C1: her rows equal the mean over the 15 targets of her own
scm_att and of her own SHC mean_effect.
Before Helene (Table 5, SCM): for each target the mean of observed minus counterfactual over July to September
2024, inside the fit of Table 1 (months before October 2024); same formula as Tables 1 and 2.
July to September 2024 held out (Tables 3 and 4): for each target the RMSE over the three months, sqrt(mean((observed -
prediction)^2)), the formula of her 02_ascm_hls_2y.R (line 212), then the mean over the 15 targets as her describe()
averages the per-site RMSE (line 361).
A method enters a table only when it predicts every target month of that table (as compare_P10.py); the others are
listed under it with their count.

Writes results_hls.md, comparison_hls.csv and the registry rows between <!-- HLS comparison rows begin --> and
<!-- HLS comparison rows end --> in ../NUMBERS.md.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SAT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import hls_eval as E  # noqa: E402
import hls_lib as H  # noqa: E402

HELD = ["2024-07", "2024-08", "2024-09"]
SHC_AFTER = ["2024-10", "2024-11", "2024-12"]
NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
LONG = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
        "December"]
HER = SAT / "HLS Test results"
DATE = "2026-11-23"
POOL_TEXT = ("Donors chosen by NDVI is her SCM call on NDVI alone, fitted on {months} with the ten controls closest to "
             "the target in NDVI over those months. LLM-FE donor choice arms run each program on the target and every "
             "control complete on its grid, take the ten controls closest to the target on the program's columns "
             "over {months} as donors and fit her SCM call on them, {what} averaged over the three best programs of "
             "the search. Search b with DeepSeek holds 15 programs besides the starting program, each other search 21.")


def short(m):
    return f"{NAMES[int(m[5:]) - 1]} {m[:4]}"


def long(m):
    return f"{LONG[int(m[5:]) - 1]} {m[:4]}"


def tag(s):
    return hashlib.md5(s.encode()).hexdigest()[:8]


def is_shc(method):
    return method.startswith(("her SHC", "prompt, target alone"))


def order(methods, shc):
    if shc:
        first = ["her SHC"] + sorted(m for m in methods if m.startswith("prompt, target alone"))
    else:
        first = ["her SCM", E.HER_HELD] + sorted(m for m in methods if m.startswith("LLM-FE, ")) + [E.NDVI_CHOSEN] + \
                sorted(m for m in methods if m.startswith(E.POOL_ARM)) + \
                sorted(m for m in methods if m.startswith("prompt, with donors"))
    return [m for m in first if m in methods]


def main():
    tg = pd.read_csv(HERE / "target_hls.csv", dtype={"target": str}, float_precision="round_trip")
    pr = pd.read_csv(HERE / "predictions_hls.csv", dtype={"target": str}, float_precision="round_trip")
    sc = pd.read_csv(SAT / "notebooks/prompt_real/results/scores.csv")
    obs = {(t, m): v for t, m, v in zip(tg.target, tg.month, tg.observed)}
    grid = {(t, m): g for t, m, g in zip(tg.target, tg.month, tg.on_her_scm_grid)}
    targets = sorted(tg.target.unique())
    after = sorted(m for m in tg.month.unique() if m >= "2024-10")
    src_t, src_c = str(HERE / "target_hls.csv"), str(HERE / "comparison_hls.csv")
    reg, out, rows, log = [], [], [], []
    her_donors = [len(H.donors_of(t)) for t in targets]
    pool = [len(H.pool_of(t)) for t in targets]

    def donors(method, run):
        if method.startswith("prompt"):
            model = method.split(", ")[-1]
            n = sc[(sc.run == run) & (sc.method == "with_donors") & (sc.model == model) & (sc.status == "answered")]
            return f"prompt's own, {int(n.n_donors.min())} to {int(n.n_donors.max())}"
        if method == E.NDVI_CHOSEN or method.startswith(E.POOL_ARM):
            return f"ten chosen from {min(pool)} to {max(pool)} controls"
        return f"her assigned, {min(her_donors)} to {max(her_donors)}"   # her SCM and her SCM fitted before July 2024

    tables = [
        # (number, table in predictions_hls.csv, prompt run, SHC?, sample, title, column)
        (1, "after", "disaster", False, [(t, m) for t in targets for m in after if grid[(t, m)]],
         "SCM, after the hurricane", "mean effect, observed minus counterfactual"),
        (2, "after", "disaster", True, [(t, m) for t in targets for m in SHC_AFTER],
         "SHC, after the hurricane", "mean effect, observed minus counterfactual"),
        (3, "held_out", "held_out", False, [(t, m) for t in targets for m in HELD],
         "SCM, July to September 2024 held out", "mean per-target RMSE"),
        (4, "held_out", "held_out", True, [(t, m) for t in targets for m in HELD],
         "SHC, July to September 2024 held out", "mean per-target RMSE"),
        (5, "before", None, False, [(t, m) for t in targets for m in HELD],
         "SCM, gap before Helene inside her fit window", "mean gap, observed minus counterfactual"),
        (6, "held_out", "held_out", False, [(t, m) for t in targets for m in HELD],
         "SCM, bias on July to September 2024 held out", "mean bias, observed minus prediction"),
    ]
    caption = {
        1: lambda n: (f"For each target the mean over the months of her SCM grid after September 2024 (Table A2 "
                      f"without an asterisk, {n} target months, seven to 11 per target) of observed minus "
                      "counterfactual, then the mean over the 15 targets. Her SCM from her provided monthly table. "
                      "LLM-FE arms are her SCM call fitted on her months through September 2024 with the columns of "
                      "the three best programs of the search, counterfactuals averaged over the three. " + POOL_TEXT.format(
                          months="her months through September 2024", what="counterfactuals") + " Prompt with "
                      "donors from the disaster run, target NDVI through September 2024, donors' NDVI through "
                      "September 2025."),
        2: lambda n: (f"For each target the mean over October, November and December 2024 (Table A2, {n} target "
                      "months) of observed minus counterfactual, then the mean over the 15 targets. Her SHC (selected "
                      "pool) from her provided monthly table. Prompt with the target alone from the disaster run, "
                      "target NDVI through September 2024."),
        3: lambda n: (f"For each target the RMSE over July, August and September 2024 (Table A1, {n} target months), "
                      "sqrt(mean((observed - prediction)^2)), then the mean over the 15 targets. LLM-FE arms are her "
                      "SCM call fitted on the months through June 2024 with the columns of the three best programs "
                      "of the search, predictions averaged over the three. " + POOL_TEXT.format(
                          months="the months through June 2024", what="predictions") + " Prompt with donors from the "
                      "held-out run, "
                      "target NDVI through June 2024, donors' NDVI through September 2024."),
        6: lambda n: (f"For each target the mean over July, August and September 2024 (Table A1, {n} target months) of "
                      "observed minus prediction, then the mean over the 15 targets; the true effect in these months is "
                      "zero, so the value is the bias. Every row is fitted on the months before July 2024. Her SCM "
                      "fitted before July 2024 is her own call (hls_fit.R) on NDVI with her donors, which on her window "
                      "gives her table exactly (gate E4 of hls_eval.py). Other rows as Table 3."),
        5: lambda n: (f"For each target the mean over July, August and September 2024 (Table A1, {n} target months) of "
                      "observed minus counterfactual, then the mean over the 15 targets. Every row is fitted on her "
                      "months before October 2024, the fit of Table 1, so these three months lie inside every fit. Her "
                      "SCM from her provided monthly table (scm_counterfactual of those months). Other rows: weights "
                      "of the Table 1 fits times the donors' NDVI, averaged over the three best programs of a search."),
        4: lambda n: (f"For each target the RMSE over July, August and September 2024 (Table A1, {n} target months), "
                      "sqrt(mean((observed - prediction)^2)), then the mean over the 15 targets. Prompt with the "
                      "target alone from the held-out run, target NDVI through June 2024."),
    }

    # gate C1: her rows read back equal her own summaries
    ss = pd.read_csv(HER / "ascm/monthly/tables/conus_random10_site_summary.csv", float_precision="round_trip")
    sm = pd.read_csv(HER / "shc/monthly/tables/site_summary.csv", float_precision="round_trip")
    her_scm = float(np.mean([ss[ss.site == t].scm_att.iloc[0] for t in targets]))
    her_shc = float(np.mean([sm[(sm.site == t) & (sm.pool == "selected")].mean_effect.iloc[0] for t in targets]))

    # Tables A1 and A2, the comparison target
    out.append("# LLM-FE in front of her HLS SCM, compared with her results and the prompt methods\n")
    out.append("Table A1. The comparison target for Tables 3, 4, 5 and 6, the observed NDVI of each target in July, August "
               "and September 2024 from the treatment file (HLS/treatment/monthly/treatment_site_month_2yr.csv).\n")
    out.append("| target | " + " | ".join(short(m) for m in HELD) + " |\n|---|" + "---|" * len(HELD))
    for t in targets:
        out.append(f"| {t} | " + " | ".join(f"{obs[(t, m)]:.4f}" for m in HELD) + " |")
    out.append("\nTable A2. The comparison target for Tables 1 and 2, the observed NDVI of each target from October "
               "2024 to September 2025 from the same file. An asterisk marks a month her SCM grid does not hold.\n")
    out.append("| target | " + " | ".join(short(m) for m in after) + " |\n|---|" + "---|" * len(after))
    for t in targets:
        out.append(f"| {t} | " + " | ".join(f"{obs[(t, m)]:.4f}" + ("" if grid[(t, m)] else "*") for m in after)
                   + " |")
    for t in targets:
        for m in HELD + after:
            reg.append((f"hls_tg_{t}_{m}", f"{obs[(t, m)]:.4f}", f"observed NDVI of {t} in {long(m)}", src_t,
                        "treatment file ndvi, written by hls_eval.py"))

    reg.append(("hls_controls", str(len(H.panel()["controls"])), "control sites of her design (candidate 0 in her monthly "
                "panel)", str(H.PANELS / "conus_random10_monthly_ndvi.csv"), "count of distinct sites"))
    for name, v, what in (("hls_pool_min", min(pool), "fewest"), ("hls_pool_max", max(pool), "most")):
        reg.append((name, str(v), f"{what} candidates of a target, her controls complete on the target's grid",
                    str(H.PANELS / "conus_random10_monthly_ndvi.csv"), "hls_lib.pool_of, over the 15 targets"))

    for num, table, run, shc, sample, title, col in tables:
        p = pr[pr.table == table]
        methods = order({m for m in p.method.unique() if is_shc(m) == shc}, shc)
        missing, kept = [], []
        for method in methods:
            q = p[p.method == method]
            got = {(t, m): v for t, m, v in zip(q.target, q.month, q.prediction)}
            have = [t for t in targets if all(k in got for k in sample if k[0] == t)]
            if len(have) < len(targets):
                missing.append((method, len(have)))
                continue
            per = {}
            for t in targets:
                ks = [k for k in sample if k[0] == t]
                if table in ("after", "before") or num == 6:
                    per[t] = float(np.mean([obs[k] - got[k] for k in ks]))
                else:
                    per[t] = float(np.sqrt(np.mean([(obs[k] - got[k]) ** 2 for k in ks])))
                rows.append({"table": num, "method": method, "target": t, "value": per[t]})
            v = float(np.mean(list(per.values())))
            rows.append({"table": num, "method": method, "target": "mean", "value": v})
            kept.append((method, v))
            if method == "her SCM" and num == 5:
                se = pd.read_csv(HER / "ascm/monthly/tables/conus_random10_site_effects.csv", float_precision="round_trip")
                ref = float(np.mean([se[(se.site == t) & se.date.str[:7].isin(HELD)].scm_effect.mean() for t in targets]))
                assert abs(v - ref) < 1e-12, (v, ref)
                log.append(f"C2 ok: Table {num} her SCM {v:.6f} equals the mean of her scm_effect over July to September "
                           "2024 over the 15 targets")
            elif method == "her SCM":
                assert abs(v - her_scm) < 1e-12, (v, her_scm)
                log.append(f"C1 ok: Table {num} her SCM {v:.6f} equals the mean of her scm_att over the 15 targets")
            if method == "her SHC":
                assert abs(v - her_shc) < 1e-12, (v, her_shc)
                log.append(f"C1 ok: Table {num} her SHC {v:.6f} equals the mean of her mean_effect over the 15 targets")
        out.append(f"\nTable {num}. {title}, one number per method. {caption[num](len(sample))}\n")
        if shc:
            out.append(f"| method | {col} |\n|---|---|")
        else:
            out.append(f"| method | donors | {col} |\n|---|---|---|")
        for method, v in kept:
            out.append(f"| {method} | {v:.4f} |" if shc else f"| {method} | {donors(method, run)} | {v:.4f} |")
            reg.append((f"hls_t{num}_{tag(method)}", f"{v:.4f}", f"Table {num} ({title}) {col}, {method}", src_c,
                        "per target over the table's months, then mean over 15 targets"))
        reg.append((f"hls_t{num}_n_target_months", str(len(sample)), f"target months of Table {num} ({title})",
                    src_t, "count of the table's target months"))
        if missing:
            out.append(f"\nNot in Table {num}, methods without a prediction for every target month of it\n")
            out.append("| method | targets predicted |\n|---|---|")
            for method, k in missing:
                out.append(f"| {method} | {k} of {len(targets)} |")
                reg.append((f"hls_t{num}_miss_{tag(method)}", str(k), f"targets fully predicted, {method}, Table "
                            f"{num}", src_c, "methods left out"))

    pd.DataFrame(rows).to_csv(HERE / "comparison_hls.csv", index=False)
    (HERE / "results_hls.md").write_text("\n".join(out) + "\n")
    (HERE / "hls_compare.log").write_text("\n".join(log) + "\n")
    reg_path = HERE.parent / "NUMBERS.md"
    text = reg_path.read_text()
    start, end = "<!-- HLS comparison rows begin -->", "<!-- HLS comparison rows end -->"
    block = start + "\n" + "\n".join("| " + " | ".join(r) + f" | {DATE} |" for r in reg) + "\n" + end
    if start in text:
        text = text.split(start)[0].rstrip("\n") + "\n" + block + "\n" + text.split(end)[1].lstrip("\n")
    else:
        text = text.rstrip("\n") + "\n" + block + "\n"
    reg_path.write_text(text)
    print("\n".join(log))
    print("\n".join(out))


if __name__ == "__main__":
    main()
