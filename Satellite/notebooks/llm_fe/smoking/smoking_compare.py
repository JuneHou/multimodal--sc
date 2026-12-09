"""smoking_compare -- the MSPE table of the smoking feature arm from smoking_eval.py's paths (plan
~/.claude/plans/llmfe-smoking-feature.md), one number per method, every method scored against California's observed
cigsale of 1970 to 1988. No model call. Runs in /data/wang/junh/envs/satellite after smoking_eval.py:
    python smoking_compare.py

MSPE: the mean over 1970 to 1988 of (California's observed cigsale minus the synthetic path) squared, the paper's
pre-Proposition 99 MSPE (p. 501). The paper's row is its printed value, "about 3" (p. 501), never computed here. The
gaps (California's observed cigsale minus the synthetic path in 1997, in 2000 and on average over 1989 to 2000) are
reported as sentences under the table, the paper's sentence quoting its printed 24 packs by 1997 (p. 501), about 26 packs
in 2000 (abstract) and almost 20 packs over 1989 to 2000 (p. 500).

Writes results_smoking.md, comparison_smoking.csv and the registry rows between <!-- smoking comparison rows begin -->
and <!-- smoking comparison rows end --> in ../NUMBERS.md.
"""
import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import smoking_eval as E  # noqa: E402
import smoking_lib as S  # noqa: E402

DATE = datetime.date.today().isoformat()      # the date the numbers are read
PAPER = Path(S.SAT / "data" / "simulation" /
             "Synthetic Control Methods for Comparative Case Studies- Estimating the Effect of California’s Tobacco Control Program.pdf")
PAPER_ROW = "the paper's SCM (Abadie, Diamond and Hainmueller 2010)"
PRE = list(range(1970, 1989))
POST = list(range(1989, 2001))


def tag(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s.lower()).strip("_")


def main():
    pred = pd.read_csv(HERE / "predictions_smoking.csv", float_precision="round_trip")
    p = S.panel()
    obs = {t: p["Y"][(S.TREATED, t)] for t in E.PATH_YEARS}
    rows, reg = [], []
    for method, g in pred.groupby("method", sort=False):
        g = g.set_index("year")["prediction"]
        gap = {t: obs[t] - g.loc[t] for t in E.PATH_YEARS}
        rows.append({"method": method, "mspe": float(np.mean([gap[t] ** 2 for t in PRE])),
                     "gap_1997": float(gap[1997]), "gap_2000": float(gap[2000]),
                     "gap_mean_1989_2000": float(np.mean([gap[t] for t in POST]))})
    comp = pd.DataFrame(rows)
    comp.to_csv(HERE / "comparison_smoking.csv", index=False)
    # the fit-years arm's rows, then the covariate arm's when smoking_eval.py produced them
    methods = [E.method_name(a, m, k) for a in E.ARMS for m in E.MODELS for k in E.SEARCHES]
    methods = [m for m in methods if m in set(comp.method)]
    present = [a for a in E.ARMS if any(m.startswith(E.ARMS[a][2] + ", ") for m in methods)]
    # how many of the three programs entered each row's average (smoking_eval.py leaves out a program whose final fit
    # raises), read from programs_smoking.csv
    used = pd.read_csv(HERE / "programs_smoking.csv").groupby("arm", sort=False)["used"].sum().astype(int)
    words = {1: "one", 2: "two", 3: "three"}
    fewer = [m for m in methods if used[m] < 3]
    # rows named in full, as in the table, grouped by how many paths they average (the names hold commas, so a
    # semicolon separates rows)
    groups = [(n, [m for m in fewer if used[m] == n]) for n in (2, 1)]
    fits_text = ("three for every row" if not fewer else
                 "three for every row except " + ", and ".join(
                     f"{words[n]} for {'the row' if len(ms) == 1 else 'the rows'} " + "; ".join(ms)
                     for n, ms in groups if ms))
    out = ["# LLM-FE in front of the paper's SCM on the smoking data, feature arm", "",
           "Table 1. Pre-Proposition 99 MSPE over 1970 to 1988, one number per method: the mean over the 19 years of "
           "(California's observed cigarette sales per capita minus its synthetic California) squared, in packs squared. "
           "The paper's row is the value printed on p. 501, from Synth on the 38 donor states with cigarette sales in "
           "1975, 1980 and 1988 and four covariates. LLM-FE rows are the paper's SCM through Synth on all 38 donor states "
           "refitted on the columns of the three best programs of the search, fitted on 1970 to 1988, synthetic paths "
           f"averaged over those of the three whose final fit runs ({fits_text}). Each search scored a program by the "
           "fit of its synthetic California over the search's own fit years, with a task text that says how the donor "
           "weights are chosen."
           + (" In rows named LLM-FE fit-years score the program sees cigarette sales only, and cigarette sales and "
              "every column the program adds enter at 1975, 1980 and 1988, with no covariates." if "insample" in present
              else "")
           + (" In rows named LLM-FE fit-years score with covariates the program also sees the four covariates; a "
              "returned covariate enters as the paper's Table 1 enters it (averaged over 1980 to 1988, beer over 1984 "
              "to 1988), and cigarette sales and every other column at 1975, 1980 and 1988." if "covariates" in present
              else ""), "",
           "| method | MSPE 1970 to 1988 |", "|---|---|", f"| {PAPER_ROW} | about 3 |"]
    reg.append(("smoking_proposition", "99", "the number in the name of California's Proposition 99", str(PAPER),
                "printed, abstract"))
    reg.append(("smoking_paper_page_mspe", "501", "page of the paper that prints the pre-period MSPE", str(PAPER),
                "printed, p. 501"))
    reg.append(("smoking_mspe_paper", "about 3", "pre-period MSPE 1970 to 1988 of the paper's SCM as printed", str(PAPER),
                "printed, p. 501"))
    for m in methods:
        v = comp[comp.method == m].mspe.iloc[0]
        out.append(f"| {m} | {v:.4f} |")
        reg.append((f"smoking_mspe_{tag(m)}", f"{v:.4f}", f"pre-period MSPE 1970 to 1988, {m}",
                    str(HERE / "comparison_smoking.csv"), "smoking_compare.py, mean of squared gap over 1970 to 1988"))
    sent = ["The paper prints California's sales as 24 packs lower than its synthetic California by 1997, about 26 packs "
            "lower in 2000 and almost 20 packs lower on average over 1989 to 2000."]
    for key, value, what, where in (("smoking_paper_gap_1997", "24", "packs lower by 1997, as printed", "p. 501"),
                                    ("smoking_paper_gap_2000", "about 26", "packs lower in 2000, as printed", "abstract"),
                                    ("smoking_paper_gap_mean", "almost 20", "packs lower on average 1989 to 2000, as printed",
                                     "p. 500")):
        reg.append((key, value, what, str(PAPER), f"printed, {where}"))
    for m in methods:
        r = comp[comp.method == m].iloc[0]
        sent.append(f"For {m}, California's sales minus the synthetic path are {r.gap_1997:.2f} packs in 1997, "
                    f"{r.gap_2000:.2f} in 2000 and {r.gap_mean_1989_2000:.2f} on average over 1989 to 2000.")
        for col, what in (("gap_1997", "gap in 1997"), ("gap_2000", "gap in 2000"),
                          ("gap_mean_1989_2000", "mean gap 1989 to 2000")):
            reg.append((f"smoking_{col}_{tag(m)}", f"{r[col]:.2f}", f"{what}, observed minus synthetic, {m}",
                        str(HERE / "comparison_smoking.csv"), "smoking_compare.py"))
    out += ["", " ".join(sent)]
    # the design numbers the caption names, each checked against smoking.rda
    design = [("smoking_pre_years", len(PRE), "years of the MSPE, 1970 to 1988",
               len([t for t in S.YEARS if t < S.WINDOWS["final"][0]])),
              ("smoking_n_donors", len(S.donors()), "donor states", len(p["units"]) - 1)]
    for key, value, what, check in design:
        assert value == check, (key, value, check)
        reg.append((key, f"{value:g}", what, str(S.DATA), "smoking_lib.panel"))
    (HERE / "results_smoking.md").write_text("\n".join(out) + "\n")
    reg_path = HERE.parent / "NUMBERS.md"
    text = reg_path.read_text()
    start, end = "<!-- smoking comparison rows begin -->", "<!-- smoking comparison rows end -->"
    block = start + "\n" + "\n".join("| " + " | ".join(r) + f" | {DATE} |" for r in reg) + "\n" + end
    if start in text:
        text = text.split(start)[0].rstrip("\n") + "\n" + block + "\n" + text.split(end)[1].lstrip("\n")
    else:
        text = text.rstrip("\n") + "\n" + block + "\n"
    reg_path.write_text(text)
    print("\n".join(out))


if __name__ == "__main__":
    main()
