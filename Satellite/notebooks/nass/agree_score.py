"""Score the agreement reading: the change of each model's coded crop condition from the month before against the change
of each target's monthly NDVI from the month before, June to September 2024, Pearson correlation per model and target.

    python notebooks/nass/agree_score.py

Writes agreement/monthly.csv, agreement/results.csv, agreement/agreement.md and agreement/reasons.md (each model's
reason for each month, word for word), and the registry rows of agreement.md
into NUMBERS.md between the markers below (the rest of NUMBERS.md is kept; nass_site_folders.py rewrites the whole file,
so rerun this script after it).
"""
from datetime import date

import numpy as np
import pandas as pd

import agree_lib as ag

BEGIN, END = "<!-- agreement rows begin -->", "<!-- agreement rows end -->"


def main():
    ag.OUT.mkdir(exist_ok=True)
    nd = ag.ndvi()
    rep = ag.reports()
    rows, res, answers = [], [], {}
    for model in ag.MODELS:
        ch = ag.chosen(model)
        answers[model] = ch
        for t in nd.index:
            prev = None
            for m in ag.MONTHS:
                cls, eff, _ = ch.get(m, (None, None, None))
                code = ag.CODES.get(cls) if cls else None
                v = float(nd.at[t, m])
                r = {"model": model, "target": t, "month": m, "class": cls, "effort": eff, "code": code, "ndvi": v,
                     "change_code": None, "change_ndvi": None}
                if prev is not None:
                    r["change_ndvi"] = v - prev["ndvi"]
                    if code is not None and prev["code"] is not None:
                        r["change_code"] = code - prev["code"]
                rows.append(r)
                prev = r
            d = [r for r in rows if r["model"] == model and r["target"] == t and r["month"] in ag.CHANGES
                 and r["change_code"] is not None]
            res.append({"model": model, "target": t, "n_changes": len(d),
                        "r": ag.pearson([x["change_code"] for x in d], [x["change_ndvi"] for x in d]) if len(d) == 4
                        else float("nan")})
    monthly, results = pd.DataFrame(rows), pd.DataFrame(res)
    monthly.to_csv(ag.OUT / "monthly.csv", index=False)
    results.to_csv(ag.OUT / "results.csv", index=False)
    write_md(rep, answers, results)
    write_reasons(rep, answers)
    print(results.pivot(index="target", columns="model", values="r").round(3).to_string())


def write_reasons(rep, answers):
    L = ["# The reason each model gave for each month's crop condition", "",
         "Each language model read all weekly Virginia crop reports released in the month and named the crop condition "
         "with its reason. The reasons are copied word for word from the replies.", ""]
    for m in ag.MONTHS:
        r = rep[rep.release_month == m]
        L += [f"## {m}", "", "Reports read. " + "; ".join(f"{n}, week ending {w}" for n, w in zip(r.name, r.week_ending)) + ".", ""]
        for k in ag.MODELS:
            if m in answers[k]:
                cls, eff, why = answers[k][m]
                L += [f"**{k}**" + (" (low effort)" if eff == "low" else "") + f", {cls}.", "", f"> {why}", ""]
            else:
                L += [f"**{k}**, no answer.", ""]
    (ag.OUT / "reasons.md").write_text("\n".join(L) + "\n")


def fmt(x):
    return "not defined" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}".replace("-", "−")


def write_md(rep, answers, results):
    reg, today = [], date.today().isoformat()
    src_res, src_rec = str(ag.OUT / "results.csv"), str(ag.OUT)
    L = ["# Agreement between the Virginia crop report text and the monthly NDVI of the 15 targets", "",
         "A language model read all weekly Virginia crop reports released in each month from May to September 2024 and "
         "named the month's crop condition as poor, fair, good or excellent. For each target, the change of that class "
         "from the month before was set against the change of the target's monthly NDVI from the month before, and the "
         "Pearson correlation over June to September measures the agreement.", ""]
    L += ["## The reports read in each month", "", "| month | reports |", "|---|---|"]
    for m in ag.MONTHS:
        r = rep[rep.release_month == m]
        L.append(f"| {m} | " + "; ".join(f"{n}, week ending {w}" for n, w in zip(r.name, r.week_ending)) + " |")
    L += ["", "Weekly Virginia Crop Progress and Condition reports grouped by the month they were released.", ""]
    L += ["## The crop condition each model gave each month", "", "| month | " + " | ".join(ag.MODELS) + " |",
          "|---|" + "---|" * len(ag.MODELS)]
    for m in ag.MONTHS:
        L.append(f"| {m} | " + " | ".join((answers[k][m][0] + (" (low effort)" if answers[k][m][1] == "low" else ""))
                                          if m in answers[k] else "no answer" for k in ag.MODELS) + " |")
    L += ["", "Class each model named after reading the month's reports.", ""]
    piv = results.pivot(index="target", columns="model", values="r")[list(ag.MODELS)]
    L += ["## The correlation of each target", "", "| target | " + " | ".join(ag.MODELS) + " |",
          "|---|" + "---|" * len(ag.MODELS)]
    for t in piv.index:
        cells = [fmt(piv.at[t, k]) for k in ag.MODELS]
        L.append(f"| {t} | " + " | ".join(cells) + " |")
        for k, c in zip(ag.MODELS, cells):
            if c != "not defined":
                reg.append([f"agree_r_{k}_{t}", c, f"Pearson r over June to September 2024 of the change in {k}'s coded crop condition and the change in {t}'s monthly NDVI", src_res, "agree_lib.pearson", today])
    L += ["", "Pearson correlation over the four changes from the month before, June to September 2024, of each model's "
          "coded crop condition (poor 1, fair 2, good 3, excellent 4) and each target's monthly NDVI.", ""]
    L += ["## The summary of each model", "", "| model | median correlation | targets with a positive correlation |",
          "|---|---|---|"]
    for k in ag.MODELS:
        v = piv[k].dropna()
        med = fmt(float(v.median())) if len(v) else "not defined"
        pos = int((v > 0).sum())
        L.append(f"| {k} | {med} | {pos} of {len(v)} |")
        if med != "not defined":
            reg.append([f"agree_median_{k}", med, f"median over the targets of {k}'s correlations", src_res, "median of r", today])
        reg.append([f"agree_pos_{k}", f"{pos}, {len(v)}", f"targets with positive r and targets with a defined r, {k}", src_res, "count", today])
    L += ["", "Median and count over the targets whose correlation is defined.", ""]
    (ag.OUT / "agreement.md").write_text("\n".join(L) + "\n")
    block = [BEGIN] + ["| " + " | ".join(r) + " |" for r in reg] + [END]
    p = ag.HERE / "NUMBERS.md"
    txt = p.read_text() if p.exists() else "| name | value | what it counts | source file | how it is computed | date read |\n|---|---|---|---|---|---|\n"
    if BEGIN in txt:
        txt = txt[:txt.index(BEGIN)] + txt[txt.index(END) + len(END) + 1:]
    p.write_text(txt.rstrip("\n") + "\n" + "\n".join(block) + "\n")


if __name__ == "__main__":
    main()
