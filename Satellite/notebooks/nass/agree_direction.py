"""Direction agreement per month between each model's crop condition level and each target's monthly NDVI.

For each model, target and month from June to September 2024, the change of the model's crop condition level from the
month before is put in a class (up above 0, none at 0, down below 0), and the change of the target's monthly NDVI from
the month before in a class with a band for no movement (up above tau, none within plus or minus tau, down below
minus tau). tau is the sample standard deviation of the 60 NDVI changes of the 15 targets in June, July, August and
September 2024 (Jun "0.022", 2026-11-17). A target agrees with a model in a month when the two classes are the same.

Reads agreement/monthly.csv. Writes agreement/direction.csv (one row per model, target and month),
agreement/direction_counts.csv (one row per model and month) and the registry rows between the direction markers of
NUMBERS.md. No model is called.
"""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MONTHLY = HERE / "agreement" / "monthly.csv"
OUT = HERE / "agreement" / "direction.csv"
COUNTS = HERE / "agreement" / "direction_counts.csv"
REGISTRY = HERE / "NUMBERS.md"
BEGIN, END = "<!-- direction rows begin -->", "<!-- direction rows end -->"
MONTHS = ["2024-06", "2024-07", "2024-08", "2024-09"]
MODELS = ["gpt-oss-120b", "GLM-5.3", "DeepSeek-V4.1-Flash-thinking-low"]


def level_class(x):
    return "up" if x > 0 else ("down" if x < 0 else "none")


def ndvi_class(y, tau):
    return "up" if y > tau else ("down" if y < -tau else "none")


def build():
    m = pd.read_csv(MONTHLY)
    m = m[m.month.isin(MONTHS)].copy()
    ndvi = m[m.model == MODELS[0]][["target", "month", "change_ndvi"]]
    for mo in MODELS[1:]:
        other = m[m.model == mo][["target", "month", "change_ndvi"]]
        assert np.allclose(ndvi.sort_values(["target", "month"]).change_ndvi.values,
                           other.sort_values(["target", "month"]).change_ndvi.values), "NDVI differs between models"
    assert len(ndvi) == 60 and ndvi.change_ndvi.notna().all()
    tau = float(ndvi.change_ndvi.std(ddof=1))
    m["level_class"] = m.change_code.map(level_class)
    m["ndvi_class"] = m.change_ndvi.map(lambda y: ndvi_class(y, tau))
    m["agree"] = m.level_class == m.ndvi_class
    rows = []
    for (mo, month), d in m.groupby(["model", "month"]):
        assert d.level_class.nunique() == 1 and len(d) == 15
        rows.append({"model": mo, "month": month, "level_class": d.level_class.iloc[0],
                     "agree": int(d.agree.sum()), "disagree": int((~d.agree).sum()),
                     "agree_targets": " ".join(sorted(d[d.agree].target))})
    counts = pd.DataFrame(rows)
    assert ((counts.agree + counts.disagree) == 15).all()
    return m, counts, tau, ndvi


def registry(m, counts, tau, ndvi):
    today = date.today().isoformat()
    src = str(MONTHLY)
    out = [BEGIN,
           f"| dir_tau | {tau:.3f} | tau, sample standard deviation of the 60 NDVI changes of the 15 targets, June to September 2024 | {src} | std(change_ndvi, ddof=1) over 2024-06..2024-09, three decimals | {today} |",
           f"| dir_n_changes | 60 | NDVI changes of the 15 targets in June, July, August and September 2024 | {src} | rows of change_ndvi over 2024-06..2024-09 | {today} |"]
    nc = ndvi.assign(c=ndvi.change_ndvi.map(lambda y: ndvi_class(y, tau)))
    out.append(f"| dir_ndvi_none_all | {int((nc.c == 'none').sum())} | NDVI changes within plus or minus tau, of 60 | {src} | count of ndvi_class none | {today} |")
    for month, d in nc.groupby("month"):
        for c in ["up", "none", "down"]:
            out.append(f"| dir_ndvi_{c}_{month} | {int((d.c == c).sum())} | targets whose NDVI class is {c} in {month}, of 15 | {src} | count of ndvi_class | {today} |")
    for _, r in counts.iterrows():
        out.append(f"| dir_agree_{r.model}_{r.month} | {r.agree} | targets that agree with {r.model} in {r.month}, level class {r.level_class}, of 15 | {src} | count of level_class equal to ndvi_class | {today} |")
        out.append(f"| dir_disagree_{r.model}_{r.month} | {r.disagree} | targets that disagree with {r.model} in {r.month}, of 15 | {src} | 15 minus agree | {today} |")
    for mo, d in counts.groupby("model"):
        out.append(f"| dir_agree_total_{mo} | {int(d.agree.sum())} | target months that agree with {mo}, of 60 | {src} | sum of agree over the four months | {today} |")
    out.append(END)
    text = REGISTRY.read_text()
    block = "\n".join(out) + "\n"
    if BEGIN in text:
        a, b = text.index(BEGIN), text.index(END) + len(END) + 1
        text = text[:a] + block + text[b:]
    else:
        text = text.rstrip("\n") + "\n" + block
    REGISTRY.write_text(text)


def main():
    m, counts, tau, ndvi = build()
    m[["model", "target", "month", "change_code", "level_class", "change_ndvi", "ndvi_class", "agree"]].to_csv(OUT, index=False)
    counts.to_csv(COUNTS, index=False)
    registry(m, counts, tau, ndvi)
    print(f"tau {tau:.6f}")
    print(counts.to_string(index=False))
    print(counts.groupby("model").agree.sum().to_string())


if __name__ == "__main__":
    main()
