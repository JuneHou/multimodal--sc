"""Agreement between the Virginia Agricultural News text and the monthly NDVI of the 15 Helene targets.

A language model reads all weekly Virginia crop reports released in one month, in the order of the weeks they cover,
and names the month's crop condition in four classes defined by the USDA standard (poor, fair, good, excellent). For
each target and each month from June to September 2024, the change of the coded class from the month before is set
against the change of the target's monthly NDVI from the month before, and the Pearson correlation over the four
changes measures the agreement. Methods: El Kenawy et al. 2026 (egusphere-2026-3003) sections 2.1 and 2.3, Bundy et
al. 2026 (Crop Science 66, e70323) sections 3.1, 3.2 and 4. Plan of 2026-11-14.
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SAT = HERE.parents[1]
NARRATIVE = HERE / "tables" / "narrative.csv"
SITES = HERE / "sites.csv"
NDVI_FILE = SAT / "HLS" / "treatment" / "monthly" / "treatment_site_month_2yr.csv"
OUT = HERE / "agreement"

sys.path.insert(0, str(SAT / "notebooks" / "prompt_real"))
import pr_lib  # noqa: E402

MODELS = pr_lib.MODELS
EFFORTS = pr_lib.EFFORTS
MONTHS = ["2024-05", "2024-06", "2024-07", "2024-08", "2024-09"]
CHANGES = MONTHS[1:]                                     # each month against the month before
CODES = {"poor": 1, "fair": 2, "good": 3, "excellent": 4}

# the text Jun approved on 2026-11-14 ("Yes, use this text"), with the reason field Jun added the same day ("let's add
# the reason part and rerun. replace previous resuts"); placeholders <month>, <date>, <text>
HEAD = ("These are the weekly Virginia crop progress and condition reports released in {month} 2024, in the order of "
        "the weeks they cover.")
WEEK = "Week ending {date}: {text}"
TAIL = """The crop condition classes are defined as follows.
excellent: yield prospects are above normal. Crops are experiencing little or no stress. Disease, insect damage and weed pressures are insignificant.
good: yield prospects are normal. Moisture levels are adequate, and disease, insect damage and weed pressures are minor.
fair: less-than-normal crop condition. Yield loss is a possibility, but the extent is unknown.
poor: heavy to extreme degree of loss to yield potential, up to complete or near crop failure, which can be caused by excess soil moisture, drought, disease and so forth.

Answer with one JSON object with two fields.
crop_condition: the condition of Virginia's crops over this month as these reports describe it, one of poor, fair, good, excellent
reason: why the reports of this month fit this class"""


def ordinal(n):
    n = int(n)
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def reports():
    """The weekly reports released from May to September 2024, with the month of release, in week order."""
    n = pd.read_csv(NARRATIVE, dtype={"issue": int})
    n["release_month"] = n.released.map(lambda d: datetime.strptime(d, "%B %d, %Y").strftime("%Y-%m"))
    n = n[n.release_month.isin(MONTHS)].sort_values("week_ending").reset_index(drop=True)
    n["name"] = n.issue.map(lambda i: f"the {ordinal(i)} weekly report of 2024")
    return n


def prompt(month, rep=None):
    rep = reports() if rep is None else rep
    r = rep[rep.release_month == month]
    name = datetime.strptime(month, "%Y-%m").strftime("%B")
    weeks = "\n".join(WEEK.format(date=w, text=t) for w, t in zip(r.week_ending, r.agricultural_news))
    return HEAD.format(month=name) + "\n\n" + weeks + "\n\n" + TAIL


def prompts():
    rep = reports()
    return [{"prompt_id": f"agree_{m}", "month": m, "weeks": rep[rep.release_month == m].week_ending.tolist(),
             "prompt": prompt(m, rep)} for m in MONTHS]


OBJ = re.compile(r"\{[^{}]*\}")


def parse_answer(content):
    """(class, reason) of the last JSON object in the reply whose crop_condition, stripped and compared without case,
    is one of the four classes and whose reason is a text that is not empty; (None, None) when there is none."""
    found = (None, None)
    for m in OBJ.finditer(content or ""):
        try:
            o = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if not isinstance(o, dict):
            continue
        v, why = o.get("crop_condition"), o.get("reason")
        if isinstance(v, str) and v.strip().lower() in CODES and isinstance(why, str) and why.strip():
            found = (v.strip().lower(), why.strip())
    return found


def parse(content):
    """The class of the valid answer of the reply, None when there is none."""
    return parse_answer(content)[0]


def targets():
    s = pd.read_csv(SITES, dtype=str)
    return s[s.role == "target"].site_id.tolist()


def ndvi():
    """Monthly ndvi of the 15 targets, May to September 2024: rows targets, columns months."""
    m = pd.read_csv(NDVI_FILE, usecols=["site_id", "period", "ndvi"])
    m = m[m.site_id.isin(targets()) & m.period.str[:7].isin(MONTHS)]
    return m.assign(month=m.period.str[:7]).pivot(index="site_id", columns="month", values="ndvi")[MONTHS]


def record_path(model, effort):
    return OUT / f"{model.replace(':', '_').replace('/', '_')}_{effort}.jsonl"


def chosen(model):
    """{month: (class, effort, reason)} for one model: the default record's answer, else the low record's answer; a
    reply cut at 30 minutes counts as no answer (pr_lib.is_cut)."""
    d = pr_lib.last_records(record_path(model, "default"))
    lo = pr_lib.last_records(record_path(model, "low"))
    out = {}
    for m in MONTHS:
        pid = f"agree_{m}"
        for r, eff in ((d.get(pid), "default"), (lo.get(pid), "low")):
            if r and not pr_lib.is_cut(r) and r.get("answer"):
                out[m] = (r["answer"], eff, r.get("reason"))
                break
    return out


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])
