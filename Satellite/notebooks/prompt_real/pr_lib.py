"""Step 2: language models asked by prompt alone for the counterfactual of Hurricane Helene on the collaborator's real
monthly NDVI (Satellite/HLS), without and with donors (plan ~/.claude/plans/use-nature-skills-analyze-wiggly-coral.md,
step 2 section, 2026-11-09).

Every prompt is the step 1 prompt (prompt_only/pc_lib.py HEAD, DONOR_LINE, ASK) word for word with only the three agreed
changes, calendar dates, NDVI and Hurricane Helene (Jun "the simulation prompt should ONLY ONLY ONLY CHANGE THREE THREE
THREE agreed add in", 2026-11-09). The donor count is the data. No prompt holds code or names a method.
"""
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent                        # notebooks/prompt_real
SAT = HERE.parents[1]                                          # Satellite
HLS = SAT / "HLS"
sys.path.insert(0, str(HERE.parent / "scm_simulation" / "prompt_only"))
import pc_lib                                                  # noqa: E402  step 1: wording, fmt, last_records

TREAT = HLS / "treatment" / "monthly" / "treatment_site_month_2yr.csv"
CTRL = HLS / "conus_random10" / "monthly" / "conus_random10_site_month_2yr.csv"
PAIRS = HLS / "conus_random10" / "conus_random10_matched_pairs.csv"
SITES = HLS / "treatment" / "treatment_sites.csv"
PATCH_KM = 3.84                                                # patch_side_m 3840, treatment_daily_2yr_config.json
EVENT = "2024-09-27"                                           # composite_config_monthly.json "event"

RUNS = ("disaster", "held_out")
METHODS = pc_lib.METHODS                                       # ("without_donors", "with_donors")
MODELS = pc_lib.MODELS
EFFORTS = pc_lib.EFFORTS
PROMPTS = HERE / "prompts.jsonl"
RESULTS = HERE / "results"
TARGETS = ("T0001", "T0029", "T0035", "T0044", "T0047", "T0048", "T0053", "T0056", "T0057", "T0058", "T0061",
           "T0072", "T0074", "T0075", "T0080")                 # plan decision "targets", checked by G1
fmt = pc_lib.fmt                                               # three decimals
last_records = pc_lib.last_records


def months():
    """(all, pre, post) month labels YYYY-MM of the treatment file: 25, 13 and 12 months."""
    t = pd.read_csv(TREAT)
    per = t[["period", "phase"]].drop_duplicates().sort_values("period")
    allm = [p[:7] for p in per.period]
    pre = [p[:7] for p, ph in zip(per.period, per.phase) if ph == "pre"]
    post = [p[:7] for p, ph in zip(per.period, per.phase) if ph == "post"]
    assert (len(allm), len(pre), len(post)) == (25, 13, 12) and pre + post == allm
    return allm, pre, post


ALL, PRE, POST = months()
WINDOWS = {                                                    # target months shown, months asked, donor months shown
    "disaster": (PRE, POST, ALL),
    "held_out": (PRE[:-3], PRE[-3:], PRE),                     # Jun "Held-out months": the last 3 before the hurricane
}


def series(path, site_col="site_id"):
    """{site: {YYYY-MM: ndvi}} of a monthly file, treatment months only (the controls' 2024-09-27 period is dropped)."""
    d = pd.read_csv(path)
    d = d[d.period.str[:10].isin([m + "-01" for m in ALL])]
    out = {}
    for s, g in d.groupby(site_col):
        out[s] = {p[:7]: float(v) for p, v in zip(g.period, g.ndvi)}
    return out


def _km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def groups():
    """Treatment sites linked when two centres lie less than one patch width apart (single linkage)."""
    s = pd.read_csv(SITES).sort_values("site_id").reset_index(drop=True)
    xy = list(zip(s.latitude, s.longitude))
    lab = list(range(len(s)))

    def root(i):
        while lab[i] != i:
            i = lab[i]
        return i
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            if _km(xy[i], xy[j]) < PATCH_KM:
                lab[root(i)] = root(j)
    out = {}
    for i in range(len(s)):
        out.setdefault(root(i), []).append(s.site_id[i])
    return sorted(sorted(g) for g in out.values())


def picks():
    """The lowest site number of each group (Jun "One per group, 15", 2026-11-09)."""
    return tuple(sorted(g[0] for g in groups()))


def donors(site, run, ctrl):
    """Control ids of a target in selection_order with a value in every donor month of the run (Jun "WHAT EVER
    AVAILABLE NUMBER", 2026-11-09)."""
    p = pd.read_csv(PAIRS)
    p = p[p.treatment_id == site].sort_values("selection_order")
    need = WINDOWS[run][2]
    return [c for c in p.control_id if all(m in ctrl.get(c, {}) for m in need)]


def wording(run, n_donors=None):
    """(head, donor_line, ask) of a run: the step 1 texts with only the three agreed changes (plan, Prompt texts)."""
    shown, asked, _ = WINDOWS[run]
    head = pc_lib.HEAD
    for a, b in (("a vegetation index time series", "a vegetation index (NDVI) time series"),
                 ("periods 1 to 40", f"periods {shown[0]} to {shown[-1]}"),
                 ("There is a natural disaster.", "There is a natural disaster, Hurricane Helene."),
                 ("It hits the target at period 41.", f"It hits the target at {EVENT}.")):
        assert head.count(a) == 1
        head = head.replace(a, b)
    line = None
    if n_donors is not None:
        assert pc_lib.DONOR_LINE.count("We also have 29 control sites") == 1
        line = pc_lib.DONOR_LINE.replace("We also have 29 control sites", f"We also have {n_donors} control sites")
    ask = pc_lib.ASK
    for a, b in (("for each period from 41 to 60", f"for each period from {asked[0]} to {asked[-1]}"),
                 ("counterfactual: 41 <value>, 42 <value>, ..., 60 <value>",
                  f"counterfactual: {asked[0]} <value>, {asked[1]} <value>, ..., {asked[-1]} <value>")):
        assert ask.count(a) == 1
        ask = ask.replace(a, b)
    return head, line, ask


def prompt(run, method, site, treat, ctrl):
    """(prompt text, donor ids) of one case; the layout is step 1's (pc_lib.prompt)."""
    shown, asked, dmonths = WINDOWS[run]
    y = treat[site]
    target = "period,target\n" + "".join(f"{m},{fmt(y[m])}\n" for m in shown if m in y)   # T0061 skips 2024-01
    if method == "without_donors":
        head, _, ask = wording(run)
        return head + "\n" + target + "\n" + ask, []
    ds = donors(site, run, ctrl)
    names = [f"donor_{i + 1:02d}" for i in range(len(ds))]
    head, line, ask = wording(run, len(ds))
    table = ("period," + ",".join(names) + "\n"
             + "".join(f"{m}," + ",".join(fmt(ctrl[c][m]) for c in ds) + "\n" for m in dmonths))
    return head + line + "\nTarget:\n" + target + "\nDonors:\n" + table + "\n" + ask, ds


def prompt_id(run, method, site):
    return f"{run}_{method}_{site}"


NUM = pc_lib.NUM


def parse(content, asked):
    """{YYYY-MM: v} of a reply, or None: step 1's rule (pc_lib.parse) with month labels. The last line that, with every
    `*` and backtick removed and spaces stripped, starts with "counterfactual:" in any case, holding exactly the asked
    months, each once, each followed by one number."""
    lines = [re.sub(r"[*`]", "", l).strip() for l in (content or "").splitlines()]
    cands = [l for l in lines if l.lower().startswith("counterfactual:")]
    if not cands:
        return None
    out = {}
    for part in cands[-1][len("counterfactual:"):].split(","):
        m = re.fullmatch(rf"(\d{{4}}-\d{{2}})\s+({NUM})", part.strip())
        if not m or m.group(1) in out:
            return None
        out[m.group(1)] = float(m.group(2))
    if sorted(out) != sorted(asked):
        return None
    return {m: out[m] for m in asked}


def position(m):
    """Calendar month index, 2023-09 = 0."""
    y, mo = int(m[:4]), int(m[5:7])
    return (y - 2023) * 12 + mo - 9


def rules(run, site, treat, ctrl, ds):
    """The four rules of step 1 over the asked months, from the target's shown months at their calendar positions and,
    with donors, the donor mean (Jun "Keep the four", 2026-11-09)."""
    shown, asked, _ = WINDOWS[run]
    y = treat[site]
    ms = [m for m in shown if m in y]
    v = np.array([y[m] for m in ms])
    slope, icpt = np.polyfit([position(m) for m in ms], v, 1)
    out = {"pre_mean": {m: float(v.mean()) for m in asked},
           "last_value": {m: float(y[ms[-1]]) for m in asked},
           "linear_trend": {m: float(icpt + slope * position(m)) for m in asked}}
    if ds:
        dm = {m: float(np.mean([ctrl[c][m] for c in ds])) for m in WINDOWS[run][2]}
        shift = v.mean() - np.mean([dm[m] for m in ms])
        out["did_donor_mean"] = {m: dm[m] + shift for m in asked}
    return out


def effect(run, site, treat, cf):
    """Mean over the asked months of the target's observed NDVI minus the counterfactual (step 1's ATT formula)."""
    asked = WINDOWS[run][1]
    return float(np.mean([treat[site][m] - cf[m] for m in asked]))


def record_path(run, method, model, effort):
    safe = model.replace(":", "_").replace("/", "_")
    return HERE / run / method / f"{safe}_{effort}.jsonl"


def is_cut(r):
    """A reply the ARC server closed at 30 minutes: no call error, no reply text, no finish reason, 1,800 s or more
    (memory note project-arc-stream-30min-cut). Plan decision: counted as no answer, never rerun at low effort."""
    return (r is not None and not r.get("error") and not r.get("content")
            and (r.get("usage") or {}).get("finish_reason") is None and (r.get("seconds") or 0) >= 1800)


def chosen(run, method, site, model):
    """(record, effort) scored for one case: the default record with a valid answer, else the low one when the default
    reply was not cut, else (None, None)."""
    pid = prompt_id(run, method, site)
    d = last_records(record_path(run, method, model, "default")).get(pid)
    if d and d.get("ok"):
        return d, "default"
    if is_cut(d):
        return None, None
    r = last_records(record_path(run, method, model, "low")).get(pid)
    if r and r.get("ok"):
        return r, "low"
    return None, None
