"""scm_lib — Yujuan's synthetic control (SCM, Method 1 of her notebook 15) on the notebook 10 monthly band features, with
an LLM-FE feature program in front (plan of 2026-11-18). Runs in /data/wang/junh/envs/satellite.

Her code is run from her notebook file, never edited or retyped:
    data/scripts/scripts/validation/three_methods/15_p21_p24_common_validation_all_heldout.ipynb
    cell 2   only the assignments of BANDS, SD_TOL, WEIGHT_TOL, OPT_FTOL, OPT_MAXITER and the event dates (its paths
             point to her computer and its mkdir would fail here)
    cell 4   the TIFF loader, lookup and cf_map (ten donors counterfactual_XXXX_01 to _10 per target), run on
             data/monthly_long_datasets, the notebook 10 monthly composites
    cell 6   build_multioutcome_matrices, predict_holdout_band
    cell 8   fit_scm_multiple_outcomes (and cv_scm, not used)
Each cell's text is checked against its sha256 before it runs (gate S2).

Her loader reads every TIFF (about 90 seconds), so `--build-panel` runs it once and writes her rows of the 27 cells'
targets and donors for P01 to P10 to her_panel.csv; every check reads that file, and gate S1b compares it with a fresh
run of her loader.

The unit is the case: a target and its ten donors, fitted together by her code (Jun, 2026-11-18). A program is applied
once per case to the training months of the target and its donors, the same program for every case.

What her fit receives (plan item 6): exactly the table the program returns, every numeric column but the identifiers,
as LLM-FE fits its unchanged prediction model on X = modify_features(inputs). Her code is unchanged and refits the
weights on those columns. The values predicted and scored are her bands as her loader read them, untouched, as LLM-FE
leaves y untouched.

Windows (plan departure 1, Jun "yes, both on P10")
    search  fit on P01 to P08, predict P09
    final   fit on P01 to P09, predict P10 (every reported number)
    P06..P09  fit on every month before, predict that month (the earlier search score, kept for its records)

Search score (plan departure 4, Jun "1.yes", 2026-11-18), the score LLM-FE ranks programs by
    p09     one fit per case on P01 to P08, predict P09
    p06p09  one fit per case on P01 to P05, predict P06, P07, P08 and P09 from it, as her Method 1 (cell 18) fits once
            and predicts each of its held-out months
    each target, band of hers and held-out month gives one squared error divided by the variance (ddof 1) of that
    target's band over P01 to P08 (lb_lib.her_nmse with those months); the score is the root of their mean

Scores per cell at P10 (plan departure 2, Jun "both")
    notebook 10  squared error over the target band's variance across the training months (ddof 1), mean over her
                 bands (lb_lib.her_nmse, her notebook 10 held-out metric)
    notebook 15  squared error per band, summarised per sensor and band by her Block 10 (mean, median, sd over sites)

    python scm_lib.py --build-panel                    her loader once, writes her_panel.csv
    python scm_lib.py --check <sensor> <window>        reads a program table as JSON on stdin, writes the result as
                                                       JSON on stdout (the child process LLM-FE's evaluate calls)
    python scm_lib.py --search-score <sensor> <score>  reads the program table of the score's training months as
                                                       JSON on stdin (the child process LLM-FE's evaluate calls),
                                                       writes the search score
    python scm_lib.py --input <sensor> <window>        writes the training rows and their prompt results as JSON
"""
import ast
import contextlib
import hashlib
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NB15 = ROOT / "data/scripts/scripts/validation/three_methods/15_p21_p24_common_validation_all_heldout.ipynb"
MONTHLY_DIR = ROOT / "data/monthly_long_datasets"
LB = ROOT / "notebooks/llm_band_sc"
PANEL_CSV = HERE / "her_panel.csv"
CELL_SHA = {2: "fd35178f0c5a241c8c96017a8dc32e5578c04f9fe56b8b63a5b9ab628e64aed7",
            4: "0abab2dd3765f73cc7854996465b82e5ccf599d5a914511dd8efcdee14149b0d",
            6: "c9f3151c7c2744f925d54cc618247609524ad5ad011cf3f7bdcaccb4e08c7730",
            8: "338ff10b02b918757f396331cc62660fdf8958cd6c6891d925b2bd8961495abc"}
CONSTANTS = ("INTERVENTION_DATE", "CLEAN_PRE_END", "FIRST_POST_MONTH", "BANDS", "SD_TOL", "WEIGHT_TOL", "OPT_FTOL",
             "OPT_MAXITER")
ID_COLUMNS = ["case_id", "site_id", "role", "period_id", "month"]
PERIODS = [f"P{i:02d}" for i in range(1, 11)]
MONTH = {p: pd.Timestamp(2023, 11, 1) + pd.DateOffset(months=i) for i, p in enumerate(PERIODS)}   # P01 = 2023-11
WINDOWS = {"search": (PERIODS[:8], "P09"), "final": (PERIODS[:9], "P10"),
           **{PERIODS[k]: (PERIODS[:k], PERIODS[k]) for k in (5, 6, 7, 8)}}       # folds P06 to P09 of search (b)
SEARCH = {"p09": (PERIODS[:8], ["P09"]),                                       # plan departure 4, Jun "1.yes"
          "p06p09": (PERIODS[:5], ["P06", "P07", "P08", "P09"])}
SCALER_PERIODS = PERIODS[:8]          # the variance of each target band over P01 to P08 scales its search errors

sys.path.insert(0, str(LB))
import lb_lib  # noqa: E402  (her notebook 10 metric, her_nmse)


def her_cells():
    nb = json.load(open(NB15))
    out = {}
    for i, sha in CELL_SHA.items():
        src = "".join(nb["cells"][i]["source"])
        got = hashlib.sha256(src.encode()).hexdigest()
        assert got == sha, f"her notebook 15 cell {i} changed: {got}"
        out[i] = src
    return out


def her_namespace(with_loader=False):
    """Her constants and functions in one namespace, executed from her cells. Her prints go to stderr."""
    cells = her_cells()
    import rasterio  # noqa: F401  (her cell 2 imports it; only the loader uses it)
    ns = dict(np=np, pd=pd, re=re, Path=Path, json=json, warnings=warnings, minimize=minimize, rasterio=rasterio,
              display=lambda *a, **k: print(*a, file=sys.stderr))
    tree = ast.parse(cells[2])
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in CONSTANTS for t in node.targets):
            exec(ast.get_source_segment(cells[2], node), ns)
    assert all(c in ns for c in CONSTANTS), [c for c in CONSTANTS if c not in ns]
    with contextlib.redirect_stdout(sys.stderr):
        if with_loader:
            ns["MONTHLY_DIR"] = MONTHLY_DIR
            exec(cells[4], ns)
        exec(cells[6], ns)
        exec(cells[8], ns)
    ns["stops"] = []
    ns["minimize"] = _minimize_accepting_stop(ns["stops"])
    return ns


def _minimize_accepting_stop(stops):
    """scipy's minimize for her fit_scm_multiple_outcomes (cell 8, which reads `minimize` from this namespace), with one
    change (plan item 10, Jun "so we should use this score", 2026-11-18): when SLSQP stops with exit mode 8, "Positive
    directional derivative for linesearch", it can no longer improve, and her fit uses the weights it stopped at as it
    uses a successful fit. Every other stop stays a failure. Each accepted stop is appended to `stops`."""
    def wrapped(*args, **kwargs):
        r = minimize(*args, **kwargs)
        if not r.success and r.status == 8:
            r.success = True
            stops.append(float(r.fun))
        return r
    return wrapped


HER_BANDS = {"sentinel1": ["VV", "VH", "VV_minus_VH"],
             "sentinel2": ["B2", "B3", "B4", "B8", "B11", "B12", "NDVI", "NDWI"]}


def cells_of(sensor):
    """The target sites of her notebook 10 result for this sensor (27 cells over both sensors)."""
    r = pd.read_csv(LB / "lb_her_nb10_results.csv")
    return sorted(r.loc[r.sensor == sensor, "site_id"])


def donors_of(target):
    """Her cf_map rule of cell 4: counterfactual_<number>_01 to _10, sorted, the first ten."""
    num = target.replace("treatment_", "")
    sites = sorted(s for s in panel().site_id.unique() if s.startswith(f"counterfactual_{num}_"))
    return sites[:10]


def build_panel():
    """Her loader (cell 4) on the notebook 10 composites; her rows of the 27 cells' targets and donors, P01 to P10."""
    ns = her_namespace(with_loader=True)
    fp = ns["feature_panel"]
    sites = set()
    for sensor in HER_BANDS:
        for t in cells_of(sensor):
            sites.add((t, sensor))
            sites.update((d, sensor) for d in ns["cf_map"][t])
    in_cells = np.array([(s, z) in sites for s, z in zip(fp.site_id, fp.sensor)], dtype=bool)
    keep = fp[in_cells & fp.month_date.isin(list(MONTH.values())).to_numpy()]
    keep = keep[["site_id", "sensor", "band", "period_id", "month_date", "y"]].sort_values(
        ["sensor", "site_id", "band", "month_date"]).reset_index(drop=True)
    return keep, ns["cf_map"]


_PANEL = None


def panel():
    global _PANEL
    if _PANEL is None:
        p = pd.read_csv(PANEL_CSV, float_precision="round_trip", parse_dates=["month_date"])
        _PANEL = p
    return _PANEL


def base_lookup():
    p = panel()
    return {(s, z, b, m): y for s, z, b, m, y in zip(p.site_id, p.sensor, p.band, p.month_date, p.y)}


def program_input(sensor, window):
    """What a program sees: per case, the rows of the target and its ten donors in the training months, wide."""
    train, _ = WINDOWS[window]
    p = panel()
    p = p[(p.sensor == sensor) & p.period_id.isin(train)]
    wide = p.pivot(index=["site_id", "period_id", "month_date"], columns="band", values="y").reset_index()
    parts = []
    for t in cells_of(sensor):
        for role, sites in (("target", [t]), ("donor", donors_of(t))):
            w = wide[wide.site_id.isin(sites)].copy()
            w.insert(0, "role", role)
            w.insert(0, "case_id", t)
            parts.append(w)
    out = pd.concat(parts, ignore_index=True)
    out["month"] = out.month_date.dt.strftime("%Y-%m")
    out = out[ID_COLUMNS + HER_BANDS[sensor]]
    out.columns.name = None
    return out.sort_values(["case_id", "role", "site_id", "period_id"], ascending=[True, False, True, True]).reset_index(drop=True)


def prompt_results(sensor, window):
    """One text per training row: the band values of the row's target in the same month, shown alone as LLM-FE shows a
    row's value (plan item 7, Jun "2. yes"), "missing" when the target lacks that month."""
    rows = program_input(sensor, window)
    tgt = rows[rows.role == "target"].set_index(["case_id", "period_id"])
    out = []
    for case, period in zip(rows.case_id, rows.period_id):
        if (case, period) in tgt.index:
            v = tgt.loc[(case, period)]
            out.append(", ".join(f"{b} {v[b]:.4g}" for b in HER_BANDS[sensor]))
        else:
            out.append("missing")
    return out


def new_bands(table, sensor):
    """Numeric columns of a program table that are neither identifiers nor her bands."""
    return [c for c in table.columns if c not in ID_COLUMNS and c not in HER_BANDS[sensor]
            and pd.api.types.is_numeric_dtype(table[c])]


def feature_columns(table):
    """What her fit receives: every numeric column of the program's table except the identifiers, her bands as the
    program returns them, a band the program drops absent. LLM-FE fits its unchanged prediction model on exactly the
    table the program returns, X = modify_features(inputs), with the predicted values y untouched
    (LLMFE/specs/specification_crab.txt, evaluate); plan item 6."""
    return [c for c in table.columns if c not in ID_COLUMNS and pd.api.types.is_numeric_dtype(table[c])]


FEATURE = "feature:"    # her lookup and BANDS name of a column her fit receives, apart from her untouched band values


_NS = None


def _setup(table, sensor, train):
    """Her namespace with her lookup holding her untouched band values (the values predicted and scored, and their
    training means) and, under FEATURE names, the program's columns for the training months. A missing or infinite
    value is left out as her cell 6 leaves out any."""
    global _NS
    if _NS is None:
        _NS = her_namespace()
    ns = _NS
    feats = feature_columns(table)
    if len(table) and not table.period_id.isin(train).all():
        raise ValueError("the program table holds a month outside the training months")
    base = base_lookup()
    lookup = dict(base)
    for c in feats:
        for s, p, v in zip(table.site_id, table.period_id, table[c]):
            lookup[(s, sensor, FEATURE + c, MONTH[p])] = float(v)
    ns["lookup"] = lookup
    return ns, base, feats


def _fit_case(ns, t, sensor, train_months, feats):
    """Her Method 1 fit of one case (cell 18), her code unchanged: ten donors, her matrices built from the program's
    columns on the training months, her SLSQP weights. The training means her prediction subtracts and adds back are
    her bands' own, from her same function run on her untouched bands, as LLM-FE leaves y untouched."""
    donors = donors_of(t)
    if len(donors) < 10:                                       # her cell 18
        return {"reason": f"only {len(donors)} donors"}
    ns["BANDS"] = {**HER_BANDS, sensor: [FEATURE + c for c in feats]}
    res = ns["build_multioutcome_matrices"](t, donors, sensor, train_months)
    if res is None:
        return {"reason": "No usable training matrix"}
    Zi, ZJ, V_diag, _, usable_bands, usable_blocks = res
    before = len(ns["stops"])
    try:
        w = ns["fit_scm_multiple_outcomes"](Zi, ZJ, V_diag)
    except Exception as exc:                                   # her cell 18 records the failure and goes on
        return {"reason": f"failed: {exc}"}
    stop_accepted = len(ns["stops"]) > before
    ns["BANDS"] = dict(HER_BANDS)
    own = ns["build_multioutcome_matrices"](t, donors, sensor, train_months)
    premeans = own[3] if own is not None else {}
    return {"donors": donors, "weights": w, "premeans": premeans, "stop_accepted": stop_accepted,
            "usable_bands": [b[len(FEATURE):] for b in usable_bands], "usable_blocks": usable_blocks}


def search_score(table, sensor, score):
    """The search score of plan departure 4. One fit per case on the score's training months, her prediction of every
    band of hers at every held-out month from that fit, each squared error over the variance (ddof 1) of the target's
    band over P01 to P08, and the root of their mean. A case one of whose sites lacks a band of hers at a held-out month
    is left out at that month for every program (plan decision). -> {"rmse", "n", "entries", "skipped", "unscored",
    "new_bands"}; "skipped" and "unscored" must be empty for a program to get a score."""
    train, held = SEARCH[score]
    train_months = [MONTH[p] for p in train]
    ns, base, feats = _setup(table, sensor, train)
    lacking = {h: set(cells_lacking(sensor, h)) for h in held}
    entries, skipped, stopped = [], [], []
    for t in cells_of(sensor):
        fit = _fit_case(ns, t, sensor, train_months, feats)
        if "reason" in fit:
            skipped.append({"site_id": t, "reason": fit["reason"]}); continue
        if fit["stop_accepted"]:
            stopped.append(t)
        for h in held:
            for band in HER_BANDS[sensor]:
                actual, synthetic = ns["predict_holdout_band"](t, fit["donors"], sensor, band, MONTH[h],
                                                               fit["weights"], fit["premeans"])
                scaler = [base.get((t, sensor, band, MONTH[p]), np.nan) for p in SCALER_PERIODS]
                entries.append({"site_id": t, "period_id": h, "band": band, "actual": float(actual),
                                "synthetic": float(synthetic),
                                "scaler_variance": float(np.nanvar(np.asarray(scaler, float), ddof=1)),
                                "standardized_sq_error": lb_lib.her_nmse(actual, synthetic, scaler),
                                "left_out": t in lacking[h]})
    kept = [e for e in entries if not e["left_out"]]
    unscored = sorted({(e["site_id"], e["period_id"]) for e in kept if not np.isfinite(e["standardized_sq_error"])})
    vals = [e["standardized_sq_error"] for e in kept if np.isfinite(e["standardized_sq_error"])]
    return {"rmse": float(np.sqrt(np.mean(vals))) if vals else float("nan"), "n": len(vals), "entries": entries,
            "skipped": skipped, "unscored": [list(u) for u in unscored], "new_bands": new_bands(table, sensor),
            "features": feats, "stops_accepted": stopped}


def run_check(table, sensor, window, cells=None):
    """Her SCM for every cell of `sensor`, fitted on the columns of `table` (feature_columns), predicting her bands.
    -> {"cells": [...], "skipped": [...], "new_bands": [...], "mean_score": float}. Raises when the table holds a row
    of a month outside the training months. A non-finite value of a column is treated as her cell 6 treats one of her
    bands: that column and month is left out of the case's matching (step 2, all sites finite)."""
    train, heldout = WINDOWS[window]
    train_months, held_month = [MONTH[p] for p in train], MONTH[heldout]
    ns, base, feats = _setup(table, sensor, train)
    done, skipped = [], []
    for t in (cells or cells_of(sensor)):
        fit = _fit_case(ns, t, sensor, train_months, feats)
        if "reason" in fit:
            skipped.append({"site_id": t, "reason": fit["reason"]}); continue
        donors, w, premeans = fit["donors"], fit["weights"], fit["premeans"]
        usable_bands, usable_blocks = fit["usable_bands"], fit["usable_blocks"]
        rows = []
        for band in HER_BANDS[sensor]:
            actual, synthetic = ns["predict_holdout_band"](t, donors, sensor, band, held_month, w, premeans)
            if not (np.isfinite(actual) and np.isfinite(synthetic)):
                continue
            train_vals = [base.get((t, sensor, band, m), np.nan) for m in train_months]
            err = float(actual - synthetic)
            rows.append({"band": band, "actual": float(actual), "synthetic": float(synthetic), "error": err,
                         "squared_error": err ** 2,
                         "training_variance": float(np.nanvar(np.asarray(train_vals, float), ddof=1)),
                         "standardized_sq_error": lb_lib.her_nmse(actual, synthetic, train_vals)})
        std = [r["standardized_sq_error"] for r in rows if np.isfinite(r["standardized_sq_error"])]
        done.append({"site_id": t, "score": float(np.mean(std)) if std else float("nan"), "n_bands": len(std),
                     "weights": [float(x) for x in w], "donors": donors, "stop_accepted": fit["stop_accepted"],
                     "usable_bands": list(usable_bands), "n_blocks": len(usable_blocks), "rows": rows})
    # A case one of whose sites lacks a band of hers at the held-out month is left out of the mean for every program,
    # so every program is scored on the same cells (found 2026-11-18: counterfactual_0006_09 has no P08 composite)
    lacking = set(cells_lacking(sensor, heldout))
    for c in done:
        c["left_out"] = c["site_id"] in lacking
    scores = [c["score"] for c in done if not c["left_out"]]
    return {"cells": done, "skipped": skipped, "new_bands": new_bands(table, sensor), "features": feats,
            "left_out": sorted(lacking),
            "mean_score": float(np.mean(scores)) if scores else float("nan")}


def cells_lacking(sensor, heldout):
    """Target cells one of whose sites (target or donor) lacks a value of one of her bands at the held-out month."""
    lookup = base_lookup()
    m = MONTH[heldout]
    return [t for t in cells_of(sensor)
            if any(not np.isfinite(lookup.get((site, sensor, b, m), np.nan))
                   for site in [t] + donors_of(t) for b in HER_BANDS[sensor])]


def table_json(table):
    """A table as JSON that reads back bit for bit: Python's float repr, NaN and Infinity kept as tokens. pandas'
    to_json rounds to 15 digits, and her SLSQP weights move by about 1e-9 on that rounding (gate P1)."""
    d = table.to_dict(orient="split")
    d["data"] = [[(float(v) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, (np.integer,)) else v))
                  for v in row] for row in d["data"]]
    return json.dumps({"columns": list(d["columns"]), "data": d["data"]})


def read_table(text):
    """A program table from the pipe: every column but the identifiers read as numbers where it can be."""
    d = json.loads(text)
    table = pd.DataFrame(d["data"], columns=d["columns"])
    for c in table.columns:
        if c in ID_COLUMNS:
            continue
        conv = pd.to_numeric(table[c], errors="coerce")
        if conv.notna().sum() == table[c].notna().sum():       # a numeric column, possibly with missing values
            table[c] = conv.astype(float)
    return table


def main(argv):
    if argv == ["--build-panel"]:
        keep, _ = build_panel()
        keep.to_csv(PANEL_CSV, index=False, float_format="%.17g", date_format="%Y-%m-%d")
        print(f"her_panel.csv: {len(keep)} rows, {keep.site_id.nunique()} sites")
        return
    if len(argv) == 3 and argv[0] == "--check":
        sensor, window = argv[1], argv[2]
        json.dump(run_check(read_table(sys.stdin.read()), sensor, window), sys.stdout)
        return
    if len(argv) == 3 and argv[0] == "--search-score":
        # LLM-FE's evaluate: the program table of the score's training months; a program that makes her code skip a
        # case, or leaves an entry without a score, gets no score (plan decisions)
        sensor, score = argv[1], argv[2]
        r = search_score(read_table(sys.stdin.read()), sensor, score)
        if r["skipped"]:
            raise ValueError(f"her code skipped cells: {r['skipped']}")
        if r["unscored"]:
            raise ValueError(f"no score for {r['unscored']}")
        json.dump({"rmse": r["rmse"], "n": r["n"], "new_bands": r["new_bands"], "stops_accepted": r["stops_accepted"]},
                  sys.stdout)
        return
    if len(argv) == 3 and argv[0] == "--input":
        sensor, window = argv[1], argv[2]
        json.dump({"table": json.loads(table_json(program_input(sensor, window))),
                   "results": prompt_results(sensor, window)}, sys.stdout)
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
