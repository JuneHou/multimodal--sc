"""hls_lib -- LLM-FE in front of Yujuan's HLS SCM on the HLS monthly NDVI of the 15 Helene targets of the prompt
experiment (plan of 2026-11-19). Runs in /data/wang/junh/envs/satellite; her augsynth SCM call runs through hls_fit.R in
/data/wang/junh/envs/rsynth. Her own rows are read from her provided tables, never run here (Jun 2026-11-19).

Her code and data: Satellite/notebooks/HLS/02_ascm_hls_2y.R (fit_unit: the site's own monthly grid, the donors the
design assigned it that are complete on that grid, augsynth with progfunc "none"), Satellite/HLS/panels/ (her monthly
panel, grids and donors).
Her SCM call stays as she wrote it; a program changes only the series it matches (Jun 2026-11-19: "no predictor change
LLm-FE is feature improvemnent"). What is predicted and scored is the observed NDVI, which no program touches: the
weights her call fits are applied to the donors' observed NDVI of the held-out months, the prediction of her SCM.

    python hls_lib.py --input <a|b|final|effect>   program input and prompt results, JSON
    python hls_lib.py --search-score <a|b>      stdin: a program table; stdout: {"rmse": ...}
    python hls_lib.py --predict <final|effect>  stdin: a program table; stdout: the predictions of the window's
                                                held-out months (final: July to September 2024; effect: her post months)

Donor selection (plan of 2026-11-20): the same three commands with -pool (--input-pool, --search-score-pool,
--predict-pool) give the program the target and every candidate (her controls complete on the target's grid, role
"candidate"), choose the ten candidates closest to the target on the program's columns over the fit months
(select_donors), and fit her SCM call on the target and those ten.
"""
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SAT = HERE.parents[2]
PANELS = SAT / "HLS" / "panels"
PROMPTS = SAT / "notebooks" / "prompt_real" / "prompts.jsonl"
MONTHLY = SAT / "HLS" / "treatment" / "monthly" / "treatment_site_month_2yr.csv"
RSCRIPT = "/data/wang/junh/envs/rsynth/bin/Rscript"
FIT_R = HERE / "hls_fit.R"
ID_COLUMNS = ["case_id", "site_id", "role", "month"]
HELD = ["2024-07-01", "2024-08-01", "2024-09-01"]
# window -> (first held-out month, held-out months): final = table 2; effect = her own window, every post month of her
# grid (table 1); searches as on the Sentinel data
WINDOWS = {"final": ("2024-07-01", HELD),
           "effect": ("2024-10-01", None),
           "a": ("2024-06-01", ["2024-06-01"]),
           "b": ("2024-03-01", ["2024-03-01", "2024-04-01", "2024-05-01", "2024-06-01"])}
SCALER_END = WINDOWS["a"][0]          # the search score scales by the site's NDVI variance over search (a) training months


def targets():
    return sorted({json.loads(l)["site"] for l in open(PROMPTS)})


_P = {}


def panel():
    """Her monthly panel (treated and donors), her per-site grids and her donor assignment."""
    if not _P:
        nd = pd.read_csv(PANELS / "conus_random10_monthly_ndvi.csv", dtype={"site": str})
        _P["ndvi"] = {(s, d): v for s, d, v in zip(nd.site, nd.date, nd.ndvi)}
        g = pd.read_csv(PANELS / "site_periods_monthly.csv", dtype={"site": str})
        _P["grid"] = {s: sorted(x.date) for s, x in g.groupby("site")}
        dn = pd.read_csv(PANELS / "site_donors_monthly.csv", dtype={"site": str, "donor": str})
        _P["donors"] = {s: sorted(x.donor) for s, x in dn.groupby("site")}
        _P["controls"] = sorted(nd[nd.candidate == 0].site.unique())
    return _P


def months(target, window):
    """(training months, held-out months) of a target on her grid, as her fit_unit takes the site's own periods."""
    first, held = WINDOWS[window]
    grid = panel()["grid"][target]
    train = [d for d in grid if d < first]
    held = [d for d in grid if d >= first] if held is None else [d for d in held if d in grid]
    return train, held


def donors_of(target):
    """Her fit_unit: the donors assigned to the site, complete on its grid (her builder writes only those)."""
    p = panel()
    pool = [d for d in p["donors"][target] if d != target]
    grid = p["grid"][target]
    pool = [d for d in pool if all(np.isfinite(p["ndvi"].get((d, m), np.nan)) for m in grid)]
    if len(pool) < 3:
        raise ValueError(f"donor pool too small for {target}")
    return pool


N_DONORS = 10                         # her design, conus_random10_matched_pairs.csv: ten per target


def pool_of(target):
    """The candidates of a target: her controls complete on the target's grid (her fit_unit rule)."""
    p = panel()
    if ("pool", target) not in _P:
        grid = p["grid"][target]
        _P[("pool", target)] = [c for c in p["controls"]
                                if all(np.isfinite(p["ndvi"].get((c, m), np.nan)) for m in grid)]
    return _P[("pool", target)]


def program_input(window, pool=False):
    """What a program sees: per case, the target and its donors (pool: every candidate) on the window's training
    months, NDVI only."""
    p, rows = panel(), []
    for t in targets():
        train, _ = months(t, window)
        others = ("candidate", pool_of(t)) if pool else ("donor", donors_of(t))
        for role, sites in (("target", [t]), others):
            for s in sites:
                for m in train:
                    rows.append({"case_id": t, "site_id": s, "role": role, "month": m[:7], "ndvi": p["ndvi"][(s, m)]})
    return pd.DataFrame(rows, columns=ID_COLUMNS + ["ndvi"])


def prompt_results(window, pool=False):
    """One text per row: the NDVI of the row's target in the same month, as LLM-FE shows a row's value."""
    p, out = panel(), []
    for c, m in zip(*[program_input(window, pool)[k] for k in ("case_id", "month")]):
        out.append(f"NDVI {p['ndvi'][(c, m + '-01')]:.4g}")
    return out


def feature_columns(table):
    return [c for c in table.columns if c not in ID_COLUMNS and pd.api.types.is_numeric_dtype(table[c])]


def _call_r(frame, *flags):
    proc = subprocess.run([RSCRIPT, str(FIT_R), *flags], input=frame.to_csv(index=False),
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"hls_fit.R failed: {proc.stderr.strip()[-2000:]}")
    return pd.read_csv(io.StringIO(proc.stdout), dtype={"target": str})


def select_donors(table, window, k=N_DONORS):
    """Plan departure 1 (Jun "1 is good", 2026-11-20): in each case every numeric column of the program is standardized
    by the mean and SD (ddof 1) of the candidates' values over the window's fit months and kept as its own column; a
    candidate's distance is the root of the mean, over all columns and fit months, of the squared standardized difference
    to the target (the scaling of augsynth's "concat"); cells without a value are skipped; the k closest candidates (ties
    by site id) are the donors. -> {target: [donor, ...]}"""
    feats = feature_columns(table)
    out = {}
    for t in targets():
        train, _ = months(t, window)
        tm = [m[:7] for m in train]
        case = table[(table.case_id == t) & table.month.isin(tm)]
        cand = case[case.role != "target"]
        sites = sorted(cand.site_id.unique())
        wide = cand.set_index(["site_id", "month"])[feats].astype(float).unstack("month")
        tgt = case[case.role == "target"].set_index("month")[feats].astype(float).reindex(tm)
        sq, cnt = np.zeros(len(sites)), np.zeros(len(sites))
        for c in feats:
            mat = wide[c].reindex(index=sites, columns=tm).to_numpy()
            fin = mat[np.isfinite(mat)]
            sd = np.std(fin, ddof=1) if fin.size > 1 else np.nan
            if not np.isfinite(sd) or sd == 0:
                continue
            d = ((mat - tgt[c].to_numpy()[None, :]) / sd) ** 2
            ok = np.isfinite(d)
            sq += np.where(ok, d, 0.0).sum(axis=1)
            cnt += ok.sum(axis=1)
        dist = np.where(cnt > 0, np.sqrt(sq / np.maximum(cnt, 1)), np.inf)
        order = sorted(range(len(sites)), key=lambda i: (dist[i], sites[i]))
        out[t] = [sites[i] for i in order[:k]]
    return out


def fit(table, window, check=False, donors=None):
    """Her SCM on the program's series. -> {target: {"weights": {donor: w}, "pred": {month: value},
    "augsynth_pred": {month: value} (check=True, one series only)}}. A program table must hold every row it was given."""
    p = panel()
    feats = feature_columns(table)
    if not feats:
        raise ValueError("the program returned no numeric column")
    rows = []
    for t in targets():
        train, held = months(t, window)
        units = [t] + (donors[t] if donors else donors_of(t))
        cases = table[table.case_id == t]
        for u in units:
            sub = cases[cases.site_id == u].set_index("month")
            for k, m in enumerate(train + held, start=1):
                r = {"target": t, "site": u, "period": k, "treated": int(u == t), "held": int(m in held)}
                for j, c in enumerate(feats, start=1):
                    r[f"s{j}"] = float(sub.at[m[:7], c]) if m in train else 0.0     # held-out rows: no program sees them
                rows.append(r)
    out = _call_r(pd.DataFrame(rows), *(["--check-series"] if check else []))
    res = {}
    for t in targets():
        train, held = months(t, window)
        w = out[(out.target == t) & (out.kind == "weight")]
        weights = dict(zip(w.site.astype(str), w.weight.astype(float)))
        pred = {m: float(sum(weights[u] * p["ndvi"][(u, m)] for u in weights)) for m in held}
        ap = out[(out.target == t) & (out.kind == "prediction")]
        aug = {held[int(k) - len(train) - 1]: float(v) for k, v in zip(ap.site, ap.weight)} if len(ap) else {}
        res[t] = {"weights": weights, "pred": pred, "augsynth_pred": aug}
    return res


def search_score(table, score, pool=False):
    """As on the Sentinel data (plan decision "search score"): minus the root of the mean, over the targets and the
    held-out months of the search, of the squared error over the variance (ddof 1) of that target's NDVI over the
    search (a) training months."""
    p = panel()
    fitted = fit(table, score, donors=select_donors(table, score) if pool else None)
    errs = []
    for t, r in fitted.items():
        scaler = [p["ndvi"][(t, m)] for m in panel()["grid"][t] if m < SCALER_END]
        var = float(np.var(scaler, ddof=1))
        for m, v in r["pred"].items():
            errs.append((p["ndvi"][(t, m)] - v) ** 2 / var)
    if not errs or not np.all(np.isfinite(errs)):
        raise ValueError("no finite score")
    return {"rmse": float(np.sqrt(np.mean(errs))), "n": len(errs)}


def read_table(text):
    d = json.loads(text)
    t = pd.DataFrame(d["data"], columns=d["columns"])
    for c in t.columns:
        if c not in ID_COLUMNS:
            conv = pd.to_numeric(t[c], errors="coerce")
            if conv.notna().sum() == t[c].notna().sum():
                t[c] = conv.astype(float)
    return t


def main(argv):
    pool = len(argv) == 2 and argv[0].endswith("-pool")
    flag = argv[0][:-5] if pool else (argv[0] if argv else "")
    if len(argv) == 2 and flag == "--input":
        t = program_input(argv[1], pool)
        d = t.to_dict(orient="split")
        json.dump({"table": {"columns": list(d["columns"]), "data": d["data"]},
                   "results": prompt_results(argv[1], pool)}, sys.stdout)
        return
    if len(argv) == 2 and flag == "--search-score":
        json.dump(search_score(read_table(sys.stdin.read()), argv[1], pool), sys.stdout)
        return
    if len(argv) == 2 and flag == "--predict" and argv[1] in ("final", "effect"):
        table = read_table(sys.stdin.read())
        f = fit(table, argv[1], donors=select_donors(table, argv[1]) if pool else None)
        json.dump({t: r["pred"] for t, r in f.items()}, sys.stdout)
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
