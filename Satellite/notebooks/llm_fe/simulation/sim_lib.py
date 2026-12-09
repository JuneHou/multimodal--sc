"""sim_lib -- LLM-FE in front of Yujuan's SCM on her simulated data (Satellite/data/simulation, README Section 3,
mc_evaluation_r.R), feature arm: her SCM on the treated unit and all 29 donors, refitted on the columns a program
returns (plan ~/.claude/plans/llmfe-simulation-donor-choice.md). Follows notebooks/llm_fe/hls/hls_lib.py without pool.
Runs in /data/wang/junh/envs/satellite; her SCM runs through sim_fit.R in /data/wang/junh/envs/rsynth.

Her data: simulation_data/sigma_1.0/<dgp>_panel.csv (unit_id, period, treatment_group, Z1, Z2, Y_observed), one treated
unit and 29 donors, periods 1 to 60, treatment from period 41. ground_truth.csv is never read here: a program and its
search score see only observed values of the fit periods; sim_eval.py scores the final window against Y0_true.

What a program changes: the predictors her SCM matches (plan departure 1). A returned column named Z1 or Z2 enters at
the last fit period, as her build_std takes Z at its z_period; every other returned numeric column enters at every fit
period, as her outcome does. A predictor with a missing or infinite value for any unit is left out (plan decision
"missing cells"). What is predicted and scored is her observed outcome, which no program touches: the weights her SCM
fits are applied to the donors' Y_observed of the held-out periods.

    python sim_lib.py --input <dgp1|dgp2> <a|b|final>          program input and prompt results, JSON
    python sim_lib.py --search-score <dgp1|dgp2> <a|b>        stdin: a program table; stdout: {"rmse": ..., "n": ...}
    python sim_lib.py --predict <dgp1|dgp2> final             stdin: a program table; stdout: weights and the
                                                              prediction of periods 41 to 60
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
DATA = SAT / "data" / "simulation" / "simulation_data" / "sigma_1.0"
RSCRIPT = "/data/wang/junh/envs/rsynth/bin/Rscript"
FIT_R = HERE / "sim_fit.R"
ID_COLUMNS = ["case_id", "unit_id", "role", "period"]
DGPS = ("dgp1", "dgp2")
TREATED = "treated"
COVARIATES = ("Z1", "Z2")             # her build_std: taken at the last fit period
T_ALL = 60
# window -> first held-out period; held-out periods run to the window's end: final = her post periods 41 to 60 against
# her ground truth (sim_eval.py); searches as on HLS, one and four periods just before the final window
WINDOWS = {"final": (41, list(range(41, T_ALL + 1))),
           "a": (40, [40]),
           "b": (37, [37, 38, 39, 40])}
SCALER_END = WINDOWS["a"][0]          # the search score scales by the treated unit's variance over search a's fit periods

_P = {}


def panel(dgp):
    """Her panel of one DGP: {"Y": {(unit, period): value}, "Z1": ..., "Z2": ..., "units": sorted unit ids}."""
    if dgp not in _P:
        d = pd.read_csv(DATA / f"{dgp}_panel.csv", float_precision="round_trip")
        _P[dgp] = {"Y": {(u, p): v for u, p, v in zip(d.unit_id, d.period, d.Y_observed)},
                   "Z1": {(u, p): v for u, p, v in zip(d.unit_id, d.period, d.Z1)},
                   "Z2": {(u, p): v for u, p, v in zip(d.unit_id, d.period, d.Z2)},
                   "units": sorted(d.unit_id.unique())}       # her dcast orders the unit columns this way
        assert TREATED in _P[dgp]["units"] and len(_P[dgp]["units"]) == 30
    return _P[dgp]


def donors(dgp):
    return [u for u in panel(dgp)["units"] if u != TREATED]


def periods(window):
    """(fit periods, held-out periods)."""
    first, held = WINDOWS[window]
    return list(range(1, first)), held


def program_input(dgp, window):
    """What a program sees: the case (the treated unit, role target, and its 29 donors, role donor) on the window's fit
    periods, the columns her SCM uses."""
    p, rows = panel(dgp), []
    fit, _ = periods(window)
    for role, units in (("target", [TREATED]), ("donor", donors(dgp))):
        for u in units:
            for t in fit:
                rows.append({"case_id": TREATED, "unit_id": u, "role": role, "period": t,
                             "Y_observed": p["Y"][(u, t)], "Z1": p["Z1"][(u, t)], "Z2": p["Z2"][(u, t)]})
    return pd.DataFrame(rows, columns=ID_COLUMNS + ["Y_observed", "Z1", "Z2"])


def prompt_results(dgp, window):
    """One text per row: the treated unit's Y_observed in the same period, as LLM-FE shows a row's value."""
    p = panel(dgp)
    return [f"Y_observed {p['Y'][(TREATED, int(t))]:.4g}" for t in program_input(dgp, window)["period"]]


def feature_columns(table):
    return [c for c in table.columns if c not in ID_COLUMNS and pd.api.types.is_numeric_dtype(table[c])]


def predictors(table, dgp, window):
    """The raw predictors of her SCM from a program table: a units x predictors frame. Columns in the table's order,
    each other column over the fit periods and Z1, Z2 at the last fit period placed after them, as her build_std
    places the outcomes before Z. A predictor with a missing or infinite value for any unit is left out."""
    fit, _ = periods(window)
    units = panel(dgp)["units"]
    feats = feature_columns(table)
    if not feats:
        raise ValueError("the program returned no numeric column")
    sub = table[table.period.isin(fit)]
    series, covs = {}, {}
    for c in feats:
        wide = sub.pivot(index="unit_id", columns="period", values=c).reindex(index=units, columns=fit).astype(float)
        if c in COVARIATES:
            covs[f"{c}@{fit[-1]}"] = wide[fit[-1]]
        else:
            for t in fit:
                series[f"{c}@{t}"] = wide[t]
    raw = pd.DataFrame({**series, **covs}, index=units)
    keep = [c for c in raw.columns if np.all(np.isfinite(raw[c].to_numpy()))]
    if not keep:
        raise ValueError("no predictor without a missing value")
    return raw[keep]


def _call_r(raw, dgp, window):
    p = panel(dgp)
    fit, _ = periods(window)
    cols = {"unit": list(raw.index), "treated": [int(u == TREATED) for u in raw.index]}
    cols.update({f"x{j}": raw[c].to_numpy() for j, c in enumerate(raw.columns, start=1)})
    cols.update({f"y{t}": [p["Y"][(u, t)] for u in raw.index] for t in fit})
    frame = pd.DataFrame(cols)
    proc = subprocess.run([RSCRIPT, str(FIT_R)], input=frame.to_csv(index=False, float_format="%.17g"),
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"sim_fit.R failed: {proc.stderr.strip()[-2000:]}")
    return pd.read_csv(io.StringIO(proc.stdout), float_precision="round_trip")


def fit(table, dgp, window):
    """Her SCM on the program's columns. -> {"weights": {donor: w}, "pred": {period: value}, "n_predictors": K}."""
    p = panel(dgp)
    _, held = periods(window)
    raw = predictors(table, dgp, window)
    out = _call_r(raw, dgp, window)
    weights = dict(zip(out.unit.astype(str), out.weight.astype(float)))
    assert sorted(weights) == donors(dgp)
    pred = {t: float(sum(w * p["Y"][(u, t)] for u, w in weights.items())) for t in held}
    return {"weights": weights, "pred": pred, "n_predictors": raw.shape[1]}


def search_score(table, dgp, score):
    """As on HLS (hls_lib.search_score): the root of the mean, over the held-out periods of the search, of the squared
    error over the variance (ddof 1) of the treated unit's Y_observed over search a's fit periods."""
    if score not in ("a", "b"):
        raise ValueError("a search score is computed on window a or b")
    p = panel(dgp)
    fitted = fit(table, dgp, score)
    var = float(np.var([p["Y"][(TREATED, t)] for t in range(1, SCALER_END)], ddof=1))
    errs = [(p["Y"][(TREATED, t)] - v) ** 2 / var for t, v in fitted["pred"].items()]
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
    if len(argv) == 3 and argv[0] == "--input" and argv[1] in DGPS and argv[2] in WINDOWS:
        t = program_input(argv[1], argv[2])
        d = t.to_dict(orient="split")
        json.dump({"table": {"columns": list(d["columns"]), "data": d["data"]},
                   "results": prompt_results(argv[1], argv[2])}, sys.stdout)
        return
    if len(argv) == 3 and argv[0] == "--search-score" and argv[1] in DGPS:
        json.dump(search_score(read_table(sys.stdin.read()), argv[1], argv[2]), sys.stdout)
        return
    if len(argv) == 3 and argv[0] == "--predict" and argv[1] in DGPS and argv[2] == "final":
        f = fit(read_table(sys.stdin.read()), argv[1], "final")
        json.dump({"weights": f["weights"], "pred": {str(k): v for k, v in f["pred"].items()}}, sys.stdout)
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
