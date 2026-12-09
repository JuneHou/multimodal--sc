"""smoking_lib -- LLM-FE in front of the SCM of Abadie, Diamond and Hainmueller (2010) on the smoking data
(Satellite/data/smoking/smoking.rda), feature arm: the paper's SCM through Synth on California and all 38 donor states,
refitted on the columns a program returns (plan ~/.claude/plans/llmfe-smoking-feature.md). Follows
notebooks/llm_fe/simulation/sim_lib.py. Runs in /data/wang/junh/envs/satellite; the SCM runs through smoking_fit.R in
/data/wang/junh/envs/rsynth.

The data, read from smoking.rda through Rscript on stdout, no copy on disk. California is the target, the other 38
states are the donors, 1970 to 2000. The fit-years arm: state, year and cigsale only (plan departure 1, option a). The
covariate arm (--covariates, Jun 2026-12-08 "run the covariate all included version"): also lnincome, beer, age15to24 and
retprice as shipped, missing cells left missing, as the simulation program saw Z1 and Z2.

What a program changes: the predictors the paper's SCM matches. Every numeric column the program returns, cigsale and
each column it adds, enters at 1975, 1980 and the last fit year, as the paper's Table 1 enters cigsale (plan departure 2,
option b; 1988 becomes the last fit year of the window). In the covariate arm a returned column named lnincome, retprice
or age15to24 enters as its mean over 1980 to the last fit year and one named beer as its mean over 1984 to the last fit
year, missing years skipped, as the paper's Table 1 enters them (as sim_lib.predictors enters a returned Z1 or Z2 the way
her SCM enters Z). A predictor with a missing or infinite value for any state is left out. What is predicted and scored
is California's observed cigsale, which no program touches: the weights the SCM fits are applied to the donors' observed
cigsale.

    python smoking_lib.py --input <a|b|final> [--covariates]     program input and prompt results, JSON
    python smoking_lib.py --insample-score <a|b> [--covariates]  stdin: a program table; stdout: {"rmse": ..., "n": ...},
                                                                 the score over the fit years (plan departure 4)
    python smoking_lib.py --predict final [--covariates]         stdin: a program table; stdout: weights and the
                                                                 synthetic path 1970-2000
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
DATA = SAT / "data" / "smoking" / "smoking.rda"
RSCRIPT = "/data/wang/junh/envs/rsynth/bin/Rscript"
FIT_R = HERE / "smoking_fit.R"
ID_COLUMNS = ["case_id", "unit_id", "role", "year"]
TREATED = "California"
OUTCOME = "cigsale"
YEARS = list(range(1970, 2001))
PREDICTOR_YEARS = (1975, 1980)          # the paper's Table 1; its third year, 1988, is the last fit year of the window
# the covariate arm: covariate -> first year of its mean, which runs to the last fit year (the paper's Table 1 note:
# averaged 1980 to 1988, beer 1984 to 1988)
COVARIATES = {"lnincome": 1980, "beer": 1984, "age15to24": 1980, "retprice": 1980}
# window -> first held-out year; held-out years run to the window's end. final: fit 1970 to 1988 (the paper's window),
# the synthetic path is returned for every year 1970 to 2000; searches as in the simulation, one and four years just
# before the final window's first year after the fit
WINDOWS = {"final": (1989, list(range(1970, 2001))),
           "a": (1988, [1988]),
           "b": (1985, [1985, 1986, 1987, 1988])}
SCALER_END = WINDOWS["a"][0]            # the search score scales by California's variance over search a's fit years

_P = {}


def panel():
    """{"Y": {(state, year): cigsale}, "X": {covariate: {(state, year): value or nan}}, "units": sorted state names},
    read from smoking.rda through Rscript's write.csv, which keeps 15 significant digits, parsed with pandas round_trip.
    This is the read the fit-years searches ran on, kept for both arms (Jun "1.a", 2026-12-08). 846 of the 1,209 cigsale
    values differ from the shipped doubles by up to 4e-13 (plan run record, G9)."""
    if not _P:
        cols = ", ".join(f'"{c}"' for c in ["state", "year", "cigsale", *COVARIATES])
        code = f'load("{DATA}"); write.csv(smoking[, c({cols})], stdout(), row.names = FALSE)'
        out = subprocess.run([RSCRIPT, "-e", code], capture_output=True, text=True, check=True).stdout
        d = pd.read_csv(io.StringIO(out), float_precision="round_trip")
        d["year"] = d["year"].astype(int)
        _P["Y"] = {(u, int(y)): float(v) for u, y, v in zip(d.state, d.year, d.cigsale)}
        _P["X"] = {c: {(u, int(y)): float(v) for u, y, v in zip(d.state, d.year, d[c])} for c in COVARIATES}
        _P["units"] = sorted(d.state.unique())
        assert TREATED in _P["units"] and len(_P["units"]) == 39 and len(d) == 39 * len(YEARS)
        assert all(np.isfinite(v) for v in _P["Y"].values())
    return _P


def donors():
    return [u for u in panel()["units"] if u != TREATED]


def years(window):
    """(fit years, held-out years)."""
    first, held = WINDOWS[window]
    return list(range(YEARS[0], first)), held


def program_input(window, covariates=False):
    """What a program sees: the case (California, role target, and the 38 donor states, role donor) on the window's fit
    years, with cigsale, and in the covariate arm the four covariates as shipped."""
    p, rows = panel(), []
    fit, _ = years(window)
    extra = list(COVARIATES) if covariates else []
    for role, units in (("target", [TREATED]), ("donor", donors())):
        for u in units:
            for t in fit:
                row = {"case_id": TREATED, "unit_id": u, "role": role, "year": t, OUTCOME: p["Y"][(u, t)]}
                row.update({c: p["X"][c][(u, t)] for c in extra})
                rows.append(row)
    return pd.DataFrame(rows, columns=ID_COLUMNS + [OUTCOME] + extra)


def prompt_results(window):
    """One text per row: California's cigsale in the same year, as LLM-FE shows a row's value."""
    p = panel()
    return [f"{OUTCOME} {p['Y'][(TREATED, int(t))]:.4g}" for t in program_input(window)["year"]]


def feature_columns(table):
    return [c for c in table.columns if c not in ID_COLUMNS and pd.api.types.is_numeric_dtype(table[c])]


def predictor_years(window):
    fit, _ = years(window)
    return list(PREDICTOR_YEARS) + [fit[-1]]


def r_mean(values):
    """R's mean(x, na.rm = TRUE), which Synth's dataprep applies to a predictor over its years, to the last bit: missing
    values dropped, a sequential long double sum over n, then the same pass over the deviations added (R's summary.c
    rmean). Synth's choice of V moves with differences in the last bits of the predictors (plan run record, G9), so the
    covariate means are computed as dataprep computes them."""
    x = [v for v in np.asarray(values, dtype=float) if not np.isnan(v)]
    if not x:
        return float("nan")
    n = np.longdouble(len(x))
    s = np.longdouble(0.0)
    for v in x:
        s += np.longdouble(v)
    s /= n
    if np.isfinite(float(s)):
        t = np.longdouble(0.0)
        for v in x:
            t += np.longdouble(v) - s
        s += t / n
    return float(s)


def predictors(table, window, covariates=False):
    """The raw predictors of the SCM from a program table: a states x predictors frame, each column of the table at 1975,
    1980 and the last fit year, in the table's column order; in the covariate arm a column named after a covariate is
    its mean over the covariate's first year to the last fit year, missing years skipped. A predictor with a missing or
    infinite value for any state is left out."""
    units = panel()["units"]
    feats = feature_columns(table)
    if not feats:
        raise ValueError("the program returned no numeric column")
    at = predictor_years(window)
    fit, _ = years(window)
    sub = table[table.year.isin(at)]
    cols = {}
    for c in feats:
        if covariates and c in COVARIATES:
            span = list(range(COVARIATES[c], fit[-1] + 1))
            wide = (table[table.year.isin(span)].pivot(index="unit_id", columns="year", values=c)
                    .reindex(index=units, columns=span).astype(float))
            cols[f"{c}@mean{span[0]}-{span[-1]}"] = pd.Series([r_mean(row) for row in wide.to_numpy()],
                                                                index=units)
            continue
        wide = sub.pivot(index="unit_id", columns="year", values=c).reindex(index=units, columns=at).astype(float)
        for t in at:
            cols[f"{c}@{t}"] = wide[t]
    raw = pd.DataFrame(cols, index=units)
    keep = [c for c in raw.columns if np.all(np.isfinite(raw[c].to_numpy()))]
    if not keep:
        raise ValueError("no predictor without a missing value")
    return raw[keep]


def _call_r(raw, window):
    p = panel()
    fit, _ = years(window)
    cols = {"unit": list(raw.index), "treated": [int(u == TREATED) for u in raw.index]}
    cols.update({f"x{j}": raw[c].to_numpy() for j, c in enumerate(raw.columns, start=1)})
    cols.update({f"y{t}": [p["Y"][(u, t)] for u in raw.index] for t in fit})
    frame = pd.DataFrame(cols)
    proc = subprocess.run([RSCRIPT, str(FIT_R)], input=frame.to_csv(index=False, float_format="%.17g"),
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"smoking_fit.R failed: {proc.stderr.strip()[-2000:]}")
    return pd.read_csv(io.StringIO(proc.stdout), float_precision="round_trip")


def fit(table, window, covariates=False):
    """The paper's SCM on the program's columns. -> {"weights": {state: w}, "pred": {year: value}, "n_predictors": K}."""
    p = panel()
    _, held = years(window)
    raw = predictors(table, window, covariates)
    out = _call_r(raw, window)
    weights = dict(zip(out.unit.astype(str), out.weight.astype(float)))
    assert sorted(weights) == donors()
    pred = {t: float(sum(w * p["Y"][(u, t)] for u, w in weights.items())) for t in held}
    return {"weights": weights, "pred": pred, "n_predictors": raw.shape[1]}


def insample_score(table, score, covariates=False):
    """The search score (plan departure 4): the form and scaler of the simulation's search score
    (sim_lib.search_score) over the search's fit years instead of its held-out years. The root of the mean, over the fit
    years of window a (1970 to 1987) or b (1970 to 1984), of (California's cigsale minus the synthetic California, the
    fitted weights times the donors' cigsale) squared over the variance (ddof 1) of California's cigsale over search a's
    fit years."""
    if score not in ("a", "b"):
        raise ValueError("a search score is computed on window a or b")
    p = panel()
    fitted = fit(table, score, covariates)
    fit_years, _ = years(score)
    var = float(np.var([p["Y"][(TREATED, t)] for t in range(YEARS[0], SCALER_END)], ddof=1))
    errs = [(p["Y"][(TREATED, t)] - sum(w * p["Y"][(u, t)] for u, w in fitted["weights"].items())) ** 2 / var
            for t in fit_years]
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
    t["year"] = t["year"].astype(int)
    return t


def main(argv):
    cov = argv[-1:] == ["--covariates"]
    if cov:
        argv = argv[:-1]
    if len(argv) == 2 and argv[0] == "--input" and argv[1] in WINDOWS:
        t = program_input(argv[1], cov)
        d = t.to_dict(orient="split")
        json.dump({"table": {"columns": list(d["columns"]), "data": d["data"]},
                   "results": prompt_results(argv[1])}, sys.stdout)
        return
    if len(argv) == 2 and argv[0] == "--insample-score":
        json.dump(insample_score(read_table(sys.stdin.read()), argv[1], cov), sys.stdout)
        return
    if len(argv) == 2 and argv[0] == "--predict" and argv[1] == "final":
        f = fit(read_table(sys.stdin.read()), "final", cov)
        json.dump({"weights": f["weights"], "pred": {str(k): v for k, v in f["pred"].items()}}, sys.stdout)
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
