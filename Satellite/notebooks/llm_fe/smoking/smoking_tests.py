"""smoking_tests -- gates of the smoking feature arm harness (plan ~/.claude/plans/llmfe-smoking-feature.md, Order of
work steps 2, 7 and 13), no model call. The first arm's gates G3 and G8 and the planted-program half of G2 were deleted
with the first arm (Jun 2026-12-08 "drop the first search results and experiments"); G7 and G10 check what a planted
program sees. Follows notebooks/llm_fe/simulation/sim_tests.py. Runs in /data/wang/junh/envs/satellite:
    python smoking_tests.py   (writes smoking_tests.log)

The direct dataprep and synth calls of G1, G6 and G9 run on smoking_lib.panel's values (the 15-digit read, Jun "1.a"
2026-12-08), passed to R as hexadecimal floats.
  G1 the unchanged program input (cigsale) through smoking_lib.fit on all 38 donors, fit 1970 to 1988, gives the same
     weights as a direct dataprep and synth call of the same specification (special predictors cigsale in 1975, 1980 and
     1988, V chosen over 1970 to 1988) within 0.0001
  G2 no leakage: the program input holds only 1970 to 1987 in search a, 1970 to 1984 in search b and 1970 to 1988 in
     the final fit, and the predictors and Synth's Z of a window use only its fit years
  G4 one evaluation (the fit-years task file's call of smoking_lib.py --insample-score on the starting program's table)
     finishes, its time recorded
  G5 predictors with no variation across the donors: the starting program's columns plus the year, a target indicator
     and a row count per state (each the same for all 38 donors in a year) give the same weights as the starting
     program's columns alone, in every window
Second arm (plan departures 4 and 5, Order of work step 7):
  G6 smoking_lib.insample_score of the unchanged input on windows a and b equals the root of Synth's own loss.v (the MSPE
     of California's cigsale over the fit years) over the variance, from a direct dataprep and synth call of the same
     specification (special predictors cigsale in 1975, 1980 and the last fit year, V chosen over the fit years), within
     0.0001
  G7 the starting program scores the same through LLM-FE's sandbox with specification_smoking_insample.txt and directly,
     and a planted program sees the same years as in G2 (smoking_main.py --start-only --arm insample, llmfe env)
Covariate arm (Jun 2026-12-08 "run the covariate all included version", Order of work step 13):
  G9 the unchanged covariate input (cigsale and the four covariates) through smoking_lib.fit on the final window and on
     a and b gives the same predictors and weights as a direct dataprep and synth call with the same predictors as
     special predictors in the same order (cigsale in 1975, 1980 and the last fit year; lnincome, age15to24 and retprice
     averaged over 1980 to the last fit year, beer over 1984 to it), within 0.0001, and its in-sample score on a and b
     equals the root of loss.v over the variance
  G10 the starting program scores the same through LLM-FE's sandbox with specification_smoking_covariates.txt and
     directly, and a planted program sees the years before 1988 (a) and 1985 (b) and the four covariate columns
     (smoking_main.py --start-only --arm covariates, llmfe env)
  G11 every scored program of the fit-years arm's four searches runs through the covariate arm's task file evaluate
     (its by_case and smoking_lib.py --insample-score --covariates); every program that fails is named with its error
"""
import io
import json
import subprocess
import sys
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import smoking_lib as S  # noqa: E402

LLMFE_PYTHON = "/data/wang/junh/envs/llmfe/bin/python"
log = []

# The direct Synth calls run on the harness's own data (smoking_lib.panel, the 15-digit read both arms use, Jun "1.a"
# 2026-12-08), passed on stdin as hexadecimal floats so R holds the same doubles to the last bit; R's own parse of the
# 15-digit text differs from pandas round_trip in one age15to24 cell. The states come sorted as smoking_lib sorts them.
READ_PANEL = r'''
d <- read.csv(file("stdin"), stringsAsFactors = FALSE,
              colClasses = c("character", "integer", rep("character", 5)))
for (v in c("cigsale", "lnincome", "beer", "age15to24", "retprice")) d[[v]] <- as.numeric(d[[v]])
stopifnot(identical(sort(unique(d$state)), unique(d$state)))
'''


def panel_csv():
    """smoking_lib.panel() as CSV (state, year, cigsale and the four covariates), every number a hexadecimal float, NA
    for a missing cell."""
    p = S.panel()
    lines = ["state,year," + ",".join(["cigsale", *S.COVARIATES])]
    for u in p["units"]:
        for t in S.YEARS:
            vals = [p["Y"][(u, t)]] + [p["X"][c][(u, t)] for c in S.COVARIATES]
            lines.append(f'"{u}",{t},' + ",".join("NA" if np.isnan(v) else float(v).hex() for v in vals))
    return "\n".join(lines) + "\n"


DIRECT_R = r'''
suppressMessages(library(Synth))
''' + READ_PANEL + r'''
d$id <- as.integer(factor(d$state, levels = sort(unique(d$state))))
names_sorted <- sort(unique(d$state))
tr <- which(names_sorted == "California")
co <- setdiff(seq_along(names_sorted), tr)
dp <- dataprep(foo = d, dependent = "cigsale", unit.variable = "id", unit.names.variable = "state",
               time.variable = "year",
               special.predictors = list(list("cigsale", 1975, "mean"), list("cigsale", 1980, "mean"),
                                         list("cigsale", 1988, "mean")),
               treatment.identifier = tr, controls.identifier = co,
               time.predictors.prior = 1970:1988, time.optimize.ssr = 1970:1988, time.plot = 1970:2000)
out <- utils::capture.output(suppressWarnings(fit <- synth(data.prep.obj = dp)))
write.csv(data.frame(unit = names_sorted[co], weight = as.numeric(fit$solution.w)), stdout(), row.names = FALSE)
'''


def say(line):
    print(line, flush=True)
    log.append(line)


def g1():
    f = S.fit(S.program_input("final"), "final")
    proc = subprocess.run([S.RSCRIPT, "-e", DIRECT_R], input=panel_csv(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-3000:])
    direct = pd.read_csv(io.StringIO(proc.stdout), float_precision="round_trip")
    direct = dict(zip(direct.unit, direct.weight))
    assert sorted(direct) == sorted(f["weights"])
    diff = max(abs(f["weights"][k] - direct[k]) for k in direct)
    assert diff < 1e-4, diff
    top = sorted(f["weights"].items(), key=lambda kv: -kv[1])[:6]
    say(f"G1 ok: unchanged input, {f['n_predictors']} predictors, all 38 donors, fit 1970 to 1988: weights equal the "
        f"direct dataprep and synth call, largest difference {diff:.2e}; largest weights "
        + ", ".join(f"{k} {v:.4f}" for k, v in top))


def g2():
    for w, last in (("a", 1987), ("b", 1984), ("final", 1988)):
        t = S.program_input(w)
        assert t.year.min() == 1970 and t.year.max() == last and t.unit_id.nunique() == 39, w
        assert len(t) == 39 * (last - 1969)
        at = S.predictor_years(w)
        fit, _ = S.years(w)
        assert max(at) == last and max(fit) == last
        say(f"G2 ok: window {w} program input holds 1970 to {t.year.max()}, {t.unit_id.nunique()} states, {len(t)} rows; "
            f"predictors at {at}; Synth's Z over 1970 to {max(fit)}")
    a = S.program_input("a")
    b = a[a.year < 1985]
    raw = S.predictors(b, "b")
    assert all(int(c.split("@")[1]) <= 1984 for c in raw.columns), raw.columns
    say(f"G2 ok: search b predictors use years up to 1984 only ({list(raw.columns)})")


def g4():
    ns = {}
    spec = (HERE / "specification_smoking_insample.txt").read_text()
    body = spec[spec.index("@equation.evolve"):].replace("@equation.evolve\n", "")
    exec("import pandas as pd\nimport numpy as np\n" + body, ns)
    for score, first in (("a", 1988), ("b", 1985)):
        inp = S.program_input("a")
        inp = inp[inp.year < first].sort_values(["role", "unit_id", "year"], ascending=[False, True, True])
        X = ns["modify_features"](inp.reset_index(drop=True).copy())
        d = X.to_dict(orient="split")
        table = json.dumps({"columns": [str(c) for c in d["columns"]], "data": d["data"]})
        t0 = time.time()
        out = subprocess.run([sys.executable, str(HERE / "smoking_lib.py"), "--insample-score", score], input=table,
                             capture_output=True, text=True, check=True)
        sec = time.time() - t0
        r = json.loads(out.stdout)
        say(f"G4 ok: search {score}, starting program, one evaluation {sec:.2f} s, search score {-r['rmse']:.6f} over "
            f"{r['n']} fit years")


def g5():
    for w in ("a", "b", "final"):
        t = S.program_input(w)
        t["cigsale_mean"] = t.groupby("unit_id")["cigsale"].transform("mean")
        base = S.fit(t, w)
        u = t.copy()
        u["year_number"] = u["year"].astype(float)
        u["is_target"] = (u["role"] == "target").astype(float)
        u["rows_of_unit"] = u.groupby("unit_id")["year"].transform("size").astype(float)
        with_const = S.fit(u, w)
        diff = max(abs(base["weights"][k] - with_const["weights"][k]) for k in base["weights"])
        assert diff == 0, (w, diff)
        say(f"G5 ok: window {w}, starting program plus three columns with no variation across the donors "
            f"({with_const['n_predictors']} predictors before Synth's test, {base['n_predictors']} without the three "
            f"columns): weights equal, largest difference {diff}")


DIRECT_R_WINDOW = r'''
suppressMessages(library(Synth))
last <- %d
''' + READ_PANEL + r'''
d$id <- as.integer(factor(d$state, levels = sort(unique(d$state))))
names_sorted <- sort(unique(d$state))
tr <- which(names_sorted == "California")
co <- setdiff(seq_along(names_sorted), tr)
dp <- dataprep(foo = d, dependent = "cigsale", unit.variable = "id", unit.names.variable = "state",
               time.variable = "year",
               special.predictors = list(list("cigsale", 1975, "mean"), list("cigsale", 1980, "mean"),
                                         list("cigsale", last, "mean")),
               treatment.identifier = tr, controls.identifier = co,
               time.predictors.prior = 1970:last, time.optimize.ssr = 1970:last, time.plot = 1970:last)
out <- utils::capture.output(suppressWarnings(fit <- synth(data.prep.obj = dp)))
cat(sprintf("%%.17g\n", as.numeric(fit$loss.v)))
'''


def g6():
    p = S.panel()
    var = float(np.var([p["Y"][(S.TREATED, t)] for t in range(1970, S.SCALER_END)], ddof=1))
    for w, last in (("a", 1987), ("b", 1984)):
        t = S.program_input("a")
        t = t[t.year <= last]
        mine = S.insample_score(t, w)
        proc = subprocess.run([S.RSCRIPT, "-e", DIRECT_R_WINDOW % last], input=panel_csv(),
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[-3000:])
        loss = float(proc.stdout.strip().splitlines()[-1])
        direct = float(np.sqrt(loss / var))
        diff = abs(mine["rmse"] - direct)
        assert diff < 1e-4 and mine["n"] == last - 1969, (w, mine, direct)
        say(f"G6 ok: window {w}, unchanged input, in-sample score {mine['rmse']:.6f} over {mine['n']} fit years; direct "
            f"dataprep and synth loss.v {loss:.6f}, root over the variance {direct:.6f}, difference {diff:.2e}")


def g7():
    proc = subprocess.run([LLMFE_PYTHON, str(HERE / "smoking_main.py"), "--start-only", "--arm", "insample"],
                          capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-3000:])
    lines = [line for line in proc.stdout.splitlines() if line.startswith("G7 ok")]
    assert len(lines) == 4, proc.stdout
    for line in lines:
        say(line)


DIRECT_R_COV = r'''
suppressMessages(library(Synth))
last <- %d
''' + READ_PANEL + r'''
d$id <- as.integer(factor(d$state, levels = sort(unique(d$state))))
names_sorted <- sort(unique(d$state))
tr <- which(names_sorted == "California")
co <- setdiff(seq_along(names_sorted), tr)
dp <- dataprep(foo = d, dependent = "cigsale", unit.variable = "id", unit.names.variable = "state",
               time.variable = "year",
               special.predictors = list(list("cigsale", 1975, "mean"), list("cigsale", 1980, "mean"),
                                         list("cigsale", last, "mean"), list("lnincome", 1980:last, "mean"),
                                         list("beer", 1984:last, "mean"), list("age15to24", 1980:last, "mean"),
                                         list("retprice", 1980:last, "mean")),
               treatment.identifier = tr, controls.identifier = co,
               time.predictors.prior = 1970:last, time.optimize.ssr = 1970:last, time.plot = 1970:last)
out <- utils::capture.output(suppressWarnings(fit <- synth(data.prep.obj = dp)))
X <- cbind(dp$X1, dp$X0)
colnames(X) <- names_sorted[c(tr, co)]
cat("LOSS", sprintf("%%.17g", as.numeric(fit$loss.v)), "\n")
write.csv(data.frame(unit = names_sorted[co], weight = as.numeric(fit$solution.w)), stdout(), row.names = FALSE)
cat("X\n")
for (j in seq_len(ncol(X))) writeLines(paste0(colnames(X)[j], "|", paste(sprintf("%%a", X[, j]), collapse = "|")))
'''


def g9():
    p = S.panel()
    var = float(np.var([p["Y"][(S.TREATED, t)] for t in range(1970, S.SCALER_END)], ddof=1))
    for w, last in (("final", 1988), ("a", 1987), ("b", 1984)):
        t = S.program_input("final" if w == "final" else "a", covariates=True)
        t = t[t.year <= last]
        assert list(t.columns[4:]) == ["cigsale", "lnincome", "beer", "age15to24", "retprice"], t.columns
        raw = S.predictors(t, w, covariates=True)
        f = S.fit(t, w, covariates=True)
        proc = subprocess.run([S.RSCRIPT, "-e", DIRECT_R_COV % last], input=panel_csv(),
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[-3000:])
        lines = proc.stdout.splitlines()
        loss = float([x for x in lines if x.startswith("LOSS")][0].split()[1])
        k = lines.index("X")
        wt = pd.read_csv(io.StringIO("\n".join(l for l in lines[:k] if not l.startswith("LOSS"))),
                         float_precision="round_trip")
        # dataprep's predictors as hexadecimal floats, one state per line, so the comparison is exact
        X = {ln.split("|")[0]: [float.fromhex(v) for v in ln.strip().split("|")[1:]] for ln in lines[k + 1:] if ln.strip()}
        Xm = np.array([X[u] for u in raw.index], dtype=float)
        assert Xm.shape == raw.shape, (Xm.shape, raw.shape, list(raw.columns))
        xdiff = float(np.max(np.abs(Xm - raw.to_numpy(dtype=float))))
        direct = dict(zip(wt.unit, wt.weight))
        wdiff = max(abs(f["weights"][u] - direct[u]) for u in direct)
        assert xdiff < 1e-4 and wdiff < 1e-4, (w, xdiff, wdiff)
        msg = (f"G9 ok: window {w}, unchanged covariate input, {raw.shape[1]} predictors {list(raw.columns)}: equal to "
               f"dataprep's, largest difference {xdiff:.2e}; weights equal the direct synth call, largest difference "
               f"{wdiff:.2e}")
        if w != "final":
            mine = S.insample_score(t, w, covariates=True)
            d = float(np.sqrt(loss / var))
            assert abs(mine["rmse"] - d) < 1e-4 and mine["n"] == last - 1969, (w, mine, d)
            msg += f"; in-sample score {mine['rmse']:.6f}, root of loss.v over the variance {d:.6f}"
        else:
            top = sorted(f["weights"].items(), key=lambda kv: -kv[1])[:6]
            msg += "; largest weights " + ", ".join(f"{u} {v:.4f}" for u, v in top)
        say(msg)


def g10():
    proc = subprocess.run([LLMFE_PYTHON, str(HERE / "smoking_main.py"), "--start-only", "--arm", "covariates"],
                          capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-3000:])
    lines = [line for line in proc.stdout.splitlines() if line.startswith("G10 ok")]
    assert len(lines) == 4, proc.stdout
    assert all("lnincome" in x and "retprice" in x for x in lines if "planted" in x), lines
    for line in lines:
        say(line)


def _g11_one(job):
    """One logged program through the covariate arm's task file evaluate (exec'd from the task file, the program in
    place of the starting program)."""
    import warnings
    warnings.filterwarnings("ignore")
    folder, k, so, fn = job
    os.environ["SMOKING_PYTHON"] = sys.executable
    os.environ["SMOKING_LIB"] = str(HERE / "smoking_lib.py")
    spec = (HERE / "specification_smoking_covariates.txt").read_text(encoding="utf-8")
    ns = {"evaluate": type("E", (), {"run": staticmethod(lambda f: f)}),
          "equation": type("Q", (), {"evolve": staticmethod(lambda f: f)}), "pd": pd, "np": np}
    exec(spec[spec.index("@evaluate.run"):], ns)
    exec(fn, ns)
    data = {"inputs": S.program_input("a", covariates=True), "outputs": None, "score": k}
    try:
        score, _, _ = ns["evaluate"](data)
        return folder, so, float(score), ""
    except subprocess.CalledProcessError as exc:
        return folder, so, None, (exc.stderr or "")[-300:].replace("\n", " ")
    except Exception as exc:
        return folder, so, None, f"{type(exc).__name__}: {str(exc)[-200:]}"


def g11():
    jobs = []
    for d in sorted(glob.glob(str(HERE.parent / "LLMFE" / "logs" / "smoking_insample_[ab]_*"))):
        k = Path(d).name.split("_")[2]
        for f in sorted(glob.glob(d + "/samples/samples_*.json")):
            r = json.load(open(f))
            if r["score"] is not None:
                jobs.append((Path(d).name, k, r["sample_order"], r["function"]))
    assert jobs and all(k in ("a", "b") for _, k, _, _ in jobs)
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(_g11_one, jobs))
    bad = [r for r in res if r[2] is None]
    for folder, so, _, err in bad:
        say(f"G11 program fails: {folder} sample {so}: {err}")
    say(f"G11 ok: {len(res)} scored programs of the fit-years arm through the covariate arm's evaluate, "
        f"{len(res) - len(bad)} score, {len(bad)} fail (named above)")


if __name__ == "__main__":
    g1(); g2(); g4(); g5(); g6(); g7(); g9(); g10(); g11()
    (HERE / "smoking_tests.log").write_text("\n".join(log) + "\n")
