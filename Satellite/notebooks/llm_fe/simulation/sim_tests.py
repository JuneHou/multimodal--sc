"""sim_tests -- gates G1 to G5 of the feature arm harness (plan ~/.claude/plans/llmfe-simulation-donor-choice.md, Order of
work step 3), no model call. Runs in /data/wang/junh/envs/satellite:  python sim_tests.py   (writes sim_tests.log)

  G1 her SCM: the unchanged program input (Y_observed, Z1, Z2) through sim_lib.fit on all 29 donors reproduces row 1 of
     her mc_replications_dgp1.csv and mc_replications_dgp2.csv (att_error, counterfactual_rmse, n_donors_used) within
     0.0001
  G2 no leakage: a program sees only periods 1 to 39 in search a, 1 to 36 in search b and 1 to 40 in the final fit
     (program input here, a planted program inside the task file's evaluate in sim_main.py --start-only), and the code
     a program or its score runs never names ground_truth.csv
  G3 the starting program scores the same through LLM-FE's sandbox and directly (sim_main.py --start-only, llmfe env)
  G4 one evaluation (the task file's call of sim_lib.py --search-score on the starting program's table) finishes, its
     time recorded
  G5 predictors with no variation across the donors (added 2026-12-05, after Synth stopped on them in the first runs):
     the starting program's columns plus the period number, a target indicator and a row count per unit (each the same
     for all 29 donors in a period) give the same weights as the starting program's columns alone, in both DGPs and
     every window
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_lib as S  # noqa: E402

LLMFE_PYTHON = "/data/wang/junh/envs/llmfe/bin/python"
HER = S.SAT / "data" / "simulation" / "mc_results_r" / "sigma_1.0"
log = []


def say(line):
    print(line, flush=True)
    log.append(line)


def g1():
    gt = pd.read_csv(S.DATA / "ground_truth.csv", float_precision="round_trip")
    for dgp in S.DGPS:
        f = S.fit(S.program_input(dgp, "final"), dgp, "final")
        p = S.panel(dgp)
        y0 = gt[gt.dgp == dgp].set_index("period").Y0_true
        post = list(range(41, 61))
        cf = np.array([f["pred"][t] for t in post])
        obs = np.array([p["Y"][(S.TREATED, t)] for t in post])
        mine = {"att_error": float(np.mean(obs - cf) - (-3.0)),
                "counterfactual_rmse": float(np.sqrt(np.mean((cf - y0.loc[post].to_numpy()) ** 2))),
                "n_donors_used": int(sum(w > 1e-3 for w in f["weights"].values()))}
        her = pd.read_csv(HER / f"mc_replications_{dgp}.csv", float_precision="round_trip").iloc[0]
        for k, v in mine.items():
            assert abs(v - float(her[k])) < 1e-4, (dgp, k, v, her[k])
        say(f"G1 ok: {dgp} unchanged input, {f['n_predictors']} predictors, all 29 donors: att_error {mine['att_error']:.6f} "
            f"(hers {her.att_error:.6f}), counterfactual_rmse {mine['counterfactual_rmse']:.6f} (hers "
            f"{her.counterfactual_rmse:.6f}), donors above 0.001 {mine['n_donors_used']} (hers {int(her.n_donors_used)})")


def g2():
    for dgp in S.DGPS:
        for w, last in (("a", 39), ("b", 36), ("final", 40)):
            t = S.program_input(dgp, w)
            assert t.period.min() == 1 and t.period.max() == last and t.unit_id.nunique() == 30, (dgp, w)
            assert len(t) == 30 * last
            say(f"G2 ok: {dgp} window {w} program input holds periods 1 to {t.period.max()}, {t.unit_id.nunique()} units, "
                f"{len(t)} rows")
    a = S.program_input("dgp1", "a")
    b = a[a.period < 37]
    raw = S.predictors(b, "dgp1", "b")
    assert all(int(c.split("@")[1]) <= 36 for c in raw.columns), raw.columns
    say(f"G2 ok: search b predictors use periods 1 to 36 only ({raw.shape[1]} predictors, Z1 and Z2 at period 36)")
    for name, text in (("sim_lib.py", (HERE / "sim_lib.py").read_text().replace(S.__doc__, "")),
                       ("sim_fit.R", (HERE / "sim_fit.R").read_text()),
                       ("specification_sim.txt", (HERE / "specification_sim.txt").read_text()),
                       ("sim_main.py", (HERE / "sim_main.py").read_text())):
        assert "ground_truth" not in text and "Y0_true" not in text, name
    say("G2 ok: no code a program or its search score runs names ground_truth.csv or Y0_true "
        "(sim_lib.py outside its docstring, sim_fit.R, specification_sim.txt, sim_main.py)")


def g3_and_planted():
    proc = subprocess.run([LLMFE_PYTHON, str(HERE / "sim_main.py"), "--start-only"], capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-3000:])
    for line in proc.stdout.splitlines():
        if line.startswith(("G2 ok", "G3 ok")):
            say(line)


def g4():
    ns = {}
    spec = (HERE / "specification_sim.txt").read_text()
    body = spec[spec.index("@equation.evolve"):].replace("@equation.evolve\n", "")
    exec("import pandas as pd\nimport numpy as np\n" + body, ns)
    for dgp in S.DGPS:
        for score, first in (("a", 40), ("b", 37)):
            inp = S.program_input(dgp, "a")
            inp = inp[inp.period < first].sort_values(["role", "unit_id", "period"], ascending=[False, True, True])
            X = ns["modify_features"](inp.reset_index(drop=True).copy())
            d = X.to_dict(orient="split")
            table = json.dumps({"columns": [str(c) for c in d["columns"]], "data": d["data"]})
            t0 = time.time()
            out = subprocess.run([sys.executable, str(HERE / "sim_lib.py"), "--search-score", dgp, score], input=table,
                                 capture_output=True, text=True, check=True)
            sec = time.time() - t0
            r = json.loads(out.stdout)
            say(f"G4 ok: {dgp} search {score}, starting program, one evaluation {sec:.2f} s, search score {-r['rmse']:.6f} "
                f"over {r['n']} held-out period(s)")


def g5():
    for dgp in S.DGPS:
        for w in ("a", "b", "final"):
            t = S.program_input(dgp, w)
            t["Y_mean"] = t.groupby("unit_id")["Y_observed"].transform("mean")
            base = S.fit(t, dgp, w)
            u = t.copy()
            u["period_number"] = u["period"].astype(float)
            u["is_target"] = (u["role"] == "target").astype(float)
            u["rows_of_unit"] = u.groupby("unit_id")["period"].transform("size").astype(float)
            with_const = S.fit(u, dgp, w)
            diff = max(abs(base["weights"][k] - with_const["weights"][k]) for k in base["weights"])
            assert diff == 0, (dgp, w, diff)
            say(f"G5 ok: {dgp} window {w}, starting program plus three columns with no variation across the donors "
                f"({with_const['n_predictors']} predictors before Synth's test, {base['n_predictors']} without the three "
                f"columns): weights equal, largest difference {diff}")


if __name__ == "__main__":
    g1(); g2(); g3_and_planted(); g4(); g5()
    (HERE / "sim_tests.log").write_text("\n".join(log) + "\n")
