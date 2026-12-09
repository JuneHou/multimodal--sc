"""predictor_counts -- how many predictors each program picked by sim_eval.py gives the SCM in the final window
(periods 1 to 40), before and after Synth's test for predictors with no variation across the 29 donors (sim_fit.R).
Only predictors that vary across the donors can change the weights. No model call, no fit. Runs in
/data/wang/junh/envs/satellite after sim_eval.py:  python predictor_counts.py   (writes predictor_counts_sim.csv)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_eval as E  # noqa: E402
import sim_lib as S  # noqa: E402


def main():
    picks = pd.read_csv(HERE / "programs_sim.csv")
    rows = []
    for dgp in S.DGPS:
        final_in = S.program_input(dgp, "final")
        for _, r in picks[picks.dgp == dgp].iterrows():
            model, k = r.arm.split(", ")[1], r.arm.split("search ")[1]
            d = json.load(open(E.LOGS / f"sim_{dgp}_{k}_{model}" / "samples" / f"samples_{r['sample']}.json"))
            raw = S.predictors(E.apply_program(d["function"], final_in), dgp, "final")
            X = raw.to_numpy(float)
            sd = X.std(axis=0)                       # her build_std: population SD across the 30 units, 0 set to 1
            sd[sd == 0] = 1.0
            X = X / sd
            donors = [i for i, u in enumerate(raw.index) if u != S.TREATED]
            rows.append({"dgp": dgp, "arm": r.arm, "sample": int(r["sample"]), "starting_program": int(r["sample"]) == 0,
                         "predictors": raw.shape[1], "predictors_varying": int((np.ptp(X[donors], axis=0) > 0).sum())})
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "predictor_counts_sim.csv", index=False)
    m = out[~out.starting_program]
    print(f"{len(m)} model programs: varying predictors {m.predictors_varying.min()} to {m.predictors_varying.max()}; "
          f"starting program {out[out.starting_program].predictors_varying.tolist()}")


if __name__ == "__main__":
    main()
