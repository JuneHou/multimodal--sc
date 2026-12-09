"""sim_eval -- the predictions behind the MSE table of the feature arm (plan ~/.claude/plans/llmfe-simulation-donor-choice.md),
LLM-FE in front of Yujuan's SCM on her simulated data. No model call. Runs in /data/wang/junh/envs/satellite after the
eight searches:  python sim_eval.py

Her row: her own file, row 1 of mc_results_r/sigma_1.0/mc_replications_<dgp>.csv (the shipped dataset is her
replication 1; gate G1 of sim_tests.py reproduces it with sim_lib.fit). LLM-FE arms follow notebooks/llm_fe/hls/hls_eval.py:
  1. the three programs of best search score (heapq.nlargest(3) over the scores in sample order, the starting program
     among the candidates, a program without a score set to -1000000.0);
  2. each program applied one case at a time exactly as the task file's evaluate applies it (by_case, identifiers by
     position, the same JSON table into sim_lib.read_table); gate E1: this path on the search's own periods reproduces
     the recorded search score of every chosen program;
  3. her SCM (sim_lib.fit) on the program's columns over periods 1 to 40, the prediction of periods 41 to 60 being her
     weights times the donors' observed Y_observed; a program that raises is left out, as evaluation.ipynb's
     `except: continue`;
  4. the counterfactual paths of the programs that ran averaged per period (np.mean over the programs).
The comparison target is her ground truth, Y0_true of periods 41 to 60 (ground_truth.csv), read here and in
sim_compare.py only.

Writes predictions_sim.csv (dgp, method, period, prediction), programs_sim.csv, sim_eval.log.
"""
import glob
import heapq
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_lib as S  # noqa: E402

LOGS = HERE.parent / "LLMFE" / "logs"
MODELS = ["gpt-oss-120b", "DeepSeek-V4.1-Flash-thinking-low"]
SEARCHES = ["a", "b"]
FIRST = {"a": 40, "b": 37}                                  # the task file's evaluate
POST = list(range(41, 61))
ARM = "LLM-FE"


def best_three(folder):
    """evaluation.ipynb cell 1, as hls_eval.best_three."""
    s = {}
    for f in glob.glob(str(folder / "samples" / "samples_*.json")):
        d = json.load(open(f))
        s[d["sample_order"]] = d
    order = sorted(s)
    data = [-1000000.0 if s[k]["score"] is None else s[k]["score"] for k in order]
    picked = heapq.nlargest(3, range(len(data)), key=data.__getitem__)
    return [s[order[i]] for i in picked], len(order)


def plain(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    return v


def apply_program(function_text, rows):
    """The task file's evaluate (by_case and the JSON table) on the given rows, outside LLM-FE's sandbox."""
    ns = {"pd": pd, "np": np}
    exec(function_text, ns)
    ids = S.ID_COLUMNS
    parts = []
    for _, case in rows.groupby("case_id", sort=True):
        case = case.sort_values(["role", "unit_id", "period"], ascending=[False, True, True]).reset_index(drop=True)
        out = ns["modify_features"](case.copy())
        if len(out) != len(case):
            raise ValueError("the program returned a different number of rows")
        out = out.drop(columns=[c for c in ids if c in out.columns]).reset_index(drop=True)
        parts.append(pd.concat([case[ids], out], axis=1))
    X = pd.concat(parts, ignore_index=True)
    d = X.to_dict(orient="split")
    table = {"columns": [str(c) for c in d["columns"]], "data": [[plain(v) for v in row] for row in d["data"]]}
    return S.read_table(json.dumps(table))


def main():
    log, rows, picks = [], [], []
    for dgp in S.DGPS:
        search_in = S.program_input(dgp, "a")
        final_in = S.program_input(dgp, "final")
        for model in MODELS:
            for k in SEARCHES:
                folder = LOGS / f"sim_{dgp}_{k}_{model}"
                arm = f"{ARM}, {model}, search {k}"
                chosen, n_samples = best_three(folder)
                paths = []
                for d in chosen:
                    r = S.search_score(apply_program(d["function"], search_in[search_in.period < FIRST[k]]), dgp, k)
                    assert abs(-r["rmse"] - d["score"]) < 1e-9, (folder.name, d["sample_order"], r["rmse"], d["score"])
                    try:
                        res = S.fit(apply_program(d["function"], final_in), dgp, "final")
                    except Exception as exc:                          # evaluation.ipynb: except: continue
                        log.append(f"{folder.name} sample {d['sample_order']} raised in the final window: {exc}")
                        picks.append({"dgp": dgp, "arm": arm, "sample": d["sample_order"], "search_score": d["score"],
                                      "used": False, "n_predictors": None})
                        continue
                    picks.append({"dgp": dgp, "arm": arm, "sample": d["sample_order"], "search_score": d["score"],
                                  "used": True, "n_predictors": res["n_predictors"]})
                    paths.append([res["pred"][t] for t in POST])
                log.append(f"E1 ok: {folder.name} ({n_samples} samples) best three {[d['sample_order'] for d in chosen]} "
                           f"reproduce their search scores {[round(d['score'], 6) for d in chosen]}")
                assert paths, (dgp, arm)
                mean = np.mean(np.array(paths), axis=0)
                for t, v in zip(POST, mean):
                    rows.append({"dgp": dgp, "method": arm, "period": t, "prediction": float(v)})
    pd.DataFrame(rows).to_csv(HERE / "predictions_sim.csv", index=False)
    pd.DataFrame(picks).to_csv(HERE / "programs_sim.csv", index=False)
    (HERE / "sim_eval.log").write_text("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
