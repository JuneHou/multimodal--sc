"""smoking_eval -- the synthetic paths behind the MSPE table of the smoking feature arm (plan
~/.claude/plans/llmfe-smoking-feature.md), LLM-FE in front of the SCM of Abadie, Diamond and Hainmueller (2010). No
model call. Runs in /data/wang/junh/envs/satellite after the four searches:  python smoking_eval.py

Follows notebooks/llm_fe/simulation/sim_eval.py:
  1. the three programs of best search score (heapq.nlargest(3) over the scores in sample order, the starting program
     among the candidates, a program without a score set to -1000000.0);
  2. each program applied one case at a time exactly as the task file's evaluate applies it (by_case, identifiers by
     position, the same JSON table into smoking_lib.read_table); gate E1: this path on the search's own years reproduces
     the recorded search score of every chosen program;
  3. the paper's SCM (smoking_lib.fit) on the program's columns over 1970 to 1988, the synthetic path of 1970 to 2000
     being the weights times the donors' observed cigsale; a program that raises is left out, as evaluation.ipynb's
     `except: continue`;
  4. the synthetic paths of the programs that ran averaged per year (np.mean over the programs).

Both arms are scored over the fit years (smoking_lib.insample_score, plan departure 4): the fit-years arm's searches in
LLMFE/logs/smoking_insample_<k>_<model> (cigsale only), the covariate arm's in LLMFE/logs/smoking_covariates_<k>_<model>
(the program also sees the four covariates, smoking_lib --covariates). E1 reproduces each chosen program's recorded score
with its own arm's input and score. An arm whose four folders are not all present is skipped and named in the log.

Writes predictions_smoking.csv (method, year, prediction), programs_smoking.csv, smoking_eval.log.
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
import smoking_lib as S  # noqa: E402

LOGS = HERE.parent / "LLMFE" / "logs"
MODELS = ["gpt-oss-120b", "DeepSeek-V4.1-Flash-thinking-low"]
SEARCHES = ["a", "b"]
FIRST = {"a": 1988, "b": 1985}                              # the task file's evaluate
PATH_YEARS = S.WINDOWS["final"][1]                          # 1970 to 2000
ARM = "LLM-FE"
# arm -> (log folder prefix, whether the program sees the covariates, the method name's prefix)
ARMS = {"insample": ("smoking_insample_", False, ARM + " fit-years score"),
        "covariates": ("smoking_covariates_", True, ARM + " fit-years score with covariates")}


def method_name(arm, model, k):
    return f"{ARMS[arm][2]}, {model}, search {k}"


def best_three(folder):
    """evaluation.ipynb cell 1, as sim_eval.best_three."""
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
        case = case.sort_values(["role", "unit_id", "year"], ascending=[False, True, True]).reset_index(drop=True)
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
    for arm_key, (prefix, cov, _) in ARMS.items():
        search_in = S.program_input("a", cov)
        final_in = S.program_input("final", cov)
        folders = [LOGS / f"{prefix}{k}_{m}" for m in MODELS for k in SEARCHES]
        if not all((f / "samples").is_dir() for f in folders):
            log.append(f"arm {arm_key} skipped: not all four search folders hold samples")
            continue
        for model in MODELS:
            for k in SEARCHES:
                folder = LOGS / f"{prefix}{k}_{model}"
                arm = method_name(arm_key, model, k)
                chosen, n_samples = best_three(folder)
                paths = []
                for d in chosen:
                    r = S.insample_score(apply_program(d["function"], search_in[search_in.year < FIRST[k]]), k, cov)
                    assert abs(-r["rmse"] - d["score"]) < 1e-9, (folder.name, d["sample_order"], r["rmse"], d["score"])
                    try:
                        res = S.fit(apply_program(d["function"], final_in), "final", cov)
                    except Exception as exc:                          # evaluation.ipynb: except: continue
                        log.append(f"{folder.name} sample {d['sample_order']} raised in the final window: {exc}")
                        picks.append({"arm": arm, "sample": d["sample_order"], "search_score": d["score"],
                                      "used": False, "n_predictors": None})
                        continue
                    picks.append({"arm": arm, "sample": d["sample_order"], "search_score": d["score"],
                                  "used": True, "n_predictors": res["n_predictors"]})
                    paths.append([res["pred"][t] for t in PATH_YEARS])
                log.append(f"E1 ok: {folder.name} ({n_samples} samples) best three "
                           f"{[d['sample_order'] for d in chosen]} reproduce their search scores "
                           f"{[round(d['score'], 6) for d in chosen]}")
                assert paths, arm
                mean = np.mean(np.array(paths), axis=0)
                for t, v in zip(PATH_YEARS, mean):
                    rows.append({"method": arm, "year": t, "prediction": float(v)})
    pd.DataFrame(rows).to_csv(HERE / "predictions_smoking.csv", index=False)
    pd.DataFrame(picks).to_csv(HERE / "programs_smoking.csv", index=False)
    (HERE / "smoking_eval.log").write_text("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
