"""scm_eval — the final check of the LLM-FE searches in front of Yujuan's SCM of notebook 15 (plan of 2026-11-18,
decision "final prediction of a model"). No model call. Runs in /data/wang/junh/envs/satellite:  python scm_eval.py

For each model, sensor and search score (a = p09, b = p06p09):
  1. the three programs of best search score, as LLM-FE's evaluation.ipynb (cell 1) takes them: heapq.nlargest(3) over
     the scores of samples_<n>.json in sample order, the starting program (sample 0) among the candidates, a program
     without a score never taken (its score set to -1000000.0);
  2. each program applied to P01 to P09 one case at a time, exactly as the task file's evaluate applies it (by_case,
     identifiers by position, the same JSON pipe into scm_lib.read_table); gate E1: the same path on the search's own
     training months reproduces the recorded search score of every chosen program;
  3. her SCM (scm_lib.run_check, window final) fitted on the program's columns on P01 to P09, predicting her bands at
     P10; a program that raises is left out of the average, as evaluation.ipynb's `except: continue`;
  4. the predictions of the programs averaged per cell and band, as evaluation.ipynb averages them (np.mean over the
     candidates).
Every method is scored against one comparison target (Jun 2026-11-19: "i need see the comparison target which exactly
same for all"): the observed P10 value of each target band and the variance (ddof 1) of that band over P01 to P09, both
from her notebook 15 loader's values (her_panel.csv), written once to target_P10.csv. Methods: her SCM (gate E2: equal
to her_scm_P10.csv), the four LLM-FE arms, and her notebook 10 SHC run on these cells by her code (lb_her_run.heldout_cell,
gate E4: within 4.2e-07 of her 27 printed per-cell values). Her SHC predicts from the target's own months alone, the
others also from the donors' P10.

Writes target_P10.csv and results_P10.csv (one row per method, sensor, cell and band). compare_P10.py scores them beside
every other method of the Satellite folder that predicted these cells and writes the comparison.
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
import scm_lib as S  # noqa: E402

LOGS = HERE.parent / "LLMFE/logs"
LB = HERE.parents[1] / "llm_band_sc"
MODELS = ["gpt-oss-120b", "DeepSeek-V4.1-Flash-thinking-low"]
SENSORS = ["sentinel1", "sentinel2"]
SCORES = {"p09": "a", "p06p09": "b"}
TRAIN = {"p09": S.PERIODS[:8], "p06p09": S.PERIODS[:5]}
NAME = {"sentinel1": "Sentinel-1", "sentinel2": "Sentinel-2"}


def best_three(folder):
    """evaluation.ipynb cell 1: the scores in sample order, None set to max_score (-1000000.0), heapq.nlargest(3)."""
    s = {}
    for f in glob.glob(str(folder / "samples" / "samples_*.json")):
        d = json.load(open(f))
        s[d["sample_order"]] = d
    order = sorted(s)
    data = [-1000000.0 if s[k]["score"] is None else s[k]["score"] for k in order]
    picked = heapq.nlargest(3, range(len(data)), key=data.__getitem__)
    return [s[order[i]] for i in picked], {k: s[k]["score"] for k in order}


def plain(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    return v


def apply_program(function_text, rows):
    """The task file's evaluate (by_case and the pipe) on the given rows, outside LLM-FE's sandbox."""
    ns = {"pd": pd, "np": np}
    exec(function_text, ns)
    ids = S.ID_COLUMNS
    parts = []
    for _, case in rows.groupby("case_id", sort=True):
        case = case.sort_values(["role", "site_id", "period_id"], ascending=[False, True, True]).reset_index(drop=True)
        out = ns["modify_features"](case.copy())
        if len(out) != len(case):
            raise ValueError("the program returned a different number of rows")
        out = out.drop(columns=[c for c in ids if c in out.columns]).reset_index(drop=True)
        parts.append(pd.concat([case[ids], out], axis=1))
    X = pd.concat(parts, ignore_index=True)
    d = X.to_dict(orient="split")
    table = {"columns": [str(c) for c in d["columns"]], "data": [[plain(v) for v in row] for row in d["data"]]}
    return S.read_table(json.dumps(table))


def cell_rows(result):
    return {(c["site_id"], r["band"]): r for c in result["cells"] for r in c["rows"]}


def shc_predictions():
    """Her notebook 10 SHC run on these cells (notebooks/llm_band_sc/lb_her_run.heldout_cell, her code unchanged, which
    gives her 27 printed per-cell values within 4.2e-07): its prediction of every band at P10."""
    sys.path.insert(0, str(LB))
    import lb_her_panel
    import lb_her_run
    panel = lb_her_panel.her_feature_panel(S.lb_lib.FEATURES_CSV)
    out = {}
    for sensor in SENSORS:
        for site in sorted(panel.loc[panel.sensor == sensor, "site_id"].unique()):
            r = lb_her_run.heldout_cell(panel, sensor, site)
            for _, b in r["results"].iterrows():
                out[(sensor, site, b["band"])] = float(b["synthetic_P10"])
    return out


def main():
    her = pd.read_csv(HERE / "her_scm_P10.csv", float_precision="round_trip")   # as gate P3 reads it
    her_key = {(r.sensor, r.site_id, r.band): r for r in her.itertuples()}
    target, preds, picks, log = {}, {}, [], []
    for sensor in SENSORS:
        final_in = S.program_input(sensor, "final")
        search_in = S.program_input(sensor, "search")
        # her SCM alone, gate E2; its rows give the one comparison target every method is scored against
        own = S.run_check(final_in, sensor, "final")
        assert not own["skipped"]
        own_rows = cell_rows(own)
        for (t, b), r in own_rows.items():
            assert r["synthetic"] == her_key[(sensor, t, b)].synthetic, (sensor, t, b)
            target[(sensor, t, b)] = {"observed": r["actual"], "variance": r["training_variance"]}
            preds.setdefault("her SCM, notebook 15 code", {})[(sensor, t, b)] = r["synthetic"]
        keys = sorted(own_rows)
        log.append(f"E2 ok: {sensor} her SCM through scm_eval equals her_scm_P10.csv in all {len(keys)} cell bands")
        for model in MODELS:
            for score in SCORES:
                folder = LOGS / f"scm_{sensor}_{score}_{model}"
                chosen, _ = best_three(folder)
                arm = f"LLM-FE {model}, search {SCORES[score]}"
                runs = []
                for d in chosen:
                    # gate E1: the search score again, through this file's application path
                    train_rows = search_in[search_in.period_id.isin(TRAIN[score])]
                    r = S.search_score(apply_program(d["function"], train_rows), sensor, score)
                    assert not r["skipped"] and not r["unscored"]
                    assert abs(-r["rmse"] - d["score"]) < 1e-9, (folder.name, d["sample_order"], r["rmse"], d["score"])
                    try:
                        res = S.run_check(apply_program(d["function"], final_in), sensor, "final")
                    except Exception as exc:                          # evaluation.ipynb: except: continue
                        log.append(f"{folder.name} sample {d['sample_order']} raised at P10: {exc}")
                        picks.append({"sensor": sensor, "model": model, "search": SCORES[score],
                                      "sample": d["sample_order"], "search_score": d["score"], "used": False})
                        continue
                    picks.append({"sensor": sensor, "model": model, "search": SCORES[score],
                                  "sample": d["sample_order"], "search_score": d["score"], "used": True})
                    assert not res["skipped"], (folder.name, d["sample_order"], res["skipped"])
                    runs.append(cell_rows(res))
                log.append(f"E1 ok: {folder.name} samples {[d['sample_order'] for d in chosen]} reproduce their "
                           f"search scores {[round(d['score'], 6) for d in chosen]}")
                for k in keys:
                    got = [p[k] for p in runs]
                    assert all(g["actual"] == target[(sensor,) + k]["observed"] for g in got)
                    preds.setdefault(arm, {})[(sensor,) + k] = float(np.mean([g["synthetic"] for g in got]))
    preds["her SHC, notebook 10 code"] = shc_predictions()
    # every method predicts exactly the cells and bands of the one comparison target
    for m, p in preds.items():
        assert set(p) == set(target), m
    log.append(f"E3 ok: all {len(preds)} methods predict the same {len(target)} cell bands, scored against one target")
    rows = []
    for m, p in preds.items():
        for (s, t, b), y in target.items():
            if (s, t, b) not in p:
                continue
            err = y["observed"] - p[(s, t, b)]
            var = y["variance"]
            rows.append({"method": m, "sensor": s, "site_id": t, "band": b, "observed": y["observed"],
                         "prediction": p[(s, t, b)], "error": err, "squared_error": err ** 2,
                         "variance_P01_P09": var,
                         "standardized_sq_error": err ** 2 / var if var > S.lb_lib.SD_TOL else np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "results_P10.csv", index=False, float_format="%.17g")
    pd.DataFrame([{"sensor": s, "site_id": t, "band": b, **v} for (s, t, b), v in sorted(target.items())]).to_csv(
        HERE / "target_P10.csv", index=False, float_format="%.17g")
    # her SHC scored this way against her 27 printed per-cell values
    printed = pd.read_csv(S.lb_lib.HER10_SITES)
    shc = res[res.method == "her SHC, notebook 10 code"].groupby(["sensor", "site_id"]).standardized_sq_error.mean()
    d = max(abs(shc[(r.sensor, r.site_id)] - r.her_joint_validation_nmse) for r in printed.itertuples())
    log.append(f"E4: her SHC scored against the one target vs her 27 printed per-cell values, max |d| = {d:.2g}")
    print("\n".join(log))
    print("\nprograms averaged per arm")
    print(pd.DataFrame(picks).to_string(index=False))


if __name__ == "__main__":
    main()
