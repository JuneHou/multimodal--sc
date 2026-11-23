"""hls_main — one LLM-FE search in front of Yujuan's HLS SCM (her augsynth call of notebooks/HLS/02_ascm_hls_2y.R) on the
HLS monthly NDVI of the 15 Helene targets (plan of 2026-11-19). Runs in /data/wang/junh/envs/llmfe. Follows
notebooks/llm_fe/scm/scm_main.py with her HLS SCM in place of her notebook 15 SCM.

LLM-FE's pipeline.main is called as LLMFE/main.py calls it, with this folder's task file and column descriptions, the rows
of every case (a target and its donors) before 2024-06 as inputs, the NDVI of each row's target in the same month as
the prompt results, and max_sample_nums 100 (7 prompts of 3 programs). Her SCM runs through hls_lib.py
(/data/wang/junh/envs/satellite) and hls_fit.R (/data/wang/junh/envs/rsynth), whose paths reach the task file's
evaluate as HLS_PYTHON and HLS_LIB.

    python hls_main.py --score K --model M     the search; K is a (2024-06 from the months before) or b (2024-03 to
                                               2024-06 from the months before 2024-03); calls the model through ARC
                                               (Jun runs it, ARC_LLM_API_KEY exported); logs to LLMFE/logs/hls_<K>_<M>
    python hls_main.py --start-only            the starting program through LLM-FE's sandbox against the direct score,
                                               and the months a planted program sees, no model call
    python hls_main.py --show-prompt --log-dir D   the first prompt of each kind a model would read, no call
Add --pool to any of these for donor selection (plan of 2026-11-20): the task file specification_hls_pool.txt and
metadata_hls_pool.json, the target and every candidate as input, logs to LLMFE/logs/hls_pool_<K>_<M>.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LLMFE = HERE.parent / "LLMFE"
SATELLITE_PYTHON = "/data/wang/junh/envs/satellite/bin/python"
os.chdir(LLMFE)                     # LLM-FE reads prompts/ relative to its own folder
sys.path.insert(0, str(LLMFE))
os.environ["HLS_PYTHON"] = SATELLITE_PYTHON
os.environ["HLS_LIB"] = str(HERE / "hls_lib.py")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from llmfe import buffer, code_manipulation, config, evaluator, pipeline, sampler  # noqa: E402

ID_COLUMNS = ["case_id", "site_id", "role", "month"]
FIRST = {"a": "2024-06", "b": "2024-03"}


def satellite(*args, stdin=None):
    out = subprocess.run([SATELLITE_PYTHON, str(HERE / "hls_lib.py"), *args], input=stdin, capture_output=True,
                         text=True, check=True)
    return json.loads(out.stdout)


POOL = "--pool" in sys.argv


def dataset(score):
    got = satellite("--input-pool" if POOL else "--input", "a")   # every row before 2024-06; search b keeps those before 2024-03
    table = pd.DataFrame(got["table"]["data"], columns=got["table"]["columns"])
    return {"inputs": table, "outputs": np.array(got["results"], dtype=object),
            "is_cat": [c in ID_COLUMNS for c in table.columns], "is_regression": True, "score": score}


def parts():
    tag = "_pool" if POOL else ""
    spec = (HERE / f"specification_hls{tag}.txt").read_text(encoding="utf-8")
    meta = json.loads((HERE / f"metadata_hls{tag}.json").read_text(encoding="utf-8"))
    return spec, meta


def task_namespace(spec):
    ns = {"evaluate": types.SimpleNamespace(run=lambda f: f), "equation": types.SimpleNamespace(evolve=lambda f: f),
          "pd": pd, "np": np}
    exec(spec[spec.index("@evaluate.run"):], ns)
    return ns


def apply_start(spec, table):
    """The task file's starting program applied one case at a time, as its evaluate applies a program."""
    ns, parts_ = task_namespace(spec), []
    for _, case in table.groupby("case_id", sort=True):
        case = case.sort_values(["role", "site_id", "month"], ascending=[False, True, True]).reset_index(drop=True)
        out = ns["modify_features"](case.copy())
        assert len(out) == len(case)
        out = out.drop(columns=[c for c in ID_COLUMNS if c in out.columns]).reset_index(drop=True)
        parts_.append(pd.concat([case[ID_COLUMNS], out], axis=1))
    return pd.concat(parts_, ignore_index=True)


def direct_score(score, table):
    d = table.to_dict(orient="split")
    got = satellite("--search-score-pool" if POOL else "--search-score", score,
                    stdin=json.dumps({"columns": list(d["columns"]), "data": d["data"]}))
    return -got["rmse"]


def start_only():
    spec, _ = parts()
    template = code_manipulation.text_to_program(spec)
    initial = template.get_function("modify_features").body
    _, program = evaluator._sample_to_program(initial, None, template, "modify_features")
    for score in FIRST:
        ds = dataset(score)
        res, ok = evaluator.LocalSandbox().run(program, "evaluate", "modify_features", {"data": ds}, "data", 120)
        assert ok, "the starting program did not run"
        train = ds["inputs"][ds["inputs"].month < FIRST[score]].reset_index(drop=True)
        d = direct_score(score, apply_start(spec, train))
        assert abs(res[0] - d) < 1e-12, (res[0], d)
        print(f"S7 ok: search {score} starting program score {res[0]:.6f} through LLM-FE's sandbox, direct {d:.6f}")
    for score in FIRST:
        seen = []
        ns = task_namespace(spec)

        def planted(df):
            seen.append((df.month.max(), df.case_id.nunique()))
            return df.copy()
        ns["modify_features"] = planted
        ns["evaluate"](dataset(score))
        assert all(c == 1 for _, c in seen) and max(m for m, _ in seen) < FIRST[score], seen[:3]
        print(f"S8 ok: search {score}: one case at a time, only months before {FIRST[score]} ({len(seen)} calls)")


def show_prompt(log_dir):
    spec, meta = parts()
    template = code_manipulation.text_to_program(spec)
    cfg = config.Config(use_api=True, api_model="shown-only")
    ds = dataset("a")
    db = buffer.ExperienceBuffer(cfg.experience_buffer, template, "modify_features", meta)
    ev = evaluator.Evaluator(db, template, "modify_features", "evaluate", {"data": ds}, timeout_seconds=120,
                             sandbox_class=evaluator.LocalSandbox)
    from llmfe import profile
    prof = profile.Profiler(log_dir)
    ev.analyse(template.get_function("modify_features").body, island_id=None, version_generated=None,
               data_input=ds["inputs"], data_output=ds["outputs"], profiler=prof)
    llm = sampler.LocalLLM(cfg.samples_per_prompt)
    for kind in ("domain knowledge", "operators"):
        for s in range(200):
            random.seed(s); np.random.seed(0)
            code = db.get_prompt().code
            if (kind == "operators") == ("<Operators>" in code):
                break
        print(f"\n######## first prompt, {kind} kind ########\n")
        print("\n".join([llm._instruction_prompt, code]))


def search(score, model):
    spec, meta = parts()
    class_config = config.ClassConfig(llm_class=sampler.LocalLLM, sandbox_class=evaluator.LocalSandbox)
    cfg = config.Config(use_api=True, api_model=model)
    pipeline.main(specification=spec, inputs={"data": dataset(score)}, config=cfg, meta_data=meta,
                  max_sample_nums=100, class_config=class_config,
                  log_dir=f"./logs/hls_{'pool_' if POOL else ''}{score}_{model}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", choices=list(FIRST))
    ap.add_argument("--model")
    ap.add_argument("--start-only", action="store_true")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--log-dir")
    ap.add_argument("--pool", action="store_true")
    a = ap.parse_args()
    if a.start_only:
        return start_only()
    if a.show_prompt:
        if not a.log_dir:
            raise SystemExit("--show-prompt needs --log-dir, a folder outside the project for its throwaway log")
        return show_prompt(a.log_dir)
    if not (a.model and a.score):
        raise SystemExit("--model and --score are required for a search")
    search(a.score, a.model)


if __name__ == "__main__":
    main()
