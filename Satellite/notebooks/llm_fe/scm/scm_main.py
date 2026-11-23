"""scm_main — one LLM-FE search in front of Yujuan's SCM of notebook 15 on the notebook 10 monthly band features (plan of
2026-11-18). Runs in /data/wang/junh/envs/llmfe. Follows notebooks/llm_fe/shc/shc_main.py with her SCM in place of her SHC.

LLM-FE's pipeline.main is called as LLMFE/main.py calls it, with this folder's task file and column descriptions, the
training rows P01 to P08 of one sensor (every case: a target and its ten donors) as inputs, the band values of each row's
target in the same month as the prompt results, and max_sample_nums 100 (7 prompts of 3 programs). Her SCM runs in
/data/wang/junh/envs/satellite through scm_lib.py, whose paths reach the task file's evaluate as SCM_PYTHON and SCM_LIB.

    python scm_main.py --sensor S --score K --model M   the search; K is p09 (P09 from one fit on P01 to P08) or
                                                        p06p09 (P06 to P09 from one fit on P01 to P05); calls the model
                                                        through ARC (Jun runs it, ARC_LLM_API_KEY exported); logs to
                                                        LLMFE/logs/scm_<sensor>_<score>_<model>
    python scm_main.py --sensor S --start-only          S7 and S8, no model call
    python scm_main.py --sensor S --show-prompt --log-dir D   prints the first prompt of each kind a model would read, no call
"""
import argparse
import io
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
os.environ["SCM_PYTHON"] = SATELLITE_PYTHON
os.environ["SCM_LIB"] = str(HERE / "scm_lib.py")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from llmfe import buffer, code_manipulation, config, evaluator, pipeline, sampler  # noqa: E402

ID_COLUMNS = ["case_id", "site_id", "role", "period_id", "month"]
TRAIN = {"p09": [f"P{i:02d}" for i in range(1, 9)], "p06p09": [f"P{i:02d}" for i in range(1, 6)]}   # plan departure 4


def satellite(*args, stdin=None):
    out = subprocess.run([SATELLITE_PYTHON, str(HERE / "scm_lib.py"), *args], input=stdin, capture_output=True,
                         text=True, check=True)
    return json.loads(out.stdout)


def dataset(sensor, score):
    got = satellite("--input", sensor, "search")
    table = pd.DataFrame(got["table"]["data"], columns=got["table"]["columns"])
    return {"inputs": table, "outputs": np.array(got["results"], dtype=object),
            "is_cat": [c in ID_COLUMNS for c in table.columns], "is_regression": True, "sensor": sensor, "score": score}


def parts(sensor):
    spec = (HERE / f"specification_scm_{sensor}.txt").read_text(encoding="utf-8")
    meta = json.loads((HERE / f"metadata_scm_{sensor}.json").read_text(encoding="utf-8"))
    return spec, meta


def direct_score(sensor, score, table):
    """Minus the search score of a table, computed without LLM-FE."""
    got = satellite("--search-score", sensor, score, stdin=json.dumps({"columns": list(table.columns),
                                                                       "data": table.values.tolist()}))
    return -got["rmse"]


def apply_start(spec, table):
    """The task file's starting program applied one case at a time, as its evaluate applies a program, run here
    outside LLM-FE's sandbox."""
    ns = {"evaluate": types.SimpleNamespace(run=lambda f: f), "equation": types.SimpleNamespace(evolve=lambda f: f),
          "pd": pd}
    exec(spec[spec.index("@evaluate.run"):], ns)
    parts_ = []
    for _, case in table.groupby("case_id", sort=True):
        case = case.sort_values(["role", "site_id", "period_id"], ascending=[False, True, True]).reset_index(drop=True)
        out = ns["modify_features"](case.copy())
        assert len(out) == len(case)
        out = out.drop(columns=[c for c in ID_COLUMNS if c in out.columns]).reset_index(drop=True)
        parts_.append(pd.concat([case[ID_COLUMNS], out], axis=1))
    return pd.concat(parts_, ignore_index=True)


def start_only(sensor):
    spec, _ = parts(sensor)
    template = code_manipulation.text_to_program(spec)
    initial = template.get_function("modify_features").body
    _, program = evaluator._sample_to_program(initial, None, template, "modify_features")
    for score in TRAIN:
        ds = dataset(sensor, score)
        res, ok = evaluator.LocalSandbox().run(program, "evaluate", "modify_features", {"data": ds}, "data", 30)
        assert ok, "the starting program did not run"
        train = ds["inputs"][ds["inputs"].period_id.isin(TRAIN[score])].reset_index(drop=True)
        d = direct_score(sensor, score, apply_start(spec, train))
        assert abs(res[0] - d) < 1e-12, (res[0], d)
        her = direct_score(sensor, score, train)
        print(f"S7 ok: {sensor} {score} starting program score {res[0]:.6f} through LLM-FE's sandbox, direct {d:.6f}; "
              f"her SCM alone {her:.6f}")
    # S8: the task file's evaluate, run with a planted program, gives the program only the score's training months and
    # one case at a time
    for score, last in (("p09", "P08"), ("p06p09", "P05")):
        seen = []

        def planted(df):
            seen.append((df.period_id.max(), df.case_id.nunique(), len(df)))
            return df.copy()
        code = spec[spec.index("@evaluate.run"):]
        ns = {"evaluate": types.SimpleNamespace(run=lambda f: f), "equation": types.SimpleNamespace(evolve=lambda f: f),
              "pd": pd}
        exec(code, ns)
        ns["modify_features"] = planted
        ds = dataset(sensor, score)
        ns["evaluate"](ds)
        n_cases = ds["inputs"].case_id.nunique()
        assert all(c == 1 for _, c, _ in seen) and len(seen) == n_cases, (len(seen), n_cases)
        assert max(m for m, _, _ in seen) == last, (score, max(m for m, _, _ in seen))
        print(f"S8 ok: {sensor} {score} the task file's evaluate gives a program one case at a time, only P01 to {last} "
              f"({len(seen)} calls)")


def show_prompt(sensor, log_dir):
    spec, meta = parts(sensor)
    template = code_manipulation.text_to_program(spec)
    cfg = config.Config(use_api=True, api_model="shown-only")
    ds = dataset(sensor, "p09")
    db = buffer.ExperienceBuffer(cfg.experience_buffer, template, "modify_features", meta)
    ev = evaluator.Evaluator(db, template, "modify_features", "evaluate", {"data": ds}, timeout_seconds=30,
                             sandbox_class=evaluator.LocalSandbox)
    from llmfe import profile
    prof = profile.Profiler(log_dir)                # LLM-FE attaches a program's rows only when it logs
    ev.analyse(template.get_function("modify_features").body, island_id=None, version_generated=None,
               data_input=ds["inputs"], data_output=ds["outputs"], profiler=prof)
    llm = sampler.LocalLLM(cfg.samples_per_prompt)
    for kind in ("domain knowledge", "operators"):
        for s in range(200):                        # find a seed that draws this kind of prompt
            random.seed(s); np.random.seed(0)
            code = db.get_prompt().code
            if (kind == "operators") == ("<Operators>" in code):
                break
        print(f"\n######## first prompt, {kind} kind ########\n")
        print("\n".join([llm._instruction_prompt, code]))     # the string sampler._draw_samples_api sends (line 209)


def search(sensor, score, model):
    spec, meta = parts(sensor)
    class_config = config.ClassConfig(llm_class=sampler.LocalLLM, sandbox_class=evaluator.LocalSandbox)
    cfg = config.Config(use_api=True, api_model=model)
    pipeline.main(specification=spec, inputs={"data": dataset(sensor, score)}, config=cfg, meta_data=meta,
                  max_sample_nums=100, class_config=class_config, log_dir=f"./logs/scm_{sensor}_{score}_{model}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensor", required=True, choices=["sentinel1", "sentinel2"])
    ap.add_argument("--score", choices=list(TRAIN))
    ap.add_argument("--model")
    ap.add_argument("--start-only", action="store_true")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--log-dir")
    a = ap.parse_args()
    if a.start_only:
        return start_only(a.sensor)
    if a.show_prompt:
        if not a.log_dir:
            raise SystemExit("--show-prompt needs --log-dir, a folder outside the project for its throwaway log")
        return show_prompt(a.sensor, a.log_dir)
    if not (a.model and a.score):
        raise SystemExit("--model and --score are required for a search")
    search(a.sensor, a.score, a.model)


if __name__ == "__main__":
    main()
