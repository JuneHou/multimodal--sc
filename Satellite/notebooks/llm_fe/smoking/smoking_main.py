"""smoking_main -- one LLM-FE search in front of the SCM of Abadie, Diamond and Hainmueller (2010) on the smoking data,
feature arm: the paper's SCM through Synth on California and all 38 donor states refitted on the program's columns (plan
~/.claude/plans/llmfe-smoking-feature.md). Runs in /data/wang/junh/envs/llmfe. Follows
notebooks/llm_fe/simulation/sim_main.py, with the smoking data in place of her simulated panel.

LLM-FE's pipeline.main is called as LLMFE/main.py calls it, with this folder's task file and column descriptions, the rows
of the case (California and its 38 donor states) of 1970 to 1987 as inputs, California's cigsale in the same year as the
prompt results, and max_sample_nums 100 (7 prompts of 3 programs). The SCM runs through smoking_lib.py
(/data/wang/junh/envs/satellite) and smoking_fit.R (/data/wang/junh/envs/rsynth), whose paths reach the task file's
evaluate as SMOKING_PYTHON and SMOKING_LIB.

    python smoking_main.py --score K --model M   the search; K is a (fit and scored on 1970 to 1987) or b (1970 to
                                                 1984); calls the model through ARC (Jun runs it, ARC_LLM_API_KEY
                                                 exported); logs to LLMFE/logs/smoking_insample_<K>_<M>
    python smoking_main.py --start-only          the starting program through LLM-FE's sandbox against the direct score,
                                                 and the years a planted program sees, no model call
    python smoking_main.py --show-prompt --log-dir L   the first prompt of each kind a model would read, no call
    --arm insample (the default)                 the fit-years arm (plan departures 4 and 5): task file
                                                 specification_smoking_insample.txt, column descriptions
                                                 metadata_smoking.json, cigsale only
    --arm covariates                             the covariate arm (Jun 2026-12-08): task file
                                                 specification_smoking_covariates.txt, column descriptions
                                                 metadata_smoking_covariates.json, the program also sees lnincome, beer,
                                                 age15to24 and retprice; logs to LLMFE/logs/smoking_covariates_<K>_<M>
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
os.environ["SMOKING_PYTHON"] = SATELLITE_PYTHON
os.environ["SMOKING_LIB"] = str(HERE / "smoking_lib.py")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from llmfe import buffer, code_manipulation, config, evaluator, pipeline, sampler  # noqa: E402

ID_COLUMNS = ["case_id", "unit_id", "role", "year"]
FIRST = {"a": 1988, "b": 1985}
# arm -> (task file, column descriptions, log folder prefix, whether the program sees the covariates)
ARMS = {"insample": ("specification_smoking_insample.txt", "metadata_smoking.json", "smoking_insample_", False),
        "covariates": ("specification_smoking_covariates.txt", "metadata_smoking_covariates.json", "smoking_covariates_",
                       True)}
GATE = {"insample": "G7", "covariates": "G10"}


def cov_flag(arm):
    return ["--covariates"] if ARMS[arm][3] else []


def satellite(*args, stdin=None):
    out = subprocess.run([SATELLITE_PYTHON, str(HERE / "smoking_lib.py"), *args], input=stdin, capture_output=True,
                         text=True, check=True)
    return json.loads(out.stdout)


def dataset(score, arm):
    got = satellite("--input", "a", *cov_flag(arm))   # every row before 1988; search b keeps those before 1985
    table = pd.DataFrame(got["table"]["data"], columns=got["table"]["columns"])
    return {"inputs": table, "outputs": np.array(got["results"], dtype=object),
            "is_cat": [c in ID_COLUMNS for c in table.columns], "is_regression": True, "score": score}


def parts(arm):
    spec = (HERE / ARMS[arm][0]).read_text(encoding="utf-8")
    meta = json.loads((HERE / ARMS[arm][1]).read_text(encoding="utf-8"))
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
        case = case.sort_values(["role", "unit_id", "year"], ascending=[False, True, True]).reset_index(drop=True)
        out = ns["modify_features"](case.copy())
        assert len(out) == len(case)
        out = out.drop(columns=[c for c in ID_COLUMNS if c in out.columns]).reset_index(drop=True)
        parts_.append(pd.concat([case[ID_COLUMNS], out], axis=1))
    return pd.concat(parts_, ignore_index=True)


def direct_score(score, table, arm):
    d = table.to_dict(orient="split")
    got = satellite("--insample-score", score, *cov_flag(arm),
                    stdin=json.dumps({"columns": list(d["columns"]), "data": d["data"]}))
    return -got["rmse"]


def start_only(arm):
    spec, _ = parts(arm)
    template = code_manipulation.text_to_program(spec)
    initial = template.get_function("modify_features").body
    _, program = evaluator._sample_to_program(initial, None, template, "modify_features")
    for score in FIRST:
        ds = dataset(score, arm)
        res, ok = evaluator.LocalSandbox().run(program, "evaluate", "modify_features", {"data": ds}, "data", 120)
        assert ok, "the starting program did not run"
        train = ds["inputs"][ds["inputs"].year < FIRST[score]].reset_index(drop=True)
        d = direct_score(score, apply_start(spec, train), arm)
        assert abs(res[0] - d) < 1e-12, (res[0], d)
        print(f"{GATE[arm]} ok ({arm}): search {score} starting program score {res[0]:.6f} through LLM-FE's sandbox, direct {d:.6f}")
    for score in FIRST:
        seen = []
        ns = task_namespace(spec)

        def planted(df):
            seen.append((int(df.year.max()), df.case_id.nunique(), df.unit_id.nunique(),
                         tuple(c for c in df.columns if c not in ID_COLUMNS)))
            return df.copy()
        ns["modify_features"] = planted
        ns["evaluate"](dataset(score, arm))
        assert all(c == 1 for _, c, _, _ in seen) and max(m for m, _, _, _ in seen) < FIRST[score], seen
        print(f"{GATE[arm]} ok ({arm}): search {score}: a planted program sees one case of {seen[0][2]} states, years up "
              f"to {max(m for m, _, _, _ in seen)}, all before {FIRST[score]}, columns {list(seen[0][3])} "
              f"({len(seen)} calls)")


def show_prompt(log_dir, arm):
    spec, meta = parts(arm)
    template = code_manipulation.text_to_program(spec)
    cfg = config.Config(use_api=True, api_model="shown-only")
    ds = dataset("a", arm)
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


def search(score, model, arm):
    # Without the key no model can be called: stop before LLM-FE creates the log folder, so nothing is written and
    # run_smoking_searches.sh runs this search the next time (the key's value is never read here, only whether it is set)
    if not os.environ.get("ARC_LLM_API_KEY"):
        raise SystemExit("no ARC key: export ARC_LLM_API_KEY in your shell, then rerun (nothing written)")
    spec, meta = parts(arm)
    class_config = config.ClassConfig(llm_class=sampler.LocalLLM, sandbox_class=evaluator.LocalSandbox)
    cfg = config.Config(use_api=True, api_model=model)
    pipeline.main(specification=spec, inputs={"data": dataset(score, arm)}, config=cfg, meta_data=meta,
                  max_sample_nums=100, class_config=class_config, log_dir=f"./logs/{ARMS[arm][2]}{score}_{model}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", choices=list(FIRST))
    ap.add_argument("--model")
    ap.add_argument("--start-only", action="store_true")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--log-dir")
    ap.add_argument("--arm", choices=list(ARMS), default="insample")
    a = ap.parse_args()
    if a.start_only:
        return start_only(a.arm)
    if a.show_prompt:
        if not a.log_dir:
            raise SystemExit("--show-prompt needs --log-dir, a folder outside the project for its throwaway log")
        return show_prompt(a.log_dir, a.arm)
    if not (a.model and a.score):
        raise SystemExit("--model and --score are required for a search")
    search(a.score, a.model, a.arm)


if __name__ == "__main__":
    main()
