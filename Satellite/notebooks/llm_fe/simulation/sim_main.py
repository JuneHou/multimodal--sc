"""sim_main -- one LLM-FE search in front of Yujuan's SCM on her simulated data (README Section 3, mc_evaluation_r.R),
feature arm: her SCM on the treated unit and all 29 donors refitted on the program's columns (plan
~/.claude/plans/llmfe-simulation-donor-choice.md). Runs in /data/wang/junh/envs/llmfe. Follows
notebooks/llm_fe/hls/hls_main.py without --pool, with her simulated panel in place of the HLS panel.

LLM-FE's pipeline.main is called as LLMFE/main.py calls it, with this folder's task file and column descriptions, the rows
of the case (the treated unit and its 29 donors) of periods 1 to 39 as inputs, the treated unit's Y_observed in the same
period as the prompt results, and max_sample_nums 100 (7 prompts of 3 programs). Her SCM runs through sim_lib.py
(/data/wang/junh/envs/satellite) and sim_fit.R (/data/wang/junh/envs/rsynth), whose paths reach the task file's
evaluate as SIM_PYTHON and SIM_LIB.

    python sim_main.py --dgp D --score K --model M   the search; D is dgp1 or dgp2, K is a (period 40 from the periods
                                                     before) or b (37 to 40 from the periods before 37); calls the model
                                                     through ARC (Jun runs it, ARC_LLM_API_KEY exported); logs to
                                                     LLMFE/logs/sim_<D>_<K>_<M>
    python sim_main.py --start-only                  the starting program through LLM-FE's sandbox against the direct
                                                     score, and the periods a planted program sees, no model call
    python sim_main.py --show-prompt --dgp D --log-dir L   the first prompt of each kind a model would read, no call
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
os.environ["SIM_PYTHON"] = SATELLITE_PYTHON
os.environ["SIM_LIB"] = str(HERE / "sim_lib.py")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from llmfe import buffer, code_manipulation, config, evaluator, pipeline, sampler  # noqa: E402

ID_COLUMNS = ["case_id", "unit_id", "role", "period"]
FIRST = {"a": 40, "b": 37}
DGPS = ("dgp1", "dgp2")


def satellite(*args, stdin=None):
    out = subprocess.run([SATELLITE_PYTHON, str(HERE / "sim_lib.py"), *args], input=stdin, capture_output=True,
                         text=True, check=True)
    return json.loads(out.stdout)


def dataset(dgp, score):
    got = satellite("--input", dgp, "a")   # every row before period 40; search b keeps those before 37
    table = pd.DataFrame(got["table"]["data"], columns=got["table"]["columns"])
    return {"inputs": table, "outputs": np.array(got["results"], dtype=object),
            "is_cat": [c in ID_COLUMNS for c in table.columns], "is_regression": True, "score": score, "dgp": dgp}


def parts():
    spec = (HERE / "specification_sim.txt").read_text(encoding="utf-8")
    meta = json.loads((HERE / "metadata_sim.json").read_text(encoding="utf-8"))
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
        case = case.sort_values(["role", "unit_id", "period"], ascending=[False, True, True]).reset_index(drop=True)
        out = ns["modify_features"](case.copy())
        assert len(out) == len(case)
        out = out.drop(columns=[c for c in ID_COLUMNS if c in out.columns]).reset_index(drop=True)
        parts_.append(pd.concat([case[ID_COLUMNS], out], axis=1))
    return pd.concat(parts_, ignore_index=True)


def direct_score(dgp, score, table):
    d = table.to_dict(orient="split")
    got = satellite("--search-score", dgp, score, stdin=json.dumps({"columns": list(d["columns"]), "data": d["data"]}))
    return -got["rmse"]


def start_only():
    spec, _ = parts()
    template = code_manipulation.text_to_program(spec)
    initial = template.get_function("modify_features").body
    _, program = evaluator._sample_to_program(initial, None, template, "modify_features")
    for dgp in DGPS:
        for score in FIRST:
            ds = dataset(dgp, score)
            res, ok = evaluator.LocalSandbox().run(program, "evaluate", "modify_features", {"data": ds}, "data", 120)
            assert ok, "the starting program did not run"
            train = ds["inputs"][ds["inputs"].period < FIRST[score]].reset_index(drop=True)
            d = direct_score(dgp, score, apply_start(spec, train))
            assert abs(res[0] - d) < 1e-12, (res[0], d)
            print(f"G3 ok: {dgp} search {score} starting program score {res[0]:.6f} through LLM-FE's sandbox, "
                  f"direct {d:.6f}")
    for dgp in DGPS:
        for score in FIRST:
            seen = []
            ns = task_namespace(spec)

            def planted(df):
                seen.append((int(df.period.max()), df.case_id.nunique(), df.unit_id.nunique()))
                return df.copy()
            ns["modify_features"] = planted
            ns["evaluate"](dataset(dgp, score))
            assert all(c == 1 for _, c, _ in seen) and max(m for m, _, _ in seen) < FIRST[score], seen
            print(f"G2 ok: {dgp} search {score}: a planted program sees one case of {seen[0][2]} units, periods up to "
                  f"{max(m for m, _, _ in seen)}, all before {FIRST[score]} ({len(seen)} calls)")


def show_prompt(dgp, log_dir):
    spec, meta = parts()
    template = code_manipulation.text_to_program(spec)
    cfg = config.Config(use_api=True, api_model="shown-only")
    ds = dataset(dgp, "a")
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


def search(dgp, score, model):
    # Without the key no model can be called: stop before LLM-FE creates the log folder, so nothing is written and
    # run_sim_searches.sh runs this search the next time (the key's value is never read here, only whether it is set)
    if not os.environ.get("ARC_LLM_API_KEY"):
        raise SystemExit("no ARC key: export ARC_LLM_API_KEY in your shell, then rerun (nothing written)")
    spec, meta = parts()
    class_config = config.ClassConfig(llm_class=sampler.LocalLLM, sandbox_class=evaluator.LocalSandbox)
    cfg = config.Config(use_api=True, api_model=model)
    pipeline.main(specification=spec, inputs={"data": dataset(dgp, score)}, config=cfg, meta_data=meta,
                  max_sample_nums=100, class_config=class_config, log_dir=f"./logs/sim_{dgp}_{score}_{model}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dgp", choices=list(DGPS))
    ap.add_argument("--score", choices=list(FIRST))
    ap.add_argument("--model")
    ap.add_argument("--start-only", action="store_true")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--log-dir")
    a = ap.parse_args()
    if a.start_only:
        return start_only()
    if a.show_prompt:
        if not (a.log_dir and a.dgp):
            raise SystemExit("--show-prompt needs --dgp and --log-dir, a folder outside the project for its throwaway log")
        return show_prompt(a.dgp, a.log_dir)
    if not (a.model and a.score and a.dgp):
        raise SystemExit("--dgp, --model and --score are required for a search")
    search(a.dgp, a.score, a.model)


if __name__ == "__main__":
    main()
