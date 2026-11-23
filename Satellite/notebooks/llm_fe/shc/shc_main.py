"""shc_main — one LLM-FE search in front of Yujuan's notebook 10 SHC (plan of 2026-11-18). Runs in /data/wang/junh/envs/llmfe.

LLM-FE's pipeline.main is called as LLMFE/main.py calls it, with this folder's task file and column descriptions, the
training rows P01 to P08 of one sensor as inputs and the following month's band values as the prompt results, and
max_sample_nums 100 (7 prompts of 3 programs). Her check runs in /data/wang/junh/envs/satellite through
shc_lib.py, whose paths reach the task file's evaluate as the environment variables SHC_PYTHON and SHC_LIB.

    python shc_main.py --sensor S --model M      the search; calls the model through ARC (Jun runs it, ARC_LLM_API_KEY
                                                 exported); logs to LLMFE/logs/shc_<sensor>_<model>
    python shc_main.py --sensor S --start-only   H4: the starting program through LLM-FE's sandbox, no model call
    python shc_main.py --sensor S --show-prompt --log-dir D   the first prompt of each kind a model would read,
                                                 no model call; D takes LLM-FE's throwaway log
"""
import argparse
import io
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LLMFE = HERE.parent / "LLMFE"
SATELLITE_PYTHON = "/data/wang/junh/envs/satellite/bin/python"
os.chdir(LLMFE)                     # LLM-FE reads prompts/ relative to its own folder
sys.path.insert(0, str(LLMFE))
os.environ["SHC_PYTHON"] = SATELLITE_PYTHON
os.environ["SHC_LIB"] = str(HERE / "shc_lib.py")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from llmfe import buffer, code_manipulation, config, evaluator, pipeline, sampler  # noqa: E402


def satellite(*args, stdin=None):
    out = subprocess.run([SATELLITE_PYTHON, str(HERE / "shc_lib.py"), *args], input=stdin, capture_output=True,
                         text=True, check=True)
    return json.loads(out.stdout)


def dataset(sensor):
    got = satellite("--input", sensor, "search")
    table = pd.read_json(io.StringIO(json.dumps(got["table"])), orient="split", dtype=False)
    return {"inputs": table, "outputs": np.array(got["results"], dtype=object),
            "is_cat": [c in ("site_id", "period_id", "month") for c in table.columns], "is_regression": True,
            "sensor": sensor}


def parts(sensor):
    spec = (HERE / f"specification_shc_{sensor}.txt").read_text(encoding="utf-8")
    meta = json.loads((HERE / f"metadata_shc_{sensor}.json").read_text(encoding="utf-8"))
    return spec, meta


def start_only(sensor):
    spec, _ = parts(sensor)
    template = code_manipulation.text_to_program(spec)
    initial = template.get_function("modify_features").body
    _, program = evaluator._sample_to_program(initial, None, template, "modify_features")
    ds = dataset(sensor)
    res, ok = evaluator.LocalSandbox().run(program, "evaluate", "modify_features", {"data": ds}, "data", 30)
    assert ok, "the starting program did not run"
    direct = satellite("--check", sensor, "search", stdin=ds["inputs"].to_json(orient="split", double_precision=15))
    d = abs(res[0] - (-direct["mean_score"]))
    assert d < 1e-12, d
    print(f"H4 ok: {sensor} starting program score {res[0]:.6f} through LLM-FE's sandbox, direct {-direct['mean_score']:.6f}")


def show_prompt(sensor, log_dir):
    spec, meta = parts(sensor)
    template = code_manipulation.text_to_program(spec)
    cfg = config.Config(use_api=True, api_model="shown-only")
    ds = dataset(sensor)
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
        print("\n".join([llm._instruction_prompt, code]))


def search(sensor, model):
    spec, meta = parts(sensor)
    class_config = config.ClassConfig(llm_class=sampler.LocalLLM, sandbox_class=evaluator.LocalSandbox)
    cfg = config.Config(use_api=True, api_model=model)
    pipeline.main(specification=spec, inputs={"data": dataset(sensor)}, config=cfg, meta_data=meta,
                  max_sample_nums=100, class_config=class_config, log_dir=f"./logs/shc_{sensor}_{model}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensor", required=True, choices=["sentinel1", "sentinel2"])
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
    if not a.model:
        raise SystemExit("--model is required for a search")
    search(a.sensor, a.model)


if __name__ == "__main__":
    main()
