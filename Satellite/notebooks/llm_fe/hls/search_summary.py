"""search_summary -- the eight HLS LLM-FE searches as the adoption report states them: programs written, programs scored,
programs scoring better than the starting program, the starting and best search scores, and why each unscored program
of the four searches with her donors got no score (replayed here with no model call: the program applied as the task
file's evaluate applies it, then hls_lib.search_score). Jun 2026-11-23: "can you generate a report of LLM-FE Adoption?".
Runs in /data/wang/junh/envs/satellite:  python search_summary.py
Writes search_summary.csv, search_summary.log and the registry rows between <!-- HLS search rows begin --> and
<!-- HLS search rows end --> in ../NUMBERS.md.
"""
import collections
import glob
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hls_eval as E  # noqa: E402
import hls_lib as H  # noqa: E402

FIRST = {"a": "2024-06", "b": "2024-03"}
DATE = "2026-11-23"


def reason(exc, where):
    msg = str(exc)
    if where == "program":
        return "the program's own code failed"
    if "no finite" in msg:
        return "the fit returned no finite prediction"
    if "incorrect number of dimensions" in msg:
        return "augsynth stopped with incorrect number of dimensions"
    return "other fit error: " + msg[-120:]


def main():
    rows, reasons, log, reg = [], collections.Counter(), [], []
    inputs = {"her": H.program_input("a"), "pool": H.program_input("a", pool=True)}
    for kind, pre in (("her", "hls"), ("pool", "hls_pool")):
        for model in E.MODELS:
            for k in E.SEARCHES:
                folder = E.LOGS / f"{pre}_{k}_{model}"
                S = {}
                for f in glob.glob(str(folder / "samples" / "samples_*.json")):
                    d = json.load(open(f))
                    S[d["sample_order"]] = d
                start = S[0]["score"]
                progs = [d for o, d in S.items() if o != 0]
                scored = [d["score"] for d in progs if d["score"] is not None]
                rows.append({"donors": kind, "model": model, "search": k, "programs": len(progs),
                             "scored": len(scored), "better_than_start": sum(s > start for s in scored),
                             "start_score": start, "best_score": max(scored)})
                if kind != "her":
                    continue
                X = inputs["her"][inputs["her"].month < FIRST[k]]
                for d in progs:
                    if d["score"] is not None:
                        continue
                    try:
                        Y = E.apply_program(d["function"], X)
                    except Exception as exc:
                        r = reason(exc, "program")
                    else:
                        try:
                            H.search_score(Y, k)
                            r = "scored when replayed"
                        except Exception as exc:
                            r = reason(exc, "fit")
                    reasons[r] += 1
                    log.append(f"{folder.name} sample {d['sample_order']}: {r}")
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "search_summary.csv", index=False)
    summary = t.to_string(index=False) + "\n\nunscored programs of the four searches with her donors:\n" + \
        "\n".join(f"  {n}  {r}" for r, n in reasons.most_common()) + "\n\n" + "\n".join(log)
    (HERE / "search_summary.log").write_text(summary + "\n")
    print(summary)

    src = str(HERE / "search_summary.csv")
    her, pool = t[t.donors == "her"], t[t.donors == "pool"]
    for name, df in (("her", her), ("pool", pool)):
        reg.append((f"hls_srch_{name}_programs", str(int(df.programs.sum())), f"programs written, four searches, {name} donors",
                    src, "sum over searches, starting program not counted"))
        reg.append((f"hls_srch_{name}_scored", str(int(df.scored.sum())), f"programs with a score, four searches, {name} donors",
                    src, "sum over searches"))
    for r in t.itertuples():
        tag = f"hls_srch_{r.donors}_{r.model[:8]}_{r.search}"
        reg.append((tag + "_scored", str(r.scored), f"programs with a score, {r.donors} donors, {r.model}, search {r.search}", src, "count"))
        reg.append((tag + "_programs", str(r.programs), f"programs written, {r.donors} donors, {r.model}, search {r.search}", src, "count"))
        reg.append((tag + "_better", str(r.better_than_start), f"programs scoring better than the starting program, {r.donors} donors, {r.model}, search {r.search}", src, "count"))
        reg.append((tag + "_start", f"{-r.start_score:.3f}", f"starting program search score (scaled RMSE), {r.donors} donors, search {r.search}", src, "minus the recorded score"))
        reg.append((tag + "_best", f"{-r.best_score:.3f}", f"best search score (scaled RMSE), {r.donors} donors, {r.model}, search {r.search}", src, "minus the best recorded score"))
    for i, (r, n) in enumerate(reasons.most_common()):
        reg.append((f"hls_srch_unscored_{i}", str(n), f"unscored programs, her donors: {r}", str(HERE / "search_summary.log"), "replay with no model call"))
    reg_path = HERE.parent / "NUMBERS.md"
    text = reg_path.read_text()
    start, end = "<!-- HLS search rows begin -->", "<!-- HLS search rows end -->"
    block = start + "\n" + "\n".join("| " + " | ".join(x) + f" | {DATE} |" for x in reg) + "\n" + end
    if start in text:
        text = text.split(start)[0].rstrip("\n") + "\n" + block + "\n" + text.split(end)[1].lstrip("\n")
    else:
        text = text.rstrip("\n") + "\n" + block + "\n"
    reg_path.write_text(text)


if __name__ == "__main__":
    main()
