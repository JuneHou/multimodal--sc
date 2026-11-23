"""scm_her — Yujuan's SCM (her notebook 15, Method 1) on the notebook 10 monthly band features: fit on P01 to P09,
predict P10, for the 27 cells, as her code runs it (plan of 2026-11-18). No model call.
Runs in /data/wang/junh/envs/satellite:  python scm_her.py

Writes
    her_scm_P10.csv            one row per cell and band: actual, synthetic, error, squared error, training variance
                               (P01 to P09, ddof 1), standardized squared error, the cell's joint, weights and donors
    her_scm_P10_summary.txt    the two summaries of plan departure 2 (Jun "both"):
                               notebook 10  cells processed and skipped per sensor, mean standardized P10 squared error
                                            per sensor (the summaries lb_score.py prints)
                               notebook 15  her Block 10 (cell 20, run from her notebook file) on her SCM records:
                                            mean, median and sd of the squared error over sites per sensor and band
"""
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scm_lib as S  # noqa: E402

CELL20_SHA = "065c6950088893bce18e119dffaf323e680138d8c70bb45df690ad812e5dd455"


def her_cell20():
    src = "".join(json.load(open(S.NB15))["cells"][20]["source"])
    assert hashlib.sha256(src.encode()).hexdigest() == CELL20_SHA, "her notebook 15 cell 20 changed"
    return src


def block10(records):
    """Her cell 20 run unchanged on SCM records. Its prints (and its warning that a result holds fewer than four
    held-out months, since here one month is held out) go to the returned text."""
    ns = dict(pd=pd, np=np, all_validation_records_123=records, shc_cv_records=[])
    buf = io.StringIO()
    ns["display"] = lambda x: print(x.to_string() if hasattr(x, "to_string") else x, file=buf)
    with contextlib.redirect_stdout(buf):
        exec(her_cell20(), ns)
    return ns["summary"], buf.getvalue()


def main():
    rows, records, lines = [], [], []
    for sensor in ["sentinel1", "sentinel2"]:
        r = S.run_check(S.program_input(sensor, "final"), sensor, "final")
        for c in r["cells"]:
            for b in c["rows"]:
                rows.append({"sensor": sensor, "site_id": c["site_id"], **b, "joint": c["score"],
                             "weights": " ".join(f"{w:.17g}" for w in c["weights"]), "donors": " ".join(c["donors"])})
                records.append({"treatment_id": c["site_id"], "sensor": sensor, "method": "SCM", "band": b["band"],
                                "holdout_month": S.MONTH["P10"], "actual": b["actual"], "synthetic": b["synthetic"],
                                "error": b["error"], "squared_error": b["squared_error"],
                                "evaluation_type": "heldout_P10"})
        h = pd.DataFrame([x for x in rows if x["sensor"] == sensor])
        lines.append(f"{sensor}: processed {len(r['cells'])}, skipped {len(r['skipped'])} {r['skipped']}; "
                     f"mean standardized P10 squared error {h.standardized_sq_error.mean():.6f}; "
                     f"mean joint over cells {r['mean_score']:.6f}")
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "her_scm_P10.csv", index=False, float_format="%.17g")
    summary, printed = block10(records)
    with open(HERE / "her_scm_P10_summary.txt", "w") as f:
        f.write("Her SCM (notebook 15, Method 1), fit on P01 to P09, predict P10, notebook 10 monthly band features\n\n")
        f.write("Notebook 10 summaries\n" + "\n".join(lines) + "\n\n")
        f.write("Notebook 15 Block 10 (cell 20) output\n" + printed + "\n")
    print("\n".join(lines))
    print(summary.sort_values(["sensor", "band", "method"]).to_string(index=False))


if __name__ == "__main__":
    main()
