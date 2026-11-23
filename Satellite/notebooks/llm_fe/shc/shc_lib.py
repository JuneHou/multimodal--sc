"""shc_lib — Yujuan's held-out SHC check of notebook 10 with an LLM-FE feature program in front (plan of 2026-11-18).

Her code is run, never edited: lb_her_nb10 (her notebook 10 cells, byte for byte) through lb_her_run.heldout_cell,
with lb_her_run.her_globals rebinding only the names her functions read (BANDS and the VALIDATION_* window).
Runs in /data/wang/junh/envs/satellite, where lb_her_run.run_all reproduces her 27 printed values.

Data: the 27 target cells of notebooks/llm_band_sc/lb_features_monthly.csv (15 Sentinel-2, 12 Sentinel-1), P01 to
P10 = 2023-11 to 2024-08.

Windows
    search  P09 predicted from P01 to P08 (treated pre P05 to P08, blocks of m = 4, n = 1 from P01 to P08)
    final   P10 predicted from P01 to P09, her VALIDATION_* constants as written

A program table holds the training rows of one sensor (site_id, period_id, month, her bands). Her bands of a check
are always read from the untouched table; every other numeric column of the program table is a new band of her joint
matching, with no value at the held-out month. The score of a cell is the mean of her standardized_sq_error over her
own bands, which is her joint_validation_nmse when no new band is added.

    python shc_lib.py --check <sensor> <window>    reads a program table as JSON on stdin, writes the result as
                                                   JSON on stdout (the child process LLM-FE's evaluate calls)
    python shc_lib.py --input <sensor> <window>    writes the training rows and their prompt results as JSON

SHC, not SCM: a cell's donors are its own earlier 4-month blocks, never other sites, so a program is applied to one
site's rows at a time (plan departure 2) and a new column of a site is built from that site's months only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LB = HERE.parent.parent / "llm_band_sc"
sys.path.insert(0, str(LB))
import lb_lib as lb          # noqa: E402
import lb_her_nb10 as her    # noqa: E402
import lb_her_run            # noqa: E402
import lb_her_panel          # noqa: E402

HER_BANDS = {s: list(b) for s, b in her.BANDS.items()}
ID_COLUMNS = ["site_id", "period_id", "month"]
PERIODS = [f"P{i:02d}" for i in range(1, 11)]
WINDOWS = {"search": (PERIODS[:8], "P09"), "final": (PERIODS[:9], "P10")}


def targets(sensor):
    """The untouched target rows of one sensor, P01 to P10, her bands under her names."""
    d = pd.read_csv(lb.FEATURES_CSV, float_precision="round_trip")
    d = d[(d.role == "target") & (d.sensor == sensor) & d.period_id.isin(PERIODS)]
    cols = {f"mean_{b}": b for b in HER_BANDS[sensor]}
    return d[ID_COLUMNS + list(cols)].rename(columns=cols).sort_values(["site_id", "period_id"]).reset_index(drop=True)


def program_input(sensor, window):
    """What a program sees: the training rows only."""
    train, _ = WINDOWS[window]
    t = targets(sensor)
    return t[t.period_id.isin(train)].reset_index(drop=True)


def prompt_results(sensor, window):
    """One text per training row, for LLM-FE's example rows: her bands of the same site one month later, or
    'held out' for the last training month."""
    train, _ = WINDOWS[window]
    t = targets(sensor).set_index(["site_id", "period_id"])
    rows = program_input(sensor, window)
    out = []
    for site, period in zip(rows.site_id, rows.period_id):
        nxt = f"P{int(period[1:]) + 1:02d}"
        if nxt not in train:
            out.append("held out")
        else:
            v = t.loc[(site, nxt)]
            out.append("next month " + ", ".join(f"{b} {v[b]:.4g}" for b in HER_BANDS[sensor]))
    return out


def new_bands(table, sensor):
    """Numeric columns of a program table that are neither identifiers nor her bands."""
    return [c for c in table.columns if c not in ID_COLUMNS and c not in HER_BANDS[sensor]
            and pd.api.types.is_numeric_dtype(table[c])]


def run_check(table, sensor, window):
    """Her held-out check for every cell of `sensor`, her bands plus the new bands of `table`.
    -> {"cells": [{site_id, score, rows: [{band, actual, synthetic, training_variance, standardized_sq_error}]}],
        "new_bands": [...], "mean_score": float}. Raises when her code raises for any cell."""
    train, heldout = WINDOWS[window]
    base = targets(sensor)
    base = base[base.period_id.isin(train + [heldout])].copy()
    extra = new_bands(table, sensor)
    keyed = table.set_index(["site_id", "period_id"])
    for c in extra:
        base[f"mean_{c}"] = [keyed[c].get((s, p), np.nan) if p != heldout else np.nan
                             for s, p in zip(base.site_id, base.period_id)]
    wide = base.rename(columns={b: f"mean_{b}" for b in HER_BANDS[sensor]}).assign(sensor=sensor)
    bands = HER_BANDS[sensor] + extra
    overrides = dict(BANDS={**HER_BANDS, sensor: bands})
    if window == "search":
        overrides.update(VALIDATION_TRAIN_PERIODS=train, VALIDATION_PERIOD=heldout,
                         VALIDATION_TREATED_PRE=train[-her.M:],
                         VALIDATION_BLOCKS=her.make_historical_blocks_from_periods(train, m=her.M, n=1))
    cells = []
    with lb_her_run.her_globals(**overrides):
        panel = lb_her_panel.panel_from_wide(wide)
        for site in sorted(wide.site_id.unique()):
            r = lb_her_run.heldout_cell(panel, sensor, site)
            res = r["results"]
            own = res[res.band.isin(HER_BANDS[sensor])]
            cells.append({"site_id": site, "score": float(own["standardized_sq_error"].mean()),
                          "her_joint": float(r["joint_validation_nmse"]),
                          "rows": [{"band": b.band, "actual": float(b.actual_P10), "synthetic": float(b.synthetic_P10),
                                    "training_variance": float(b.training_variance),
                                    "standardized_sq_error": float(b.standardized_sq_error)}
                                   for b in own.itertuples(index=False)]})
    return {"cells": cells, "new_bands": extra, "mean_score": float(np.mean([c["score"] for c in cells]))}


def main(argv):
    if len(argv) == 3 and argv[0] == "--check":
        sensor, window = argv[1], argv[2]
        table = pd.read_json(sys.stdin, orient="split", dtype=False)
        json.dump(run_check(table, sensor, window), sys.stdout)
        return
    if len(argv) == 3 and argv[0] == "--input":
        sensor, window = argv[1], argv[2]
        json.dump({"table": json.loads(program_input(sensor, window).to_json(orient="split", double_precision=15)),
                   "results": prompt_results(sensor, window)}, sys.stdout)
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
