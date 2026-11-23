"""shc_tests — gates of the plan of 2026-11-18 that need no model call. Run with /data/wang/junh/envs/satellite.

    H1   the final check with the table unchanged reproduces her 27 printed values (lb_her_nb10_results.csv) to 1e-5
    H1s  the search check (P09 from P01 to P08) with the table unchanged runs for all 27 cells
    H2   a program only ever receives training months: P01 to P08 for the search, P01 to P09 for the final check, and a
         planted program that raises on a later month, applied one site at a time, never raises
    H3   her code is untouched: lb_extract_her.py --check is G1 ok, and git shows no change to lb_her_nb10.py,
         lb_her_run.py, lb_her_panel.py or lb_lib.py
    N1   a new column enters her matching: the score is still the mean over her own bands only
    P1   the pipe path (python shc_lib.py --check) returns the same scores as a direct call
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shc_lib as S  # noqa: E402

PY = sys.executable
SENSORS = ["sentinel1", "sentinel2"]


def per_site(fn, table):
    """A program applied to one site's rows at a time, months in order (plan departure 2)."""
    return pd.concat([fn(g.sort_values("period_id").reset_index(drop=True).copy())
                      for _, g in table.groupby("site_id", sort=True)], ignore_index=True)


def h1():
    hers = pd.read_csv(S.LB / "lb_her_nb10_results.csv")
    worst, n = 0.0, 0
    for sensor in SENSORS:
        r = S.run_check(S.program_input(sensor, "final"), sensor, "final")
        got = {c["site_id"]: c["score"] for c in r["cells"]}
        for c in r["cells"]:
            assert abs(c["score"] - c["her_joint"]) < 1e-12, c["site_id"]
        h = hers[hers.sensor == sensor].set_index("site_id").her_joint_validation_nmse
        assert set(got) == set(h.index), sensor
        worst = max(worst, max(abs(got[s] - h[s]) for s in h.index))
        n += len(h)
    assert n == 27 and worst < 1e-5, worst
    print(f"H1 ok: {n} cells, max |score - her printed| = {worst:.2e}")


def h1s():
    out = {}
    for sensor in SENSORS:
        r = S.run_check(S.program_input(sensor, "search"), sensor, "search")
        out[sensor] = (len(r["cells"]), r["mean_score"])
    assert sum(v[0] for v in out.values()) == 27
    print("H1s ok: search check P09 runs for all cells; " + ", ".join(f"{s} {n} cells mean {m:.4f}" for s, (n, m) in out.items()))
    return out


def h2():
    for sensor in SENSORS:
        for window, last in (("search", "P08"), ("final", "P09")):
            t = S.program_input(sensor, window)
            assert t.period_id.max() == last, (sensor, window, t.period_id.max())

            def planted(df, last=last):
                assert df.period_id.max() <= last and df.site_id.nunique() == 1
                return df
            per_site(planted, t)
    print("H2 ok: programs see P01-P08 (search) and P01-P09 (final), one site at a time")


def h3():
    out = subprocess.run([PY, str(S.LB / "lb_extract_her.py"), "--check"], capture_output=True, text=True, cwd=S.LB)
    assert "G1 ok" in out.stdout, out.stdout + out.stderr
    diff = subprocess.run(["git", "status", "--porcelain", "--", "lb_her_nb10.py", "lb_her_run.py", "lb_her_panel.py",
                           "lb_lib.py"], capture_output=True, text=True, cwd=S.LB).stdout.strip()
    assert diff == "", diff
    print("H3 ok: G1 ok and her files unchanged")


def n1():
    sensor = "sentinel2"

    def add_index(df):
        df = df.copy()
        df["test_index"] = (df["B8"] - df["B12"]) / (df["B8"] + df["B12"])
        return df
    t = per_site(add_index, S.program_input(sensor, "search"))
    r = S.run_check(t, sensor, "search")
    assert r["new_bands"] == ["test_index"]
    for c in r["cells"]:
        assert [x["band"] for x in c["rows"]] == S.HER_BANDS[sensor]
    print(f"N1 ok: a new column runs; mean score over her bands {r['mean_score']:.4f}")


def p1():
    for sensor in SENSORS:
        t = S.program_input(sensor, "search")
        direct = S.run_check(t, sensor, "search")
        out = subprocess.run([PY, str(HERE / "shc_lib.py"), "--check", sensor, "search"],
                             input=t.to_json(orient="split", double_precision=15), capture_output=True, text=True, check=True)
        piped = json.loads(out.stdout)
        d = max(abs(a["score"] - b["score"]) for a, b in zip(direct["cells"], piped["cells"]))
        assert d < 1e-12, d
    print("P1 ok: the pipe path returns the direct scores")


if __name__ == "__main__":
    h3(); h1(); h1s(); h2(); n1(); p1()
    print("all gates passed")
