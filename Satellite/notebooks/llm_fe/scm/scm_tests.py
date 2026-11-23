"""scm_tests — gates of the SCM plan of 2026-11-18 that need no model call. Run with /data/wang/junh/envs/satellite.

    S1b  her_panel.csv equals a fresh run of her notebook 15 loader on the notebook 10 composites, value for value, and
         equals lb_features_monthly.csv for every target and donor 1 to 5 value both hold
    S2   her cells 2, 4, 6, 8 and 20 match their sha256 (her_cells, scm_her), and no file of hers or of llm_band_sc changed
    S3   the final check with the table unchanged gives a result or a recorded skip for each of the 27 cells and no other
    S4   a program only receives training months, P01 to P08 (search) and P01 to P09 (final), one case at a time; a
         planted program that raises on a later month never raises; a new column has no value at the held-out month
    S5   one added column enters her matrices as a band and changes the weights of at least one cell; the score uses
         her bands only
    P1   the pipe path (python scm_lib.py --check) returns the direct scores, also for a new column with missing values,
         which her cell 6 leaves out band and month by band and month as it does for her own bands
    P2   the search score (plan departure 4): p09 equals the root of the pooled standardized squared errors of the P09
         check, whose training months P01 to P08 are the scaler's months; p06p09 fits once, with the weights and the P06
         predictions of the check fitted on P01 to P05; the pipe path (--search-score) returns the direct score, also
         with a new column
    P3   her fit receives exactly the program's columns (plan item 6): the table unchanged reproduces her_scm_P10.csv
         exactly; a program that drops one of her bands or changes it nonlinearly changes the weights while the values
         predicted and scored stay her untouched bands; a program that returns only the identifiers gets no score;
         her bands alone never use an accepted stop of her fit (plan item 10)
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scm_lib as S  # noqa: E402

PY = sys.executable
SENSORS = ["sentinel1", "sentinel2"]
ADD = {"sentinel2": lambda d: (d["B8"] - d["B12"]) / (d["B8"] + d["B12"]), "sentinel1": lambda d: d["VV"] / d["VH"]}


def per_case(fn, table):
    """A program applied to one case at a time: the target and its ten donors, months in order (Jun 2026-11-18)."""
    return pd.concat([fn(g.sort_values(["role", "site_id", "period_id"], ascending=[False, True, True]).reset_index(drop=True).copy())
                      for _, g in table.groupby("case_id", sort=True)], ignore_index=True)


def s1b():
    fresh, _ = S.build_panel()
    saved = S.panel()
    a = fresh.sort_values(["sensor", "site_id", "band", "month_date"]).reset_index(drop=True)
    b = saved.sort_values(["sensor", "site_id", "band", "month_date"]).reset_index(drop=True)
    assert len(a) == len(b) and (a.site_id.values == b.site_id.values).all() and (a.band.values == b.band.values).all()
    same = np.array_equal(a.y.to_numpy(float), b.y.to_numpy(float), equal_nan=True)
    assert same, "her_panel.csv differs from her loader"
    lb = pd.read_csv(S.LB / "lb_features_monthly.csv", float_precision="round_trip")
    look = {(s, z, bd, p): y for s, z, bd, p, y in zip(b.site_id, b.sensor, b.band, b.period_id, b.y)}
    n, worst = 0, 0.0
    for r in lb.itertuples(index=False):
        for bd in S.HER_BANDS[r.sensor]:
            k = (r.site_id, r.sensor, bd, r.period_id)
            if k in look and np.isfinite(look[k]):
                worst = max(worst, abs(look[k] - getattr(r, f"mean_{bd}"))); n += 1
    assert worst == 0.0, worst
    print(f"S1b ok: her_panel.csv equals her loader ({len(b)} rows) and lb_features_monthly.csv ({n} values, largest difference 0)")


def s2():
    S.her_cells()
    import scm_her
    scm_her.her_cell20()
    diff = subprocess.run(["git", "status", "--porcelain", "--", str(S.NB15), str(S.LB)], capture_output=True, text=True,
                          cwd=S.ROOT).stdout.strip()
    assert diff == "", diff
    print("S2 ok: her cells 2, 4, 6, 8 and 20 match their sha256; her notebook and llm_band_sc unchanged")


def s3():
    out = {}
    for sensor in SENSORS:
        r = S.run_check(S.program_input(sensor, "final"), sensor, "final")
        got = sorted([c["site_id"] for c in r["cells"]] + [k["site_id"] for k in r["skipped"]])
        assert got == S.cells_of(sensor), sensor
        out[sensor] = (len(r["cells"]), len(r["skipped"]), r["mean_score"])
    assert sum(v[0] + v[1] for v in out.values()) == 27
    print("S3 ok: " + "; ".join(f"{s} {n} cells, {k} skipped, mean joint {m:.4f}" for s, (n, k, m) in out.items()))


def s4():
    for sensor in SENSORS:
        for window, last in (("search", "P08"), ("final", "P09")):
            t = S.program_input(sensor, window)
            assert t.period_id.max() == last, (sensor, window)
            for case, g in t.groupby("case_id"):
                assert set(g.site_id) <= {case, *S.donors_of(case)}, case

            def planted(df, last=last):
                assert df.period_id.max() <= last and df.case_id.nunique() == 1
                return df
            per_case(planted, t)
    t = per_case(lambda d: d.assign(test_index=ADD["sentinel2"](d)), S.program_input("sentinel2", "search"))
    S.run_check(t, "sentinel2", "search", cells=S.cells_of("sentinel2")[:1])
    held = S.MONTH["P09"]
    assert not any(k[2] == S.FEATURE + "test_index" and k[3] == held for k in S._NS["lookup"]), "a new column reached the held-out month"
    print("S4 ok: programs see P01-P08 (search) and P01-P09 (final), one case at a time; no new value at the held-out month")


def s5():
    for sensor in SENSORS:
        base = S.run_check(S.program_input(sensor, "search"), sensor, "search")
        t = per_case(lambda d: d.assign(test_index=ADD[sensor](d)), S.program_input(sensor, "search"))
        r = S.run_check(t, sensor, "search")
        assert r["new_bands"] == ["test_index"]
        bw = {c["site_id"]: np.round(c["weights"], 4) for c in base["cells"]}
        changed = sum(not np.array_equal(bw[c["site_id"]], np.round(c["weights"], 4)) for c in r["cells"])
        assert all("test_index" in c["usable_bands"] for c in r["cells"])
        assert all([x["band"] for x in c["rows"]] == [b for b in S.HER_BANDS[sensor] if b in [x["band"] for x in c["rows"]]]
                   for c in r["cells"])
        assert changed >= 1, sensor
        print(f"S5 ok: {sensor} one added column changes the weights of {changed} of {len(r['cells'])} cells; "
              f"search mean joint {base['mean_score']:.4f} -> {r['mean_score']:.4f}")


def p1():
    for sensor in SENSORS:
        t = per_case(lambda d: d.assign(test_index=ADD[sensor](d)), S.program_input(sensor, "search"))
        direct = S.run_check(t, sensor, "search")
        out = subprocess.run([PY, str(HERE / "scm_lib.py"), "--check", sensor, "search"],
                             input=S.table_json(t), capture_output=True, text=True, check=True)
        piped = json.loads(out.stdout)
        assert piped["new_bands"] == ["test_index"]
        d = max(abs(a["score"] - b["score"]) for a, b in zip(direct["cells"], piped["cells"]))
        assert d == 0.0, d
    t = per_case(lambda d: d.assign(test_index=ADD["sentinel1"](d)), S.program_input("sentinel1", "search"))
    gap = t.assign(gap=t["VV"] / t["VH"])
    gap.loc[gap.index[:5], "gap"] = np.nan
    direct = S.run_check(gap, "sentinel1", "search")
    out = subprocess.run([PY, str(HERE / "scm_lib.py"), "--check", "sentinel1", "search"],
                         input=S.table_json(gap), capture_output=True, text=True, check=True)
    piped = json.loads(out.stdout)
    assert "gap" in piped["new_bands"]
    d = max(abs(a["score"] - b["score"]) for a, b in zip(direct["cells"], piped["cells"]))
    assert d == 0.0, d
    back = S.read_table(S.table_json(gap))
    assert np.array_equal(back["gap"].to_numpy(float), gap["gap"].to_numpy(float), equal_nan=True)
    print("P1 ok: the pipe path returns the direct scores exactly, also for a new column with missing values, which stays numeric")


def p2():
    for sensor in SENSORS:
        base = S.program_input(sensor, "search")
        r = S.search_score(base, sensor, "p09")
        chk = S.run_check(base, sensor, "search")
        pooled = [x["standardized_sq_error"] for c in chk["cells"] if not c["left_out"] for x in c["rows"]]
        assert abs(r["rmse"] - float(np.sqrt(np.mean(pooled)))) < 1e-12 and r["n"] == len(pooled), (r["rmse"], r["n"])
        first5 = base[base.period_id.isin(S.PERIODS[:5])].reset_index(drop=True)
        rb = S.search_score(first5, sensor, "p06p09")
        assert not rb["skipped"] and not rb["unscored"]
        c6 = {c["site_id"]: c for c in S.run_check(first5, sensor, "P06")["cells"]}
        for e in rb["entries"]:
            if e["period_id"] == "P06" and np.isfinite(e["synthetic"]):
                row = next(x for x in c6[e["site_id"]]["rows"] if x["band"] == e["band"])
                assert row["synthetic"] == e["synthetic"] and row["actual"] == e["actual"], e
        left = sorted({(e["site_id"], e["period_id"]) for e in rb["entries"] if e["left_out"]})
        for score, t in (("p09", base), ("p06p09", first5)):
            t2 = per_case(lambda d: d.assign(test_index=ADD[sensor](d)), t)
            direct = S.search_score(t2, sensor, score)
            assert direct["new_bands"] == ["test_index"]
            out = subprocess.run([PY, str(HERE / "scm_lib.py"), "--search-score", sensor, score],
                                 input=S.table_json(t2), capture_output=True, text=True, check=True)
            assert json.loads(out.stdout)["rmse"] == direct["rmse"], score
        print(f"P2 ok: {sensor} search score p09 {r['rmse']:.6f} over {r['n']} errors equals the pooled P09 check; "
              f"p06p09 {rb['rmse']:.6f} over {rb['n']} errors, one fit on P01-P05 whose P06 predictions equal the check's; "
              f"left out {left}; pipe equals direct with a new column")


def p3():
    saved = pd.read_csv(HERE / "her_scm_P10.csv", float_precision="round_trip")
    for sensor in SENSORS:
        base = S.program_input(sensor, "final")
        r = S.run_check(base, sensor, "final")
        assert r["features"] == S.HER_BANDS[sensor] and not r["skipped"]
        assert not any(c["stop_accepted"] for c in r["cells"]), "her bands alone used an accepted stop"
        got = {(c["site_id"], x["band"]): (x["synthetic"], x["actual"]) for c in r["cells"] for x in c["rows"]}
        mine = saved[saved.sensor == sensor]
        assert len(got) == len(mine)
        assert all(got[(a, b)] == (y, z) for a, b, y, z in zip(mine.site_id, mine.band, mine.synthetic, mine.actual))
        first = S.HER_BANDS[sensor][0]
        bw = {c["site_id"]: c["weights"] for c in r["cells"]}
        ba = {(c["site_id"], x["band"]): x["actual"] for c in r["cells"] for x in c["rows"]}
        bend = {"sentinel2": lambda v: np.log(v), "sentinel1": lambda v: 10 ** (v / 10)}[sensor]
        for name, prog in (("drop", lambda d: d.drop(columns=[first])), ("bend", lambda d: d.assign(**{first: bend(d[first])}))):
            r2 = S.run_check(per_case(prog, base), sensor, "final")
            changed = sum(not np.allclose(bw[c["site_id"]], c["weights"], atol=1e-6) for c in r2["cells"])
            assert changed >= 1, (sensor, name)
            if name == "drop":
                assert all(first not in c["usable_bands"] for c in r2["cells"])
            for c in r2["cells"]:
                assert [x["band"] for x in c["rows"]] == [x for x in S.HER_BANDS[sensor] if (c["site_id"], x) in ba]
                assert all(x["actual"] == ba[(c["site_id"], x["band"])] for x in c["rows"])
            print(f"P3 ok: {sensor} {name} {first}: weights change in {changed} of {len(r2['cells'])} cells; all her bands "
                  f"still predicted and scored on their untouched values")
        ids = base[S.ID_COLUMNS]
        assert len(S.run_check(ids, sensor, "final")["skipped"]) == len(S.cells_of(sensor))
        out = subprocess.run([PY, str(HERE / "scm_lib.py"), "--search-score", sensor, "p09"],
                             input=S.table_json(S.program_input(sensor, "search")[S.ID_COLUMNS]),
                             capture_output=True, text=True)
        assert out.returncode != 0 and "skipped" in out.stderr
    print("P3 ok: the table unchanged reproduces her_scm_P10.csv exactly; a table of identifiers only gets no score")


if __name__ == "__main__":
    s2(); s3(); s4(); s5(); p1(); p2(); p3(); s1b()
    print("all gates passed")
