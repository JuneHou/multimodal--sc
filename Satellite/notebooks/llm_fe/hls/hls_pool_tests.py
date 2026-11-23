"""hls_pool_tests -- gates of the donor-selection harness (plan of 2026-11-20), no model call, no run of her SCM on her own
donors. Runs in /data/wang/junh/envs/satellite:  python hls_pool_tests.py
(P4, the starting program through LLM-FE's sandbox, runs in the llmfe environment: python hls_main.py --pool --start-only)

  P1 a program sees only the window's fit months, the target and every candidate of its case, role target or candidate
  P2 with NDVI alone the chosen donors are the ten candidates of lowest NDVI RMSE over the fit months (computed here by
     plain loops from her panel), ties by site id
  P3 ten donors per target, all controls (none a target), all complete on the target's grid, with NDVI alone and with
     NDVI and kNDVI
  P5 one search evaluation (search a, NDVI and kNDVI) through the same JSON pipe as the task file, with its time
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hls_lib as H  # noqa: E402


def p1():
    for w in ("a", "b", "final", "effect"):
        tab = H.program_input(w, pool=True)
        first = H.WINDOWS[w][0][:7]
        assert (tab.month < first).all(), (w, tab.month.max())
        assert set(tab.role) == {"target", "candidate"}
        for t in H.targets():
            c = tab[(tab.case_id == t) & (tab.role == "candidate")]
            assert sorted(c.site_id.unique()) == sorted(H.pool_of(t)), (w, t)
        print(f"P1 ok: {w} input holds months {tab.month.min()} to {tab.month.max()}, all before {first}, {len(tab)} rows, "
              f"candidates per case {min(len(H.pool_of(t)) for t in H.targets())} to "
              f"{max(len(H.pool_of(t)) for t in H.targets())}")


def p2():
    p = H.panel()
    for w in ("a", "b", "final", "effect"):
        chosen = H.select_donors(H.program_input(w, pool=True), w)
        for t in H.targets():
            train, _ = H.months(t, w)
            y = np.array([p["ndvi"][(t, m)] for m in train])
            r = {c: np.sqrt(np.mean((np.array([p["ndvi"][(c, m)] for m in train]) - y) ** 2)) for c in H.pool_of(t)}
            mine = sorted(r, key=lambda c: (r[c], c))[:H.N_DONORS]
            assert chosen[t] == mine, (w, t, chosen[t], mine)
        print(f"P2 ok: {w} with NDVI alone the chosen donors are the ten of lowest NDVI RMSE at all 15 targets")


def p3():
    p = H.panel()
    for label, add in (("NDVI alone", False), ("NDVI and kNDVI", True)):
        for w in ("a", "final", "effect"):
            tab = H.program_input(w, pool=True)
            if add:
                tab = tab.assign(kNDVI=np.tanh(tab.ndvi ** 2))
            chosen = H.select_donors(tab, w)
            for t, ds in chosen.items():
                assert len(ds) == H.N_DONORS == len(set(ds)), (t, ds)
                assert all(d in p["controls"] and d not in H.targets() for d in ds), (t, ds)
                assert all(np.isfinite(p["ndvi"].get((d, m), np.nan)) for d in ds for m in p["grid"][t]), (t, ds)
        print(f"P3 ok: {label}, ten distinct complete controls per target in windows a, final and effect")


def p5():
    tab = H.program_input("a", pool=True)
    tab = tab.assign(kNDVI=np.tanh(tab.ndvi ** 2))
    d = tab.to_dict(orient="split")
    t0 = time.time()
    out = subprocess.run([sys.executable, str(HERE / "hls_lib.py"), "--search-score-pool", "a"],
                         input=json.dumps({"columns": list(d["columns"]), "data": d["data"]}),
                         capture_output=True, text=True, check=True)
    s = time.time() - t0
    print(f"P5 ok: search a, NDVI and kNDVI, {len(tab)} rows: score {-json.loads(out.stdout)['rmse']:.6f} in {s:.1f} s")


if __name__ == "__main__":
    p1(); p2(); p3(); p5()
    print("all pool gates passed")
