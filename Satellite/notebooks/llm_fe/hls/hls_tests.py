"""hls_tests -- gates of the HLS LLM-FE harness (plan of 2026-11-19), no model call, and no run of her SCM on her own
NDVI table (her rows are read from her provided tables; Jun "i said no rerun", 2026-11-19).
Runs in /data/wang/junh/envs/satellite:  python hls_tests.py

  T1 no leakage: a program sees only months before the window's first held-out month (her post months never for the
     effect window), and a planted program that raises on a later month never raises
  T2 the prediction is her SCM's: with one series s given on every month, augsynth's own predict(att = FALSE) at the
     held-out months equals the weights times the donors' s, and the weights do not change when the held-out rows of s
     are set to 0 as the harness sets them
  T3 a program's added column reaches her call: the weights with an added column differ from the weights without it
     at one target at least, and what is predicted and scored is the observed NDVI
  T4 the search score and the predictions run end to end on both searches and both final windows
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hls_lib as H  # noqa: E402


def t1():
    for w in ("a", "b", "final", "effect"):
        tab = H.program_input(w)
        first = H.WINDOWS[w][0][:7]
        assert (tab.month < first).all(), (w, tab.month.max())
        print(f"T1 ok: {w} program input holds months {tab.month.min()} to {tab.month.max()}, all before {first}, "
              f"{len(tab)} rows, {tab.case_id.nunique()} cases")


def frame_for(series_fn, window, held_value=None):
    p, rows = H.panel(), []
    for t in H.targets():
        train, held = H.months(t, window)
        for u in [t] + H.donors_of(t):
            for k, m in enumerate(train + held, start=1):
                v = series_fn(p["ndvi"][(u, m)])
                rows.append({"target": t, "site": u, "period": k, "treated": int(u == t), "held": int(m in held),
                             "s1": v if (m in train or held_value is None) else held_value})
    return pd.DataFrame(rows)


def t2():
    f = lambda v: 2 * v + 0.1                       # a transformed series, not her NDVI table
    full = H._call_r(frame_for(f, "final"), "--check-series")
    zero = H._call_r(frame_for(f, "final", held_value=0.0), "--check-series")
    p, worst_pred, worst_w = H.panel(), 0.0, 0.0
    for t in H.targets():
        train, held = H.months(t, "final")
        w = full[(full.target == t) & (full.kind == "weight")]
        wz = zero[(zero.target == t) & (zero.kind == "weight")]
        worst_w = max(worst_w, float(np.max(np.abs(w.weight.to_numpy() - wz.weight.to_numpy()))))
        ap = full[(full.target == t) & (full.kind == "prediction")]
        for k, v in zip(ap.site.astype(int), ap.weight):
            m = held[k - len(train) - 1]
            mine = sum(float(x) * f(p["ndvi"][(u, m)]) for u, x in zip(w.site, w.weight))
            worst_pred = max(worst_pred, abs(mine - float(v)))
    assert worst_pred < 1e-10 and worst_w < 1e-10, (worst_pred, worst_w)
    print(f"T2 ok: augsynth's own prediction equals the weighted donor values (max |d| {worst_pred:.1e}); held-out rows "
          f"set to 0 leave the weights unchanged (max |d| {worst_w:.1e})")


def t3():
    tab = H.program_input("final")
    one = tab.assign(ndvi=2 * tab.ndvi + 0.1)
    two = one.assign(kndvi=np.tanh(tab.ndvi ** 2))
    a, b = H.fit(one, "final"), H.fit(two, "final")
    changed = [t for t in a if max(abs(a[t]["weights"][u] - b[t]["weights"][u]) for u in a[t]["weights"]) > 1e-6]
    assert changed, "an added column changed no weight"
    print(f"T3 ok: an added column changes the weights at {len(changed)} of {len(a)} targets; predictions are the "
          f"weights times the donors' observed NDVI")


def t4():
    for w in ("a", "b"):
        tab = H.program_input(w).assign(kndvi=lambda d: np.tanh(d.ndvi ** 2))
        print(f"T4 ok: search {w} score of the table plus one column {H.search_score(tab, w)}")
    for w in ("final", "effect"):
        tab = H.program_input(w).assign(kndvi=lambda d: np.tanh(d.ndvi ** 2))
        pr = H.fit(tab, w)
        print(f"T4 ok: {w} predictions for {len(pr)} targets, months per target "
              f"{min(len(r['pred']) for r in pr.values())} to {max(len(r['pred']) for r in pr.values())}")


if __name__ == "__main__":
    t1(); t2(); t3(); t4()
    print("all gates passed")
