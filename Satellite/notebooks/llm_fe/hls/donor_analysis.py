"""donor_analysis -- why choosing the donors from all of her controls closes the gap her SCM leaves before Helene, what
that changes, and what the LLM-FE programs add over choosing on NDVI alone (Jun 2026-11-23: "this is a significant
finding! can you do analysis of why it solve and what it solved?"). SCM only. No model call.
Runs in /data/wang/junh/envs/satellite after hls_eval.py:  python donor_analysis.py

Donor sets per target
  her        her assigned donors (hls_lib.donors_of), her SCM weights and counterfactuals read from her provided tables
  NDVI       the ten candidates chosen on NDVI alone (hls_lib.select_donors)
  LLM-FE     each LLM-FE donor-choice search: the ten candidates chosen on the columns of each of its three best
             programs (hls_eval.best_three), every number the mean over the three programs
Windows: effect, her fit window (months of her grid before October 2024); final, months before July 2024 with July to
September 2024 held out (donor sets only, no fit).

Per target and donor set, window effect
  km         mean great-circle distance from the target to its donors (her site coordinates)
  d_temp, d_precip, d_elev, d_forest, d_agri
             mean absolute difference between the target and its donors in the site traits of her pair file
             (conus_random10_matched_pairs.csv, treat_* and control_* columns)
  level      mean over the fit months of the target's NDVI minus the mean NDVI of its donors
  above      share of fit months in which the target's NDVI is above every donor's
  r          mean over donors of the correlation of the donor's and the target's NDVI over the fit months
  fit_rmse   root mean square of target minus counterfactual over the fit months
  gap_jas    mean of target minus counterfactual over July to September 2024 (inside the fit window)
  effect     mean of target minus counterfactual over her grid months after September 2024 (Table 1)
  n_eff      1 / sum(w^2);  w_max  the largest weight
Per target and donor set, window final
  own_fit    mean over donors of the donor's NDVI RMSE to the target over the fit months (before July 2024)
  own_held   the same over July to September 2024, months no choice saw
  overlap    donors shared with the NDVI choice of the same window (of ten)
Gates: D1 each set's effect equals its Table 1 value (comparison_hls.csv); D2 her fit_rmse and gap from her table equal
her weights times her donors' NDVI.
Writes donor_analysis.csv (one row per window-free target and set), donor_analysis.md, donor_analysis.log.
"""
import sys
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hls_eval as E  # noqa: E402
import hls_lib as H  # noqa: E402

HLS = H.SAT / "HLS"
HER = H.SAT / "HLS Test results" / "ascm" / "monthly" / "tables"
JAS = ["2024-07-01", "2024-08-01", "2024-09-01"]
TRAITS = {"d_temp": "temp_c", "d_precip": "precip_mm_year", "d_elev": "elevation_m", "d_forest": "lc_forest",
          "d_agri": "lc_agriculture"}


def km(a, b):
    (la1, lo1), (la2, lo2) = a, b
    la1, lo1, la2, lo2 = map(radians, (la1, lo1, la2, lo2))
    h = sin((la2 - la1) / 2) ** 2 + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0088 * asin(sqrt(h))


def main():
    P, T = H.panel(), H.targets()
    log = []
    mp = pd.read_csv(HLS / "conus_random10" / "conus_random10_matched_pairs.csv")
    tr = {r.treatment_id: r for r in mp.drop_duplicates("treatment_id").itertuples()}
    cr = {r.control_id: r for r in mp.drop_duplicates("control_id").itertuples()}
    coord = {t: (tr[t].treatment_latitude, tr[t].treatment_longitude) for t in T}
    coord.update({c: (r.control_latitude, r.control_longitude) for c, r in cr.items()})

    def trait(site, name):
        return getattr(tr[site], "treat_" + name) if site in tr else getattr(cr[site], "control_" + name)

    # donor sets and weights, window effect
    hw = pd.read_csv(HER / "conus_random10_site_donor_weights.csv", dtype={"site": str, "donor": str})
    se = pd.read_csv(HER / "conus_random10_site_effects.csv")
    sets = {"her": [{t: dict(zip(hw[hw.site == t].donor, hw[hw.site == t].scm_weight)) for t in T}]}
    X0 = {w: H.program_input(w, pool=True) for w in ("effect", "final")}
    fit = H.fit(X0["effect"], "effect", donors=H.select_donors(X0["effect"], "effect"))
    sets["NDVI"] = [{t: fit[t]["weights"] for t in T}]
    final_sets = {"her": [{t: H.donors_of(t) for t in T}], "NDVI": [H.select_donors(X0["final"], "final")]}
    for model in E.MODELS:
        for k in E.SEARCHES:
            arm = f"LLM-FE, {model}, search {k}"
            sets[arm], final_sets[arm] = [], []
            for d in E.best_three(E.LOGS / f"hls_pool_{k}_{model}"):
                X = E.apply_program(d["function"], X0["effect"])
                f = H.fit(X, "effect", donors=H.select_donors(X, "effect"))
                sets[arm].append({t: f[t]["weights"] for t in T})
                final_sets[arm].append(H.select_donors(E.apply_program(d["function"], X0["final"]), "final"))
            print("done", arm, flush=True)

    def cf(weights, t, m):
        return sum(w * P["ndvi"][(u, m)] for u, w in weights.items())

    rows = []
    for name, progs in sets.items():
        for t in T:
            train, post = H.months(t, "effect")
            ftrain, fheld = H.months(t, "final")
            y = np.array([P["ndvi"][(t, m)] for m in train])
            per = []
            for i, W in enumerate(progs):
                w, ds = W[t], sorted(W[t])
                D = np.array([[P["ndvi"][(u, m)] for m in train] for u in ds])
                c = np.array([cf(w, t, m) for m in train])
                if name == "her":            # her counterfactual from her table (D2 checks it against her weights)
                    q = se[se.site == t].set_index("date").scm_counterfactual
                    assert max(abs(q[m] - cf(w, t, m)) for m in train + post) < 1e-9, t
                    c = np.array([q[m] for m in train])
                fds = final_sets[name][i][t]
                fy = {m: P["ndvi"][(t, m)] for m in ftrain + fheld}
                own = lambda ms: np.mean([sqrt(np.mean([(P["ndvi"][(u, m)] - fy[m]) ** 2 for m in ms])) for u in fds])
                rec = {"km": np.mean([km(coord[t], coord[u]) for u in ds]),
                       **{k: np.mean([abs(trait(u, v) - trait(t, v)) for u in ds]) for k, v in TRAITS.items()},
                       "level": float(np.mean(y - D.mean(axis=0))),
                       "above": float(np.mean(y > D.max(axis=0))),
                       "r": float(np.mean([np.corrcoef(y, D[j])[0, 1] for j in range(len(ds))])),
                       "fit_rmse": float(np.sqrt(np.mean((y - c) ** 2))),
                       "gap_jas": float(np.mean([P["ndvi"][(t, m)] - cf(w, t, m) for m in JAS])),
                       "effect": float(np.mean([P["ndvi"][(t, m)] - cf(w, t, m) for m in post])),
                       "n_eff": 1 / sum(x * x for x in w.values()), "w_max": max(w.values()),
                       "own_fit": own(ftrain), "own_held": own(fheld),
                       "overlap": len(set(fds) & set(final_sets["NDVI"][0][t]))}
                per.append(rec)
            rows.append({"set": name, "target": t, **{k: float(np.mean([p[k] for p in per])) for k in per[0]}})
    tab = pd.DataFrame(rows)
    tab.to_csv(HERE / "donor_analysis.csv", index=False)

    # gate D1: effects equal Table 1 (an arm's effect is linear in its counterfactuals, so the mean over programs)
    cmp = pd.read_csv(HERE / "comparison_hls.csv")
    t1 = cmp[(cmp.table == 1) & (cmp.target != "mean")]
    name_in_t1 = {"her": "her SCM", "NDVI": E.NDVI_CHOSEN}
    for name in sets:
        m = name_in_t1.get(name, name.replace("LLM-FE, ", E.POOL_ARM + ", "))
        ref = dict(zip(t1[t1.method == m].target, t1[t1.method == m].value))
        mine = dict(zip(tab[tab.set == name].target, tab[tab.set == name].effect))
        d = max(abs(mine[t] - ref[t]) for t in T)
        assert d < 1e-9, (name, d)
    log.append("D1 ok: every set's per-target effect equals its Table 1 value (largest difference below 1e-9)")
    log.append("D2 ok: her weights times her donors' NDVI equal her scm_counterfactual at every month of her grid")

    compare_sets(sets, final_sets, P, T, coord, trait, km)

    cols = ["km", "d_temp", "d_precip", "d_elev", "d_forest", "d_agri", "level", "above", "r", "fit_rmse", "gap_jas",
            "effect", "n_eff", "w_max", "own_fit", "own_held", "overlap"]
    mean = tab.groupby("set", sort=False)[cols].mean()
    md = ["| set | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    md += [f"| {s} | " + " | ".join(f"{v:.4f}" for v in r) + " |" for s, r in zip(mean.index, mean.to_numpy())]
    (HERE / "donor_analysis.md").write_text("\n".join(md) + "\n")
    (HERE / "donor_analysis.log").write_text("\n".join(log) + "\n\n" + mean.to_string(float_format="%.4f") + "\n")
    print("\n".join(log))
    print(mean.to_string(float_format="%.4f"))


def compare_sets(sets, final_sets, P, T, coord, trait, km):
    """How different two donor sets are (Jun 2026-11-23: "how different are two sets of donors").
    Pairs: her and NDVI, her and each LLM-FE arm, NDVI and each LLM-FE arm. Window effect (her fit window), per target:
      shared     donors in both sets (an arm: mean over its three programs' sets)
      moved      half the sum over donors of |w_a - w_b| (an arm: its weights averaged over the three programs, whose
                 counterfactual is the arm's), 0 the same weights, 1 no weight on a common donor
      near_km    mean over set b's donors of the distance to the nearest donor of set a
      cf_pre     root mean square of counterfactual b minus counterfactual a over the fit months
      cf_post    mean of counterfactual b minus counterfactual a over her months after September 2024
    Swaps, window final (chosen on months before July 2024): for each target and program, the donors an LLM-FE program
    takes that the NDVI choice does not (in) and the NDVI donors it drops (out), each donor's NDVI RMSE to the target
    over the fit months and over July to September 2024, its correlation with the target over the fit months, its
    distance and its trait differences to the target, averaged over all swapped donors of the arm.
    Writes donor_sets.csv, donor_sets.md."""
    def mean_w(progs, t):
        us = sorted({u for W in progs for u in W[t]})
        return {u: float(np.mean([W[t].get(u, 0.0) for W in progs])) for u in us}

    def cf(w, m):
        return sum(x * P["ndvi"][(u, m)] for u, x in w.items())

    arms = [s for s in sets if s.startswith("LLM-FE")]
    pairs = [("her", "NDVI")] + [("her", a) for a in arms] + [("NDVI", a) for a in arms]
    rows = []
    for a, b in pairs:
        for t in T:
            train, post = H.months(t, "effect")
            wa, wb = mean_w(sets[a], t), mean_w(sets[b], t)
            sa = [set(W[t]) for W in sets[a]]
            sb = [set(W[t]) for W in sets[b]]
            union = set(wa) | set(wb)
            rows.append({"a": a, "b": b, "target": t,
                         "shared": float(np.mean([len(x & y) for x in sa for y in sb])),
                         "moved": 0.5 * sum(abs(wa.get(u, 0.0) - wb.get(u, 0.0)) for u in union),
                         "near_km": float(np.mean([min(km(coord[v], coord[u]) for u in sa[0]) for y in sb for v in y])),
                         "cf_pre": float(np.sqrt(np.mean([(cf(wb, m) - cf(wa, m)) ** 2 for m in train]))),
                         "cf_post": float(np.mean([cf(wb, m) - cf(wa, m) for m in post]))})
    pt = pd.DataFrame(rows)
    pmean = pt.groupby(["a", "b"], sort=False)[["shared", "moved", "near_km", "cf_pre", "cf_post"]].mean()

    srows = []
    for arm in arms:
        for i in range(3):
            for t in T:
                ftrain, fheld = H.months(t, "final")
                y = {m: P["ndvi"][(t, m)] for m in ftrain + fheld}
                nd, ll = set(final_sets["NDVI"][0][t]), set(final_sets[arm][i][t])
                for side, us in (("in", ll - nd), ("out", nd - ll)):
                    for u in us:
                        d = [P["ndvi"][(u, m)] for m in ftrain]
                        srows.append({"arm": arm, "side": side, "target": t, "program": i,
                                      "rmse_fit": sqrt(np.mean([(P["ndvi"][(u, m)] - y[m]) ** 2 for m in ftrain])),
                                      "rmse_held": sqrt(np.mean([(P["ndvi"][(u, m)] - y[m]) ** 2 for m in fheld])),
                                      "r_fit": float(np.corrcoef(d, [y[m] for m in ftrain])[0, 1]),
                                      "km": km(coord[t], coord[u]),
                                      **{k: abs(trait(u, v) - trait(t, v)) for k, v in TRAITS.items()}})
    sw = pd.DataFrame(srows)
    scols = ["rmse_fit", "rmse_held", "r_fit", "km", "d_temp", "d_precip", "d_elev", "d_forest", "d_agri"]
    smean = sw.groupby(["arm", "side"], sort=False)[scols].mean()
    scount = sw.groupby(["arm", "side"], sort=False).size()
    pt.to_csv(HERE / "donor_sets.csv", index=False)
    sw.to_csv(HERE / "donor_swaps.csv", index=False)
    md = ["| set a | set b | shared donors | weight moved | nearest donor of a, km | counterfactual difference "
          "before Helene, RMS | counterfactual b minus a after Helene |", "|---|---|---|---|---|---|---|"]
    md += [f"| {a} | {b} | {r.shared:.2f} | {r.moved:.3f} | {r.near_km:.0f} | {r.cf_pre:.4f} | {r.cf_post:+.4f} |"
           for (a, b), r in pmean.iterrows()]
    md += ["", "| arm | side | swapped donors | " + " | ".join(scols) + " |", "|---|---|---|" + "---|" * len(scols)]
    md += [f"| {a} | {s} | {scount[(a, s)]} | " + " | ".join(f"{v:.4f}" for v in r) + " |"
           for (a, s), r in zip(smean.index, smean.to_numpy())]
    (HERE / "donor_sets.md").write_text("\n".join(md) + "\n")
    print(pmean.to_string(float_format="%.4f"))
    print(pd.concat([scount.rename("n"), smean], axis=1).to_string(float_format="%.4f"))


SET_LABEL = {"her": "her donors", "NDVI": "chosen by NDVI"}
DATE = "2026-11-23"


def write_registry():
    """Registry rows for the numbers of the adoption report's donor tables, as the report prints them (means over the
    15 targets of donor_analysis.csv, donor_sets.csv and donor_swaps.csv), between <!-- HLS donor rows begin --> and
    <!-- HLS donor rows end --> in ../NUMBERS.md. Runs alone with:  python donor_analysis.py --registry"""
    a = pd.read_csv(HERE / "donor_analysis.csv").groupby("set", sort=False).mean(numeric_only=True)
    s = pd.read_csv(HERE / "donor_sets.csv").groupby(["a", "b"], sort=False).mean(numeric_only=True)
    sw = pd.read_csv(HERE / "donor_swaps.csv")
    swm = sw.groupby(["arm", "side"], sort=False).mean(numeric_only=True)
    swn = sw.groupby(["arm", "side"], sort=False).size()
    fmt = {"km": "{:,.0f}", "d_precip": "{:,.0f}", "d_agri": "{:.2f}", "level": "{:.3f}", "above": "{:.0%}",
           "r": "{:.2f}", "w_max": "{:.2f}", "fit_rmse": "{:.3f}"}
    reg = []
    for name, r in a.iterrows():
        label = SET_LABEL.get(name, name)
        for c, f in fmt.items():
            v = f.format(r[c]).rstrip("%")
            reg.append((f"hls_don_{tag(name)}_{c}", v, f"{c}, mean over 15 targets, {label}, her fit window",
                        str(HERE / "donor_analysis.csv"), "donor_analysis.py, see its docstring"))
    for (x, y), r in s.iterrows():
        for c, f in (("shared", "{:.2f}"), ("moved", "{:.2f}"), ("near_km", "{:,.0f}"), ("cf_pre", "{:.3f}"),
                     ("cf_post", "{:.3f}")):
            reg.append((f"hls_set_{tag(x + y)}_{c}", f.format(r[c]).replace("-0.000", "0.000"), f"{c}, {x} against {y}, mean over 15 targets",
                        str(HERE / "donor_sets.csv"), "donor_analysis.compare_sets"))
    for (arm, side), r in swm.iterrows():
        reg.append((f"hls_swap_{tag(arm + side)}_n", str(int(swn[(arm, side)])), f"swapped donors, {arm}, {side}",
                    str(HERE / "donor_swaps.csv"), "count over targets and programs, final window"))
        for c, f in (("rmse_fit", "{:.3f}"), ("rmse_held", "{:.3f}"), ("km", "{:,.0f}"), ("d_agri", "{:.2f}")):
            reg.append((f"hls_swap_{tag(arm + side)}_{c}", f.format(r[c]), f"{c}, {arm}, {side}",
                        str(HERE / "donor_swaps.csv"), "mean over swapped donors, final window"))
    reg_path = HERE.parent / "NUMBERS.md"
    text = reg_path.read_text()
    start, end = "<!-- HLS donor rows begin -->", "<!-- HLS donor rows end -->"
    block = start + "\n" + "\n".join("| " + " | ".join(x) + f" | {DATE} |" for x in reg) + "\n" + end
    if start in text:
        text = text.split(start)[0].rstrip("\n") + "\n" + block + "\n" + text.split(end)[1].lstrip("\n")
    else:
        text = text.rstrip("\n") + "\n" + block + "\n"
    reg_path.write_text(text)
    print(f"{len(reg)} registry rows written")


def tag(s):
    import hashlib
    return hashlib.md5(s.encode()).hexdigest()[:8]


if __name__ == "__main__":
    if "--registry" in sys.argv:
        write_registry()
    else:
        main()
        write_registry()
