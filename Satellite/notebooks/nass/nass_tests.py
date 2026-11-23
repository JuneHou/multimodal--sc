"""Gates of the NASS plan (Verification) and of the target folder plan (S1, S2). A gate whose input is not yet built is reported as not run.

    python nass_tests.py
"""
import io
import json
import re
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from nass_extract import DOWN, HERE, LAST_WEEK, TAB, week_ending

SAT = HERE.parents[1]
RESULTS = []


def gate(name, ok, detail=""):
    RESULTS.append((name, ok))
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))


def not_run(name, why):
    RESULTS.append((name, None))
    print(f"NOT RUN {name}  {why}")


def g1_sites():
    s = pd.read_csv(HERE / "sites.csv", float_precision="round_trip")
    P = [json.loads(l) for l in open(SAT / "notebooks/prompt_real/prompts.jsonl")]
    P = [p for p in P if p["method"] == "with_donors"]
    donors = {d for p in P for d in p["donors"]}
    targets = {p["site"] for p in P}
    gate("G1 sites are the 15 targets and the donors of the with-donors prompts",
         set(s[s.role == "donor"].site_id) == donors and set(s[s.role == "target"].site_id) == targets,
         f"{len(targets)} targets, {len(donors)} donors")
    treat = pd.read_csv(SAT / "HLS/treatment/treatment_sites.csv", float_precision="round_trip").set_index("site_id")
    pairs = pd.read_csv(SAT / "HLS/conus_random10/conus_random10_matched_pairs.csv", float_precision="round_trip").drop_duplicates("control_id")
    pairs = pairs.set_index("control_id")
    bad = []
    for r in s.itertuples():
        lat, lon = ((treat.at[r.site_id, "latitude"], treat.at[r.site_id, "longitude"]) if r.role == "target" else
                    (pairs.at[r.site_id, "control_latitude"], pairs.at[r.site_id, "control_longitude"]))
        if (lat, lon) != (r.latitude, r.longitude):
            bad.append(r.site_id)
    gate("G1 coordinates equal their files", not bad, f"differ: {bad}" if bad else "")


def g2_time():
    for part in ("gridded", "narrative", "weekly"):
        f = TAB / f"{part}.csv"
        if not f.exists():
            not_run(f"G2 no week after {LAST_WEEK} in {part}", "table not built")
            continue
        d = pd.read_csv(f)
        gate(f"G2 no week after {LAST_WEEK} in {part}", (pd.to_datetime(d.week_ending).dt.date <= LAST_WEEK).all(),
             f"last week {d.week_ending.max()}")
    f = TAB / "census.csv"
    if f.exists():
        d = pd.read_csv(f)
        gate("G2 county table holds only the 2022 Census", set(d.year.astype(str)) == {"2022"} and
             set(d.source_desc) == {"CENSUS"})
    else:
        not_run("G2 county table holds only the 2022 Census", "table not built")


def g_weeks():
    """week numbers map to week-ending dates: each layer was created on the Monday or Tuesday after its week ended,
    the days NASS releases its weekly report (Virginia issues 12-24 and 26-24 were released on a Tuesday)."""
    outer = zipfile.ZipFile(DOWN / "cpc2024.zip")
    inner = zipfile.ZipFile(io.BytesIO(outer.read("cpc2024/corn/cpccorn2024.zip")))
    bad, tuesday = [], []
    for name in inner.namelist():
        m = re.match(r"progress/cornProg24w(\d+)\.tif\.xml$", name)
        if m:
            created = re.search(r"<CreaDate>(\d{8})</CreaDate>", inner.read(name).decode("utf-8", "replace")).group(1)
            created = date(int(created[:4]), int(created[4:6]), int(created[6:]))
            lag = (created - week_ending(int(m.group(1)))).days
            if lag == 2:
                tuesday.append(m.group(1))
            elif lag != 1:
                bad.append((m.group(1), str(created)))
    gate("week numbers: each corn progress layer created the Monday or Tuesday after its week ends", not bad,
         f"Tuesday weeks {tuesday}" + (f", other {bad}" if bad else ""))


def g3_virginia():
    f = TAB / "weekly.csv"
    if not f.exists():
        not_run("G3 Virginia week ending 2024-09-22 equals issue 29-24", "Quick Stats not yet run")
        return
    d = pd.read_csv(f)
    d = d[(d.state_alpha == "VA") & (d.week_ending == "2024-09-22")]
    printed = {"CORN - CONDITION, MEASURED IN PCT VERY POOR": 22, "CORN - CONDITION, MEASURED IN PCT POOR": 40,
               "CORN - CONDITION, MEASURED IN PCT FAIR": 29, "CORN - CONDITION, MEASURED IN PCT GOOD": 9}
    got = {k: d.loc[d.short_desc == k, "Value"].astype(float).tolist() for k in printed}
    gate("G3 Virginia corn condition of the week ending 2024-09-22 equals issue 29-24",
         all(got[k] == [v] for k, v in printed.items()), str(got))


def g4_cdl():
    f = TAB / "cdl.csv"
    if not f.exists():
        not_run("G4 crop map shares sum to 1", "table not built")
        return
    d = pd.read_csv(f)
    s = d.groupby(["site_id", "year"]).share.sum()
    gate("G4 crop map shares sum to 1 within 0.0001", ((s - 1).abs() <= 1e-4).all(), f"{len(s)} site-years")


def g5_gridded():
    d = pd.read_csv(TAB / "gridded.csv")
    p = d[d.layer == "progress"].value.dropna()
    gate("G5 every progress index lies in [0, 1]", ((p >= 0) & (p <= 1)).all(), f"{len(p)} values")
    s = pd.read_csv(HERE / "sites.csv").set_index("site_id")
    last = d[(d.week_ending == str(LAST_WEEK)) & (d.layer == "progress")]
    miss = last[last.value.isna()].groupby("crop").site_id.apply(lambda x: ", ".join(f"{i} {s.at[i, 'state_alpha']}" for i in x))
    print("sites without a value in the week ending 2024-09-22:")
    for crop, ids in miss.items():
        print(f"  {crop}: {ids}")


def page_tables(md):
    """Each Markdown table of a page as (heading, header, rows)."""
    out, head, cur = [], "", None
    for line in md.splitlines():
        if line.startswith("## "):
            head = line[3:]
        if line.startswith("| ") and cur is None:
            cur = (head, [c.strip() for c in line.strip("|").split("|")], [])
        elif line.startswith("|---"):
            continue
        elif line.startswith("| ") and cur is not None:
            cur[2].append([c.strip() for c in line.strip("|").split("|")])
        elif cur is not None:
            out.append(cur); cur = None
    if cur is not None:
        out.append(cur)
    return out


def s1_folders():
    sites = pd.read_csv(HERE / "sites.csv", dtype=str)
    out = HERE / "sites"
    if not out.exists():
        not_run("S1 folders are the 15 targets", "sites/ not built")
        return
    got = {p.name for p in out.iterdir() if p.is_dir()}
    gate("S1 folders are the 15 targets, no donor folder", got == set(sites[sites.role == "target"].site_id),
         f"{len(got)} folders")


def s2_rows():
    from nass_site_folders import AGRI, NEWS_ISSUES, rows_of, tables
    out = HERE / "sites"
    if not out.exists():
        not_run("S2 rows", "sites/ not built")
        return
    sites = pd.read_csv(HERE / "sites.csv", dtype=str)
    T = tables()
    bad_csv, bad_page = [], []
    for site in sites[sites.role == "target"].itertuples():
        d = out / site.site_id
        R = rows_of(T, site)
        for name, want in R.items():
            f = d / f"nass_{name}.csv"
            if len(want) == 0:
                if f.exists():
                    bad_csv.append(f"{site.site_id} {name}: file for a source without rows")
                continue
            got = pd.read_csv(f, dtype=str, keep_default_na=False)
            if not got.reset_index(drop=True).equals(want.reset_index(drop=True)):
                bad_csv.append(f"{site.site_id} {name}")
        for head, header, rows in page_tables((d / f"{site.site_id}.md").read_text()):
            if head.startswith("Crop maps"):
                c = pd.read_csv(d / "nass_cdl.csv", dtype=str).set_index(["year", "code"])
                ok = len(rows) == sum(int(x) in AGRI for x in c.index.get_level_values(1))
                for y, _, code, cls, px, sh in rows:
                    r = c.loc[(y, code)]
                    ok &= r.class_name == cls and r.pixels == px and abs(100 * float(r.share) - float(sh)) <= 0.0005
            elif head.startswith("Crop rotation"):
                c = pd.read_csv(d / "nass_csb.csv", dtype=str).set_index("CSBID")
                ok = len(rows) == len(c)
                for r in rows:
                    w = c.loc[r[0]]
                    ok &= abs(float(w.area_in_patch_m2) - float(r[1].replace(",", ""))) <= 0.5
                    ok &= r[2:] == [w[f"crop_{y}"] for y in range(2017, 2025)]
            elif head.startswith("Gridded"):
                c = pd.read_csv(d / "nass_gridded.csv", dtype=str, keep_default_na=False)
                c = c[(c.week_ending == str(LAST_WEEK)) & (c.value != "")].set_index(["crop", "layer"])
                ok = len(rows) == len(c) and all(abs(float(c.loc[(cr, ly), "value"]) - float(v)) <= 0.0005
                                                 for cr, ly, v in rows)
            elif head.endswith(f"weekly crop progress and condition, week ending {LAST_WEEK}"):
                c = pd.read_csv(d / "nass_weekly.csv", dtype=str, keep_default_na=False)
                c = c[c.week_ending == str(LAST_WEEK)].set_index("short_desc").Value
                ok = len(rows) == len(c) and all(c[k] == v for k, v in rows)
            elif head.startswith("Agricultural News"):
                c = pd.read_csv(d / "nass_narrative.csv", dtype=str, keep_default_na=False)
                c = c[c.issue.astype(int).isin(NEWS_ISSUES)].set_index("issue")
                ok = len(rows) == len(c) and all(c.loc[i.split("-")[0], "week_ending"] == w and
                                                 c.loc[i.split("-")[0], "agricultural_news"].replace("|", "/") == t
                                                 for i, w, t in rows)
            elif head.startswith("Usual"):
                c = pd.read_csv(d / "nass_usual.csv", dtype=str, keep_default_na=False)
                cols = ["crop", "plant_begin", "plant_most_active", "plant_end", "harvest_begin",
                        "harvest_most_active", "harvest_end"]
                ok = rows == c[cols].values.tolist()
            else:
                s = sites.set_index("site_id").loc[site.site_id]
                ok = rows == [[site.site_id, s.latitude, s.longitude, s.county_name, s.state_alpha]]
            if not ok:
                bad_page.append(f"{site.site_id} {head or 'head table'}")
    gate("S2 every CSV of a target equals its table rows, and no CSV for a source without rows", not bad_csv,
         str(bad_csv[:5]))
    gate("S2 every page table equals its CSV rows", not bad_page, str(bad_page[:5]))


if __name__ == "__main__":
    g1_sites(); g2_time(); g_weeks(); g3_virginia(); g4_cdl(); g5_gridded(); s1_folders(); s2_rows()
    failed = [n for n, ok in RESULTS if ok is False]
    print("failed:", failed if failed else "none", "| not run:", [n for n, ok in RESULTS if ok is None])
    raise SystemExit(1 if failed else 0)
