"""Folders of the 15 Helene targets, each holding the target's rows of the NASS tables and one readable page.

    python nass_site_folders.py

Writes sites/<target>/<target>.md and sites/<target>/nass_<table>.csv for the tables cdl, csb, gridded, weekly,
narrative and usual of tables/. A table without rows for the target is skipped: no CSV and no section on the page.
No 2022 Census, no social media and no donor folders (plan of 2026-11-13).
"""
import shutil
from datetime import date

import pandas as pd

from nass_extract import HERE, LAST_WEEK, NAME, TAB

OUT = HERE / "sites"
AGRI = set(range(1, 62)) | set(range(66, 81)) | {92} | set(range(200, 256))   # CDL metadata: agricultural codes
NEWS_ISSUES = range(26, 30)                                                   # issues 26-24 to 29-24
YEARS = range(2017, 2025)


def tables():
    return {t: pd.read_csv(TAB / f"{t}.csv", dtype=str, keep_default_na=False)
            for t in ("cdl", "csb", "gridded", "weekly", "narrative", "usual")}


def rows_of(T, site):
    """The rows of each table for one target, by the rule of the plan's Decisions."""
    sid, st = site.site_id, site.state_alpha
    return {
        "cdl": T["cdl"][T["cdl"].site_id == sid],
        "csb": T["csb"][T["csb"].site_id == sid],
        "gridded": T["gridded"][T["gridded"].site_id == sid],
        "weekly": T["weekly"][T["weekly"].state_alpha == st],
        "narrative": T["narrative"] if st == "VA" else T["narrative"].iloc[0:0],
        "usual": T["usual"][T["usual"].state_alpha == st],
    }


REG = []                    # number registry rows of the page of REGISTRY_SITE, written to NUMBERS.md
REGISTRY_SITE = "T0001"     # the page that goes to Jun first (plan, Order of work step 5)
REG_KEY = {}


def register(site, key, header, rows, src):
    """One registry row per page cell that holds a digit, for the page of REGISTRY_SITE."""
    if site != REGISTRY_SITE:
        return
    for i, r in enumerate(rows):
        for j, cell in enumerate(r):
            if any(ch.isdigit() for ch in str(cell)) and j:
                REG.append([f"{site}_{key}_{i + 1}_{j + 1}", str(cell).replace("|", "/"),
                            f"{header[j]} of row '{r[0]}' in the {key} table of the {site} page", src,
                            "nass_site_folders.page, formatted from the CSV row", date.today().isoformat()])
            elif j == 0 and any(ch.isdigit() for ch in str(cell)):
                REG.append([f"{site}_{key}_{i + 1}_1", str(cell), f"{header[0]} of row {i + 1} in the {key} table of "
                            f"the {site} page", src, "nass_site_folders.page", date.today().isoformat()])


def md_table(header, rows, reg=None):
    if reg:
        register(reg[0], reg[1], header, rows, reg[2])
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
    return "\n".join(out)


def page(site, R):
    county = f"{site.county_name}, Virginia" if site.state_alpha == "VA" else f"{site.county_name}, {site.state_alpha}"
    parts = [f"# {site.site_id}",
             f"NASS crop information of target {site.site_id}, {county}. The full rows are in the CSV files of this "
             "folder.",
             md_table(["site", "latitude", "longitude", "county", "state"],
                      [[site.site_id, site.latitude, site.longitude, site.county_name, site.state_alpha]],
                      (site.site_id, "head", str(HERE / "sites.csv")))]


    c = R["cdl"]
    c = c[c.code.astype(int).isin(AGRI)]
    if len(c):
        rows = [[r.year, r.resolution_m, r.code, r.class_name, r.pixels, f"{100 * float(r.share):.3f}"]
                for r in c.sort_values(["year", "code"], key=lambda s: s.astype(int)).itertuples()]
        parts += ["## Crop maps of 2023 and 2024, agricultural classes",
                  md_table(["year", "pixel (m)", "code", "class", "pixels", "share of the patch (%)"], rows, (site.site_id, "cdl", str(OUT / site.site_id / "nass_cdl.csv"))),
                  "Pixels of the Cropland Data Layer in each agricultural class inside the 3,840 m patch of the target, "
                  "the 2023 map at 30 m and the 2024 map at 10 m."]

    c = R["csb"]
    if len(c):
        c = c.assign(area=c.area_in_patch_m2.astype(float)).sort_values("area", ascending=False)
        rows = [[r.CSBID, f"{r.area:,.0f}"] + [getattr(r, f"crop_{y}") for y in YEARS] for r in c.itertuples()]
        parts += ["## Crop rotation fields, 2017 to 2024",
                  md_table(["field", "area in the patch (m²)"] + [str(y) for y in YEARS], rows, (site.site_id, "csb", str(OUT / site.site_id / "nass_csb.csv"))),
                  "Fields of the Crop Sequence Boundaries 2017 to 2024 that meet the patch, with the area of each "
                  "inside the patch and its crop in each year."]

    c = R["gridded"]
    c = c[(c.week_ending == str(LAST_WEEK)) & (c.value != "")]
    if len(c):
        rows = [[r.crop, r.layer, f"{float(r.value):.3f}"] for r in c.sort_values(["crop", "layer"]).itertuples()]
        parts += [f"## Gridded crop progress and condition, week ending {LAST_WEEK}",
                  md_table(["crop", "layer", "value"], rows, (site.site_id, "gridded", str(OUT / site.site_id / "nass_gridded.csv"))),
                  f"Value of the Crop Progress and Condition Gridded Layers at the 9 km cell holding the target, week "
                  f"ending {LAST_WEEK}. Cells without a value are left out."]

    c = R["weekly"]
    c = c[c.week_ending == str(LAST_WEEK)]
    if len(c):
        rows = [[r.short_desc, r.Value] for r in c.sort_values("short_desc").itertuples()]
        parts += [f"## {NAME[site.state_alpha]} weekly crop progress and condition, week ending {LAST_WEEK}",
                  md_table(["item", "value"], rows, (site.site_id, "weekly", str(OUT / site.site_id / "nass_weekly.csv"))),
                  f"Quick Stats state weekly crop progress and condition of {NAME[site.state_alpha]}, week ending {LAST_WEEK}."]

    c = R["narrative"]
    c = c[c.issue.astype(int).isin(NEWS_ISSUES)]
    if len(c):
        rows = [[f"{r.issue}-24", r.week_ending, r.agricultural_news]
                for r in c.sort_values("issue", key=lambda s: s.astype(int)).itertuples()]
        parts += ["## Agricultural News of the Virginia weekly reports, issues 26-24 to 29-24",
                  md_table(["issue", "week ending", "Agricultural News"], rows, (site.site_id, "narrative", str(OUT / site.site_id / "nass_narrative.csv"))),
                  "The Agricultural News text of the Virginia Crop Progress and Condition reports, copied word for word."]

    c = R["usual"]
    if len(c):
        rows = [[r.crop, r.plant_begin, r.plant_most_active, r.plant_end, r.harvest_begin, r.harvest_most_active,
                 r.harvest_end] for r in c.itertuples()]
        parts += [f"## Usual planting and harvesting dates in {c.table.iloc[0]}",
                  md_table(["crop", "planting begins", "planting most active", "planting ends", "harvest begins",
                            "harvest most active", "harvest ends"], rows,
                           (site.site_id, "usual", str(OUT / site.site_id / "nass_usual.csv"))),
                  "Usual planting and harvesting dates of field crops by state, NASS release of 2010-10-29."]
    return "\n\n".join(parts) + "\n"


def main():
    sites = pd.read_csv(HERE / "sites.csv", dtype=str)
    targets = sites[sites.role == "target"]
    T = tables()
    if OUT.exists():
        shutil.rmtree(OUT)
    for site in targets.itertuples():
        d = OUT / site.site_id
        d.mkdir(parents=True)
        R = rows_of(T, site)
        for name, df in R.items():
            if len(df):
                df.to_csv(d / f"nass_{name}.csv", index=False)
        (d / f"{site.site_id}.md").write_text(page(site, R))
        print(site.site_id, sorted(n for n, df in R.items() if len(df)))
    today = date.today().isoformat()
    fixed = [
        ["patch_side_m", "3,840", "side of the square patch around a site, metres", str(HERE.parents[1] / "HLS/treatment/2y_daily/treatment_daily_2yr_config.json"), "patch_side_m", today],
        ["cdl_2023_pixel_m", "30", "pixel of the 2023 Cropland Data Layer, metres", str(TAB / "cdl.csv"), "resolution_m of year 2023", today],
        ["cdl_2024_pixel_m", "10", "pixel of the 2024 Cropland Data Layer, metres", str(TAB / "cdl.csv"), "resolution_m of year 2024", today],
        ["gridded_cell_km", "9", "cell of the Crop Progress and Condition Gridded Layers, kilometres", "https://www.nass.usda.gov/Research_and_Science/Crop_Progress_Gridded_Layers/metadata/metadata_CropProgress.htm", "metadata, read 2026-11-12", today],
        ["news_first_issue", "26", "first Virginia weekly report issue on the page, issue 26-24", str(TAB / "narrative.csv"), "NEWS_ISSUES", today],
        ["news_last_issue", "29", "last Virginia weekly report issue on the page, issue 29-24", str(TAB / "narrative.csv"), "NEWS_ISSUES", today],
        ["usual_release_day", "29", "day of the release 2010-10-29 of the usual dates", str(HERE / "downloads/planting-10-29-2010.zip"), "file name", today],
    ]
    lines = ["# Numbers of the target pages", "",
             f"Rows for the page of {REGISTRY_SITE}, written by nass_site_folders.py.", "",
             "| name | value | what it counts | source file | how it is computed | date read |", "|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(r) + " |" for r in fixed + REG]
    (HERE / "NUMBERS.md").write_text("\n".join(lines) + "\n")
    print("NUMBERS.md", len(fixed) + len(REG), "rows")


if __name__ == "__main__":
    main()
