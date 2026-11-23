"""NASS tables of the Helene targets and their donors, from the files in downloads/.

    python nass_extract.py [part ...]     parts: usual gridded narrative cdl csb weekly; none means all

Each part writes one CSV in tables/. Only content describing the season up to the week ending 2024-09-22 enters.
"""
import csv
import io
import re
import subprocess
import sys
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DOWN = HERE / "downloads"
TAB = HERE / "tables"
LAST_WEEK = date(2024, 9, 22)
NAME = {"AL": "Alabama", "AR": "Arkansas", "AZ": "Arizona", "CA": "California", "CO": "Colorado",
        "CT": "New England", "IA": "Iowa", "ID": "Idaho", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
        "MO": "Missouri", "MS": "Mississippi", "MT": "Montana", "NE": "Nebraska", "NM": "New Mexico",
        "NV": "Nevada", "NY": "New York", "OK": "Oklahoma", "SD": "South Dakota", "TX": "Texas", "UT": "Utah",
        "VA": "Virginia", "WA": "Washington", "WY": "Wyoming"}


def sites():
    return pd.read_csv(HERE / "sites.csv", dtype={"state_fips": str, "county_fips": str}, float_precision="round_trip")


# usual planting and harvesting dates, release of 2010-10-29, the by-crop table of each state
def usual():
    raw = zipfile.ZipFile(DOWN / "planting-10-29-2010.zip").read("fcda_all_tables.csv").decode("cp1252")
    rows = list(csv.reader(io.StringIO(raw)))
    table_of = {}
    for r in rows:
        m = re.match(r"Usual Planting and Harvesting Dates by Crop – (.+)$", r[2]) if r[1] == "t" else None
        if m:
            table_of[m.group(1)] = r[0]
    cols = ["harvested_2009_1000_acres", "plant_begin", "plant_most_active", "plant_end",
            "harvest_begin", "harvest_most_active", "harvest_end"]
    out = []
    for st in sorted(sites().state_alpha.unique()):
        t = table_of[NAME[st]]
        for r in rows:
            if r[0] == t and r[1] == "d" and r[2]:
                out.append({"state_alpha": st, "table": NAME[st], "crop": r[2], **dict(zip(cols, r[3:10]))})
    return pd.DataFrame(out)


# gridded crop progress and condition layers of 2024, value at the 9 km cell holding each site
def week_ending(w):
    """NASS week w of 2024 ends on the Sunday 2024-09-22 + 7 (w - 38); checked against each layer's creation
    date, the Monday after, in nass_tests.py."""
    return date(2024, 9, 22) + timedelta(days=7 * (w - 38))


def gridded():
    import rasterio
    from pyproj import Transformer
    s = sites()
    outer = zipfile.ZipFile(DOWN / "cpc2024.zip")
    out = []
    for crop, inner_name in (("corn", "corn/cpccorn2024.zip"), ("cotton", "cotton/cpccotton2024.zip"),
                             ("soybeans", "soy/cpcsoy2024.zip"), ("winter wheat", "wheat/cpcwheat2024.zip")):
        inner = zipfile.ZipFile(io.BytesIO(outer.read("cpc2024/" + inner_name)))
        for name in inner.namelist():
            m = re.match(r"(progress|condition)/\w+?24w(\d+)\.tif$", name)
            if not m or week_ending(int(m.group(2))) > LAST_WEEK:
                continue
            path = f"/vsizip//vsizip/{DOWN / 'cpc2024.zip'}/cpc2024/{inner_name}/{name}"
            with rasterio.open(path) as r:
                xs, ys = Transformer.from_crs("EPSG:4326", r.crs, always_xy=True).transform(
                    s.longitude.values, s.latitude.values)
                vals = [v[0] for v in r.sample(zip(xs, ys))]
                nod = r.nodata
            for sid, v in zip(s.site_id, vals):
                out.append({"site_id": sid, "crop": crop, "layer": m.group(1), "week": int(m.group(2)),
                            "week_ending": week_ending(int(m.group(2))).isoformat(),
                            "value": np.nan if v == nod else float(v)})
    return pd.DataFrame(out)


# Agricultural News of the Virginia weekly reports, issues 1-24 to 29-24
def narrative():
    out = []
    for pdf in sorted((DOWN / "va_weekly").glob("wth*24.pdf")):
        text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
        flat = " ".join(text.split())
        issue = re.search(r"Issue:\s*(\d+)-24", flat).group(1)
        released = re.search(r"Released:\s*([A-Z][a-z]+ \d{1,2}, 2024)", flat).group(1)
        we = re.search(r"for week ending (\d{1,2})/(\d{1,2})/24", flat)
        wend = date(2024, int(we.group(1)), int(we.group(2)))
        news = re.search(r"Agricultural News:\s*(.+?)(?=\s+(?:- Represents zero|SOIL MOISTURE|TOPSOIL|CROP CONDITIONS|CROP PROGRESS))",
                         flat)
        if wend > LAST_WEEK:
            continue
        out.append({"file": pdf.name, "issue": int(issue), "released": released, "week_ending": wend.isoformat(),
                    "agricultural_news": news.group(1) if news else ""})
    return pd.DataFrame(out).sort_values("issue")


# Cropland Data Layer 2023 (30 m) and 2024 (10 m): share of the patch in each class
HALF = 3840 / 2             # patch_side_m of HLS/treatment/2y_daily/treatment_daily_2yr_config.json, EPSG:5070


def class_names(year):
    """code -> class name, from the Enumerated_Domain list of the year's FGDC metadata inside its zip."""
    z = zipfile.ZipFile(DOWN / f"{year}_{'30m' if year == 2023 else '10m'}_cdls.zip")
    htm = [n for n in z.namelist() if n.startswith("metadata_") and n.endswith(".htm")][0]
    text = z.read(htm).decode("utf-8", "replace")
    names = {int(c): n.strip() for c, n in re.findall(r"&quot;(\d+)&quot;\s+([^\n<]+)", text)}
    return names


def cdl():
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import from_bounds
    s = sites()
    out = []
    for year, res in ((2023, 30), (2024, 10)):
        names = class_names(year)
        with rasterio.open(f"/vsizip/{DOWN}/{year}_{res}m_cdls.zip/{year}_{res}m_cdls.tif") as r:
            assert r.crs.to_epsg() == 5070
            xs, ys = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform(
                s.longitude.values, s.latitude.values)
            for sid, x, y in zip(s.site_id, xs, ys):
                w = from_bounds(x - HALF, y - HALF, x + HALF, y + HALF, r.transform).round_offsets().round_lengths()
                a = r.read(1, window=w)
                codes, counts = np.unique(a, return_counts=True)
                for c, n in zip(codes, counts):
                    out.append({"site_id": sid, "year": year, "resolution_m": res, "code": int(c),
                                "class_name": names.get(int(c), ""), "pixels": int(n), "share": n / a.size})
                print(year, sid, a.shape, flush=True)
    return pd.DataFrame(out)


# Crop Sequence Boundaries 2017-2024: every field polygon that meets the patch
def csb():
    import geopandas as gpd
    import pyogrio
    from pyproj import Transformer
    from shapely.geometry import box
    s = sites()
    p = f"/vsizip/{DOWN}/NationalCSB_2017-2024_rev23.zip/NationalCSB_2017-2024_rev23/CSB1724.gdb"
    crs = pyogrio.read_info(p, layer="national1724")["crs"]
    names = class_names(2024)
    xs, ys = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(s.longitude.values, s.latitude.values)
    years = [f"CDL{y}" for y in range(2017, 2025)]
    out = []
    for sid, x, y in zip(s.site_id, xs, ys):
        sq = box(x - HALF, y - HALF, x + HALF, y + HALF)
        f = pyogrio.read_dataframe(p, layer="national1724", bbox=sq.bounds)
        if len(f):
            f = gpd.GeoDataFrame(f, geometry="geometry", crs=crs)
            f["area_in_patch_m2"] = f.geometry.intersection(sq).area
            f = f[f.area_in_patch_m2 > 0]
        for row in f.itertuples() if len(f) else []:
            rec = {"site_id": sid, "CSBID": row.CSBID, "area_in_patch_m2": row.area_in_patch_m2,
                   "share_of_patch": row.area_in_patch_m2 / sq.area}
            for yc in years:
                code = int(getattr(row, yc))
                rec[f"code_{yc[3:]}"] = code
                rec[f"crop_{yc[3:]}"] = names.get(code, "")
            out.append(rec)
        print("csb", sid, len(f), flush=True)
    return pd.DataFrame(out)


# Quick Stats state weekly crop progress and condition of 2024, every record of the sites' states up to LAST_WEEK
WEEKLY_FIELDS = ["state_alpha", "commodity_desc", "statisticcat_desc", "unit_desc", "short_desc",
                 "reference_period_desc", "week_ending", "Value"]


def weekly():
    import json
    out = []
    for st in sorted(sites().state_alpha.unique()):
        for cat in ("progress", "condition"):
            f = DOWN / "quickstats" / f"weekly2024_{cat}_{st}.json"
            rec = json.load(open(f))["data"]
            out += [{k: r[k] for k in WEEKLY_FIELDS} for r in rec if date.fromisoformat(r["week_ending"]) <= LAST_WEEK]
    return pd.DataFrame(out, columns=WEEKLY_FIELDS).sort_values(["state_alpha", "short_desc", "week_ending"])


PARTS = {"usual": usual, "gridded": gridded, "narrative": narrative, "cdl": cdl, "csb": csb, "weekly": weekly}

if __name__ == "__main__":
    TAB.mkdir(exist_ok=True)
    for part in sys.argv[1:] or list(PARTS):
        df = PARTS[part]()
        df.to_csv(TAB / f"{part}.csv", index=False)
        print(part, df.shape)
