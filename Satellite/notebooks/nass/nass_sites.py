"""Sites of the NASS tables: the 15 step 2 targets and the 81 donors of their with-donors prompts.

    python nass_sites.py    writes sites.csv

Each site gets its state and county from the 2024 TIGER/Line county polygon that contains its coordinates.
"""
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd

HERE = Path(__file__).resolve().parent
SAT = HERE.parents[1]
PROMPTS = SAT / "notebooks" / "prompt_real" / "prompts.jsonl"
TREAT = SAT / "HLS" / "treatment" / "treatment_sites.csv"
PAIRS = SAT / "HLS" / "conus_random10" / "conus_random10_matched_pairs.csv"
TIGER = HERE / "downloads" / "tl_2024_us_county.zip"

STATE_ALPHA = {
    "01": "AL", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT", "10": "DE", "11": "DC", "12": "FL",
    "13": "GA", "16": "ID", "17": "IL", "18": "IN", "19": "IA", "20": "KS", "21": "KY", "22": "LA", "23": "ME",
    "24": "MD", "25": "MA", "26": "MI", "27": "MN", "28": "MS", "29": "MO", "30": "MT", "31": "NE", "32": "NV",
    "33": "NH", "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND", "39": "OH", "40": "OK", "41": "OR",
    "42": "PA", "44": "RI", "45": "SC", "46": "SD", "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA",
    "53": "WA", "54": "WV", "55": "WI", "56": "WY",
}


def site_list():
    prompts = [json.loads(l) for l in open(PROMPTS)]
    prompts = [p for p in prompts if p["method"] == "with_donors"]
    targets = sorted({p["site"] for p in prompts})
    donor_of = {}
    for p in prompts:
        for d in p["donors"]:
            donor_of.setdefault(d, set()).add(p["site"])
    treat = pd.read_csv(TREAT, float_precision="round_trip").set_index("site_id")
    pairs = pd.read_csv(PAIRS, float_precision="round_trip")
    ctrl = pairs.drop_duplicates("control_id").set_index("control_id")
    rows = [{"site_id": t, "role": "target", "target": t,
             "latitude": treat.at[t, "latitude"], "longitude": treat.at[t, "longitude"]} for t in targets]
    for d in sorted(donor_of):
        rows.append({"site_id": d, "role": "donor", "target": ";".join(sorted(donor_of[d])),
                     "latitude": ctrl.at[d, "control_latitude"], "longitude": ctrl.at[d, "control_longitude"]})
    return pd.DataFrame(rows)


def add_county(sites):
    counties = gpd.read_file(f"zip://{TIGER}")[["STATEFP", "COUNTYFP", "GEOID", "NAMELSAD", "geometry"]]
    pts = gpd.GeoDataFrame(sites, geometry=gpd.points_from_xy(sites.longitude, sites.latitude), crs="EPSG:4326")
    pts = pts.to_crs(counties.crs)
    j = gpd.sjoin(pts, counties, how="left", predicate="within")
    if j.index.duplicated().any() or j.GEOID.isna().any():
        raise SystemExit(f"sites in no county or in two: {list(j.loc[j.GEOID.isna(), 'site_id'])}")
    out = sites.copy()
    out["state_fips"] = j.STATEFP.values
    out["state_alpha"] = [STATE_ALPHA[s] for s in j.STATEFP]
    out["county_fips"] = j.GEOID.values
    out["county_name"] = j.NAMELSAD.values
    return out


if __name__ == "__main__":
    sites = add_county(site_list())
    sites.to_csv(HERE / "sites.csv", index=False)
    print(sites.role.value_counts().to_dict(), "states", sites.state_alpha.nunique(), "counties", sites.county_fips.nunique())
    print(sites[sites.role == "target"][["site_id", "county_name", "state_alpha"]].to_string(index=False))
