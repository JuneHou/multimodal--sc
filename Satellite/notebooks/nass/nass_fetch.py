"""NASS and TIGER files for the Helene targets and their donors, and the Quick Stats queries.

    python nass_fetch.py --list         every published file with its URL and size in bytes, nothing downloaded
    python nass_fetch.py --files        download the published files into downloads/
    python nass_fetch.py --quickstats   the Quick Stats queries for the states and counties of sites.csv,
                                        key read from the environment variable NASS_API_KEY

The key is never printed or written to any file.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
DOWN = HERE / "downloads"
NASS = "https://www.nass.usda.gov"
VA = NASS + "/sites/default/files/Statistics_by_State/Virginia/Publications/Crop_Progress_&_Condition/2024/"
LAST_VA_ISSUE = 29          # issue 29-24, the week ending 2024-09-22, the last week ending before 2024-09-27
LAST_WEEK = "2024-09-22"
QS = "https://quickstats.nass.usda.gov/api/"

FILES = {
    "tl_2024_us_county.zip": "https://www2.census.gov/geo/tiger/TIGER2024/COUNTY/tl_2024_us_county.zip",
    "2023_30m_cdls.zip": NASS + "/sites/default/files/Research_and_Science/Cropland/Release/datasets/2023_30m_cdls.zip",
    "2024_10m_cdls.zip": NASS + "/sites/default/files/Research_and_Science/Cropland/Release/datasets/2024_10m_cdls.zip",
    "NationalCSB_2017-2024_rev23.zip": NASS + "/sites/default/files/Research_and_Science/Crop-Sequence-Boundaries/datasets/NationalCSB_2017-2024_rev23.zip",
    "cpc2024.zip": NASS + "/sites/default/files/Research_and_Science/Crop_Progress_Gridded_Layers/datasets/cpc2024.zip",
    "planting-10-29-2010.zip": "https://esmis.nal.usda.gov/sites/default/release-files/vm40xr56k/dv13zw65p/p5547v35k/planting-10-29-2010.zip",
}
FILES.update({f"va_weekly/wth{i:02d}24.pdf": VA + f"wth{i:02d}24.pdf" for i in range(1, LAST_VA_ISSUE + 1)})


def size(url):
    r = requests.head(url, allow_redirects=True, timeout=60)
    r.raise_for_status()
    return int(r.headers.get("content-length", -1))


def list_files():
    total = 0
    for name, url in FILES.items():
        n = size(url)
        total += max(n, 0)
        print(f"{n:>14,d}  {name}  {url}")
    print(f"{total:>14,d}  total of {len(FILES)} files")


CHUNK = 100 * 2 ** 20       # bytes per range request
TRIES = 5                   # tries per range request, 30 s apart


def download(name, url):
    """Download in byte ranges, resuming from a partial file. The NASS server answers most full GETs of its large
    files with HTTP 500 and every range request tried with 206 (2026-11-12)."""
    import time
    out = DOWN / name
    total = size(url)
    if out.exists() and out.stat().st_size == total:
        print("have", name)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + ".part")
    done = part.stat().st_size if part.exists() else 0
    with open(part, "ab") as f:
        while done < total:
            end = min(done + CHUNK, total) - 1
            for k in range(TRIES):
                try:
                    r = requests.get(url, headers={"Range": f"bytes={done}-{end}"}, timeout=600)
                    if r.status_code == 206 and len(r.content) == end - done + 1:
                        break
                    err = f"HTTP {r.status_code}, {len(r.content)} bytes"
                except requests.RequestException as ex:
                    err = str(ex)
                if k == TRIES - 1:
                    raise requests.RequestException(f"bytes {done}-{end}: {err}")
                time.sleep(30)
            f.write(r.content)
            done = end + 1
    if part.stat().st_size != total:
        raise requests.RequestException(f"size {part.stat().st_size} != {total}")
    part.rename(out)
    print("got", name, out.stat().st_size)


QS_RETRY_CODES = (403, 429)     # plan departure 6 (b), Jun "6. retry" (2026-11-13)
QS_RETRIES = 5                  # as RATE_LIMIT_RETRIES of notebooks/llm_band_sc/lb_skill_run.py
QS_WAIT = 60                    # seconds, as RATE_LIMIT_WAIT there


def qs_call(key, endpoint, params, timeout):
    """One request to a Quick Stats endpoint. A 403 or 429 reply is retried up to five times, 60 s apart. On any
    other failure, or after the fifth retry, it stops with the query and the server's reply, with the key removed,
    since an exception from requests carries the full URL and so the key."""
    import time
    for k in range(QS_RETRIES + 1):
        try:
            r = requests.get(QS + endpoint, params=dict(params, key=key, format="JSON"), timeout=timeout)
        except requests.RequestException as ex:
            sys.exit(f"{endpoint} {type(ex).__name__} for {params}: {str(ex).replace(key, '<key>')}")
        if r.status_code in QS_RETRY_CODES and k < QS_RETRIES:
            print(f"    HTTP {r.status_code}; waiting {QS_WAIT}s", flush=True)
            time.sleep(QS_WAIT)
            continue
        if r.status_code != 200:
            sys.exit(f"{endpoint} HTTP {r.status_code} for {params}: {r.text[:500].replace(key, '<key>')}")
        return r.json()


def qs_get(key, params):
    """One Quick Stats query; returns its records, or [] when the query matches nothing."""
    count = int(qs_call(key, "get_counts/", params, 120)["count"])
    if count == 0:
        return []
    if count > 50000:
        sys.exit(f"query over 50,000 records: {params}")
    return qs_call(key, "api_GET/", params, 600)["data"]


def quickstats():
    key = os.environ.get("NASS_API_KEY")
    if not key:
        sys.exit("export NASS_API_KEY first")
    import pandas as pd
    sites = pd.read_csv(HERE / "sites.csv", dtype=str)
    out = DOWN / "quickstats"
    out.mkdir(parents=True, exist_ok=True)
    for fips in sorted(sites.county_fips.unique()):
        params = {"source_desc": "CENSUS", "year": "2022", "agg_level_desc": "COUNTY", "sector_desc": "CROPS",
                  "statisticcat_desc": "AREA HARVESTED", "unit_desc": "ACRES", "domain_desc": "TOTAL",
                  "state_fips_code": fips[:2], "county_code": fips[2:]}
        rec = qs_get(key, params)
        json.dump({"params": params, "data": rec}, open(out / f"census2022_county_{fips}.json", "w"))
        print("census", fips, len(rec))
    for st in sorted(sites.state_alpha.unique()):
        for cat in ("PROGRESS", "CONDITION"):
            params = {"source_desc": "SURVEY", "year": "2024", "agg_level_desc": "STATE", "freq_desc": "WEEKLY",
                      "sector_desc": "CROPS", "statisticcat_desc": cat, "state_alpha": st}
            rec = qs_get(key, params)
            json.dump({"params": params, "data": rec}, open(out / f"weekly2024_{cat.lower()}_{st}.json", "w"))
            print("weekly", cat, st, len(rec))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--files", action="store_true")
    g.add_argument("--quickstats", action="store_true")
    a = a.parse_args()
    if a.list:
        list_files()
    elif a.files:
        failed = []
        for name, url in FILES.items():
            try:
                download(name, url)
            except requests.RequestException as ex:
                print("FAILED", name, ex)
                failed.append(name)
        if failed:
            sys.exit(f"failed: {failed}")
    else:
        quickstats()
