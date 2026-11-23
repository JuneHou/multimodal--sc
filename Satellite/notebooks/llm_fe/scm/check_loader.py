"""check_loader (2026-11-18) — her notebook 15 TIFF loader (Block 2, cell 4, executed from the notebook file unchanged)
on the notebook 10 monthly composites, compared with lb_features_monthly.csv (her notebook 10 extraction) for the
targets and donors 1 to 5. No model call. Runs in /data/wang/junh/envs/satellite."""
import json, re
from pathlib import Path
import numpy as np, pandas as pd, rasterio
ROOT = Path(__file__).resolve().parents[3]
nb = json.load(open(ROOT / "data/scripts/scripts/validation/three_methods/15_p21_p24_common_validation_all_heldout.ipynb"))
src = "".join(nb["cells"][4]["source"])
ns = dict(re=re, np=np, pd=pd, rasterio=rasterio, Path=Path, display=print,
          MONTHLY_DIR=ROOT / "data/monthly_long_datasets",
          BANDS={"sentinel1": ["VV", "VH", "VV_minus_VH"], "sentinel2": ["B2", "B3", "B4", "B8", "B11", "B12", "NDVI", "NDWI"]},
          CLEAN_PRE_END=pd.Timestamp("2024-08-01"), FIRST_POST_MONTH=pd.Timestamp("2024-09-01"))
exec(src, ns)
fp, cf = ns["feature_panel"], ns["cf_map"]
print("PRE_MONTHS", [str(m)[:7] for m in ns["PRE_MONTHS"]])
print("donors per target", sorted({len(v) for v in cf.values()}), "targets", len(cf))
lb = pd.read_csv(ROOT / "notebooks/llm_band_sc/lb_features_monthly.csv", float_precision="round_trip")
worst, n, miss = 0.0, 0, 0
look = fp.set_index(["site_id", "sensor", "band", "period_id"])["y"]
for r in lb.itertuples(index=False):
    for b in ns["BANDS"][r.sensor]:
        v = getattr(r, f"mean_{b}")
        key = (r.site_id, r.sensor, b, r.period_id)
        if key not in look.index:
            miss += 1; continue
        w = look[key]
        if np.isnan(v) and np.isnan(w): n += 1; continue
        if np.isnan(v) != np.isnan(w): worst = np.inf; continue
        worst = max(worst, abs(v - w)); n += 1
print(f"values compared {n}; not in her panel {miss}; largest difference {worst:.3e}")
# the values her panel lacks: every one is a NaN row (usable False) of lb_features_monthly.csv
lacking = [(r.site_id, r.sensor, r.period_id, r.usable) for r in lb.itertuples(index=False)
           if (r.site_id, r.sensor, ns["BANDS"][r.sensor][0], r.period_id) not in look.index]
print("rows her panel lacks", len(lacking), "; all unusable in lb_features_monthly.csv:", all(u == False for *_, u in lacking),
      "; unusable rows in lb_features_monthly.csv", int((lb.usable == False).sum()))
