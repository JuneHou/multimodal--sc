"""Gates A1 to A5 of the agreement plan (2026-11-14). No model is called.

    python notebooks/nass/agree_tests.py
"""
import math

import pandas as pd

import agree_lib as ag

RESULTS = []


def gate(name, ok, detail=""):
    RESULTS.append((name, ok))
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))


# the text Jun approved on 2026-11-14, written out here on its own so the gate does not read it from agree_lib
APPROVED = """These are the weekly Virginia crop progress and condition reports released in <month> 2024, in the order of the weeks they cover.

<weeks>

The crop condition classes are defined as follows.
excellent: yield prospects are above normal. Crops are experiencing little or no stress. Disease, insect damage and weed pressures are insignificant.
good: yield prospects are normal. Moisture levels are adequate, and disease, insect damage and weed pressures are minor.
fair: less-than-normal crop condition. Yield loss is a possibility, but the extent is unknown.
poor: heavy to extreme degree of loss to yield potential, up to complete or near crop failure, which can be caused by excess soil moisture, drought, disease and so forth.

Answer with one JSON object with two fields.
crop_condition: the condition of Virginia's crops over this month as these reports describe it, one of poor, fair, good, excellent
reason: why the reports of this month fit this class"""
MONTH_NAMES = {"2024-05": "May", "2024-06": "June", "2024-07": "July", "2024-08": "August", "2024-09": "September"}


def a1_prompts():
    n = pd.read_csv(ag.NARRATIVE)
    n["rel"] = pd.to_datetime(n.released, format="%B %d, %Y")
    n = n[(n.rel >= "2024-05-01") & (n.rel <= "2024-09-30")]
    P = ag.prompts()
    bad = []
    for p in P:
        r = n[n.rel.dt.strftime("%Y-%m") == p["month"]].sort_values("week_ending")
        weeks = "\n".join(f"Week ending {w}: {t}" for w, t in zip(r.week_ending, r.agricultural_news))
        want = APPROVED.replace("<month>", MONTH_NAMES[p["month"]]).replace("<weeks>", weeks)
        if p["prompt"] != want:
            bad.append(p["month"])
    gate("A1 the five prompts hold exactly the 21 reports released May to September 2024, in week order, in the approved text",
         len(P) == 5 and len(n) == 21 and sum(len(p["weeks"]) for p in P) == 21 and not bad, f"differ: {bad}" if bad else "")


def a2_ndvi():
    m = pd.read_csv(ag.NDVI_FILE, usecols=["site_id", "period", "ndvi"])
    nd = ag.ndvi()
    bad = [(t, k) for t in nd.index for k in ag.MONTHS
           if nd.at[t, k] != m[(m.site_id == t) & (m.period == k + "-01")].ndvi.iloc[0]]
    gate("A2 every NDVI value equals the monthly ndvi of its target and month",
         nd.shape == (15, 5) and nd.notna().all().all() and not bad, f"{nd.shape}, differ: {bad[:5]}")


def a3_parser():
    cases = [('{"crop_condition": "fair", "reason": "dry weeks"}', ("fair", "dry weeks")),
             ('{"crop_condition": "fair"}', (None, None)),
             ('{"crop_condition": "fair", "reason": "  "}', (None, None)),
             ('{"condition": "fair", "reason": "dry"}', (None, None)),
             ('{"crop_condition": "very poor", "reason": "losses"}', (None, None)),
             ('first {"crop_condition": "good", "reason": "a"} then {"crop_condition": "poor", "reason": "b"}', ("poor", "b")),
             ('```json\n{"crop_condition": " Excellent ", "reason": " rain "}\n```', ("excellent", "rain")),
             ('{"crop_condition": "good", "reason": "a"} and later {"crop_condition": "bad", "reason": "b"}', ("good", "a")),
             ("", (None, None))]
    got = [(c, ag.parse_answer(c), w) for c, w in cases]
    bad = [(c, g, w) for c, g, w in got if g != w]
    gate("A3 parser reads planted replies as the rule says", not bad, str(bad))


def a4_codes():
    nd = ag.ndvi()
    ch = round(nd.at["T0001", "2024-07"] - nd.at["T0001", "2024-06"], 3)
    gate("A4 classes code poor 1 to excellent 4, and T0001 NDVI changes by -0.012 from June to July 2024",
         ag.CODES == {"poor": 1, "fair": 2, "good": 3, "excellent": 4} and ch == -0.012, f"change {ch}")


def a5_correlation():
    r = ag.pearson([1, 2, 3, 4], [2, 4, 5, 9])           # by hand: 11 / sqrt(5 * 26) = 0.9648
    flat = ag.pearson([2, 2, 2, 2], [0.1, 0.2, 0.3, 0.4])
    gate("A5 correlation equals its hand value to four decimals, and is not defined when a series does not change",
         round(r, 4) == 0.9648 and math.isnan(flat), f"r {r:.6f}")


if __name__ == "__main__":
    a1_prompts(); a2_ndvi(); a3_parser(); a4_codes(); a5_correlation()
    failed = [n for n, ok in RESULTS if not ok]
    print("failed:", failed if failed else "none")
    raise SystemExit(1 if failed else 0)
