"""Gates B1 to B6 of the analysis plan (2026-11-14) for agree_analysis.py. No model is called.

    python notebooks/nass/agree_analysis_tests.py
"""
import json
import re

import numpy as np
import pandas as pd

import agree_analysis as an
import agree_lib as ag

RESULTS = []


def gate(name, ok, detail=""):
    RESULTS.append((name, ok))
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))


def b1_shares():
    s = an.shares([1, 2, 3, 4], [2, 4, 5, 9])        # by hand: [4.5, 0.5, 0, 6] / sqrt(5 * 26)
    planted = [round(v, 4) for v in s] == [0.3947, 0.0439, 0.0, 0.5262] and round(s.sum(), 4) == 0.9648
    mo, res = an.load()
    cc, dn = an.code_changes(mo), an.ndvi_changes(mo)
    bad = []
    for m in an.MODELS:
        for t in dn.index:
            r = res[(res.model == m) & (res.target == t)].r.iloc[0]
            v = an.shares(cc[m], dn.loc[t].values).sum()
            if np.isnan(r) != np.isnan(v) or (not np.isnan(r) and round(v, 4) != round(r, 4)):
                bad.append((m, t, r, v))
    gate("B1 the four shares equal their hand values and add to every correlation of results.csv to four decimals",
         planted and not bad, f"planted {[round(v, 4) for v in s]}, differ {bad[:3]}")


def b2_directions():
    mo, _ = an.load()
    bad, counts = [], []
    for m in an.MODELS:
        d = mo[(mo.model == m) & mo.month.isin(an.CHANGES)]
        for r in d.itertuples():
            want_dir = "fall" if r.change_ndvi < 0 else "rise" if r.change_ndvi > 0 else "none"
            if an.direction(r.change_ndvi) != want_dir:
                bad.append((m, r.target, r.month))
            a = an.agrees(r.change_code, r.change_ndvi)
            want = None if r.change_code == 0 or r.change_ndvi == 0 else (
                "agree" if np.sign(r.change_code) == np.sign(r.change_ndvi) else "disagree")
            if a != want:
                bad.append((m, r.target, r.month, a, want))
    dn = an.ndvi_changes(mo)
    for k in an.CHANGES:
        d = [an.direction(v) for v in dn[k]]
        counts.append(d.count("fall") + d.count("rise") + d.count("none") == 15)
    planted = (an.agrees(-1, -0.01), an.agrees(-1, 0.01), an.agrees(1, 0.02), an.agrees(0, 0.02)) == \
              ("agree", "disagree", "agree", None)
    gate("B2 every fall, rise, agree and disagree equals the signs in monthly.csv, and each month counts 15 targets",
         not bad and all(counts) and planted, str(bad[:3]))


def b3_report_text():
    rep = ag.reports()
    text = dict(zip(rep.week_ending, rep.agricultural_news))
    bad = [(w, s) for _, w, ss in an.drought_sentences(rep) for s in ss if s not in text[w]]
    bad += [(p, w) for p, w in an.PLACES.items() if p not in text[w]]
    gate("B3 every drought sentence and every place name of section 4 is found in its report",
         not bad and len(text) == 21, str(bad[:3]))


def b4_cover():
    cv = an.cover()
    c = pd.read_csv(an.CDL)
    c = c[(c.year == 2024) & c.site_id.isin(ag.targets())]
    bad = []
    for t in cv.index:
        ct = c[c.site_id == t]
        want = {"crop": ct[ct.code.isin(an.AGRI)].share.sum(),
                "grassland or pasture": ct[ct.code == 176].share.sum(),
                "forest": ct[ct.code.isin([141, 142, 143])].share.sum()}
        want["other"] = ct.share.sum() - sum(want.values())
        if any(round(cv.at[t, g], 4) != round(v, 4) for g, v in want.items()) or round(cv.loc[t].sum(), 4) != 1:
            bad.append(t)
    gate("B4 each cover share equals the sum of its 2024 rows in tables/cdl.csv, and the four add to 1",
         len(cv) == 15 and not bad, str(bad))


def b5_words():
    planted = [an.has_word("Rain fell.", "rain"), an.has_word("The rains came.", "rain"),
               an.has_word("rainwater", "rain"), an.has_word("POOR crops", "poor"), an.has_word("poorly", "poor")]
    rec = an.records()
    bad = []
    for field in ("reasoning", "content"):
        wc = an.word_counts({m: [rec[(m, k)][field] or "" for k in an.MONTHS] for m in an.MODELS})
        for w in an.WORDS:
            for m in an.MODELS:
                n = sum(1 for k in an.MONTHS if re.search(rf"(?<![A-Za-z0-9_]){w}(?![A-Za-z0-9_])",
                                                          rec[(m, k)][field] or "", re.I))
                if n != wc[w][m]:
                    bad.append((field, w, m))
    gate("B5 a word counts only as a whole word, case not counted, and every cell equals a recount",
         planted == [True, False, False, True, False] and not bad, f"planted {planted}, differ {bad[:3]}")


def b6_reading():
    if not an.READING.exists():
        gate("B6 agreement/reading.jsonl has 15 lines, one per record, and every quote kept is found", False,
             "agreement/reading.jsonl does not exist yet")
        return
    lines, keys, dropped = an.check_reading()
    want = sorted((m, k) for m in an.MODELS for k in an.MONTHS)
    kept = an.READING_MD.exists() and all(f"\"{q}\"" not in an.READING_MD.read_text().split("## Quotes not found")[0]
                                          for _, _, _, q in dropped if q)
    gate("B6 agreement/reading.jsonl has 15 lines, one per record, and no quote that was not found is kept",
         sorted(keys) == want and len(lines) == 15 and kept, f"{len(lines)} lines, {len(dropped)} not found")


if __name__ == "__main__":
    b1_shares(); b2_directions(); b3_report_text(); b4_cover(); b5_words(); b6_reading()
    failed = [n for n, ok in RESULTS if not ok]
    print("failed:", failed if failed else "none")
    raise SystemExit(1 if failed else 0)
