"""Analysis of the agreement records: where each language model's month to month reading of the Virginia crop reports
moves with the targets' monthly NDVI and where it does not, and how the three models read the reports (plan of
2026-11-14).

    python notebooks/nass/agree_analysis.py              sections 1 to 6 of agreement/analysis.md from the records
    python notebooks/nass/agree_analysis.py --reading    also checks every quote of agreement/reading.jsonl by exact
                                                         search and writes agreement/reading.md

No model is called. Agreement in direction is counted as Bundy et al. 2026 (Crop Science 66, e70323) section 5.1 count
"concordant positive or negative deviations". Each month's share of a correlation is the Pearson formula of
agree_lib.pearson split into its four terms. The cover of each patch is the 2024 Cropland Data Layer rows of
tables/cdl.csv (departure 1, after the crop mask of Bundy et al. section 3.2). The word tables are departure 2. The
reading of the chains (departure 3) is written by hand into agreement/reading.jsonl and checked here. Text between the
hand markers of agreement/analysis.md is kept when the file is written again. The numbers of analysis.md go to
NUMBERS.md between the analysis markers.
"""
import argparse
import json
import re
from datetime import date

import numpy as np
import pandas as pd

import agree_lib as ag
from nass_site_folders import AGRI

MONTHS, CHANGES, MODELS = ag.MONTHS, ag.CHANGES, list(ag.MODELS)
CDL = ag.HERE / "tables" / "cdl.csv"
MD = ag.OUT / "analysis.md"
READING = ag.OUT / "reading.jsonl"
READING_MD = ag.OUT / "reading.md"
BEGIN, END = "<!-- analysis rows begin -->", "<!-- analysis rows end -->"
FOREST, GRASS = {141, 142, 143}, {176}
GROUPS = ["crop", "grassland or pasture", "forest", "other"]

# departure 2, Jun "Yes, these words" (2026-11-14)
WORDS = ["poor", "fair", "good", "excellent",
         "yield", "loss", "losses", "failure", "stress", "extent",
         "drought", "dry", "rain", "rains", "hot", "extreme", "severe",
         "corn", "soybeans", "wheat", "barley", "tobacco", "cotton", "peanuts", "apples", "hay", "silage",
         "pasture", "pastures", "forage", "livestock", "calves", "animals", "water"]

# every place name in the 21 reports, from reading them in full on 2026-11-15 (order of work step 2)
PLACES = {"Norfolk": "2024-07-14"}

SIGN = {-1: "fall", 0: "none", 1: "rise"}


def num(x, d=3):
    return f"{x:.{d}f}".replace("-", "−")


def signed(v):
    v = int(v)
    return "+1" if v == 1 else ("−1" if v == -1 else str(v).replace("-", "−"))


def shares(x, y):
    """Each term of the Pearson correlation: (x_k - mean x)(y_k - mean y) / sqrt(sum (x - mean x)^2 sum (y - mean y)^2).
    The terms add to the correlation; all NaN when a series does not change."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx, dy = x - x.mean(), y - y.mean()
    den = np.sqrt((dx ** 2).sum() * (dy ** 2).sum())
    return dx * dy / den if den > 0 else np.full(len(x), np.nan)


def direction(v):
    return SIGN[int(np.sign(v))]


def agrees(code_change, ndvi_change):
    """'agree' when both fall or both rise, 'disagree' when one falls and the other rises, None when either is 0."""
    a, b = direction(code_change), direction(ndvi_change)
    if "none" in (a, b):
        return None
    return "agree" if a == b else "disagree"


def has_word(text, word):
    return re.search(rf"\b{re.escape(word)}\b", text or "", re.I) is not None


def word_counts(texts_by_model):
    return {w: {m: sum(has_word(t, w) for t in texts) for m, texts in texts_by_model.items()} for w in WORDS}


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=\.)\s*(?=[A-Z])", text) if s.strip()]


def drought_sentences(rep):
    return [(n, w, [s for s in sentences(t) if has_word(s, "drought")])
            for n, w, t in zip(rep.name, rep.week_ending, rep.agricultural_news)]


def cover():
    """Share of each target's patch in each group of 2024 CDL classes."""
    c = pd.read_csv(CDL)
    c = c[(c.year == 2024) & c.site_id.isin(ag.targets())]
    grp = c.code.map(lambda k: "crop" if k in AGRI else "grassland or pasture" if k in GRASS
                     else "forest" if k in FOREST else "other")
    return c.assign(group=grp).pivot_table(index="site_id", columns="group", values="share",
                                           aggfunc="sum").reindex(columns=GROUPS).fillna(0.0)


def records():
    return {(m, r["month"]): r for m in MODELS
            for r in ag.pr_lib.last_records(ag.record_path(m, "default")).values()}


def load():
    mo = pd.read_csv(ag.OUT / "monthly.csv")
    res = pd.read_csv(ag.OUT / "results.csv")
    return mo, res


def code_changes(mo):
    """{model: [code change of 2024-06 .. 2024-09]}, the same for every target."""
    out = {}
    for m in MODELS:
        d = mo[mo.model == m]
        per = d.groupby("month").change_code.agg(lambda s: set(s.dropna()))
        assert all(len(per[k]) == 1 for k in CHANGES), m
        out[m] = [next(iter(per[k])) for k in CHANGES]
    return out


def ndvi_changes(mo):
    d = mo[mo.model == MODELS[0]]
    return d[d.month.isin(CHANGES)].pivot(index="target", columns="month", values="change_ndvi")[CHANGES]


# ---------------------------------------------------------------- writing

REG = []


def reg(name, value, what, src, how):
    REG.append([name, value, what, str(src), how, date.today().isoformat()])
    return value


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def hand_blocks():
    """Text between hand markers of the current analysis.md, kept when the file is written again."""
    if not MD.exists():
        return {}
    txt = MD.read_text()
    return {k: v for k, v in re.findall(r"<!-- hand (\w+) begin -->\n(.*?)<!-- hand \1 end -->", txt, re.S)}


def hand(key, blocks, empty):
    return [f"<!-- hand {key} begin -->", blocks.get(key, empty + "\n").rstrip("\n"), f"<!-- hand {key} end -->"]


def build():
    mo, res = load()
    rep = ag.reports()
    rec = records()
    cv = cover()
    order = cv.sort_values("forest", ascending=False).index.tolist()
    cc = code_changes(mo)
    dn = ndvi_changes(mo).loc[order]
    blocks = hand_blocks()
    src_m, src_r, src_rec = ag.OUT / "monthly.csv", ag.OUT / "results.csv", ag.OUT
    L = ["# Where each model's reading of the Virginia crop reports moves with the targets' monthly NDVI, and how the "
         "three models read the reports", "",
         "This analysis reads the records of the agreement check, in which three language models each read the weekly "
         "Virginia crop progress and condition reports released in each month from 2024-05 to 2024-09 and named the "
         "month's crop condition as poor, fair, good or excellent. Each model's change of class from the month before "
         "is set against each target's change of monthly NDVI from the month before, for the "
         f"{reg('an_n_targets', '15', 'targets of the agreement check', ag.SITES, 'role target')} targets. No model was "
         "called for this analysis.", ""]

    # 1
    L += ["## 1. The class changes each model gives every target", ""]
    L += table(["model"] + CHANGES, [[m] + [signed(v) for v in cc[m]] for m in MODELS])
    L += ["", "Change of each model's coded crop condition (poor 1, fair 2, good 3, excellent 4) from the month before. "
          "A model gives one class per month for the whole state, so these changes are the same for every target.", ""]

    # 2
    L += ["## 2. When a correlation is high", "", "### 2a. The NDVI change of each target", ""]
    rows = []
    for t in order:
        cells = []
        for k in CHANGES:
            v = num(dn.at[t, k])
            cells.append(reg(f"an_dndvi_{t}_{k}", v, f"{t} monthly NDVI of {k} minus that of the month before",
                             src_m, "change_ndvi, three decimals"))
        rows.append([t] + cells)
    L += table(["target"] + CHANGES, rows)
    L += ["", "Change of each target's monthly NDVI from the month before, three decimals. Targets are listed from the "
          "largest forest share of the patch to the smallest (section 5).", ""]
    L += ["### 2b. Each month's share of the correlation", ""]
    for m in MODELS:
        x = cc[m]
        if np.std(x) == 0:
            L += [f"{m} read every month as the same class, so its class changes are all 0 and its correlation is not "
                  "defined at any target.", ""]
            continue
        rows = []
        for t in order:
            s = shares(x, dn.loc[t].values)
            r = float(res[(res.model == m) & (res.target == t)].r.iloc[0])
            cells = [reg(f"an_share_{m}_{t}_{k}", num(v), f"share of {k} in the correlation of {m} at {t}", src_m,
                         "agree_analysis.shares") for k, v in zip(CHANGES, s)]
            cells.append(reg(f"an_r_{m}_{t}", num(r), f"correlation of {m} at {t}", src_r, "agree_lib.pearson"))
            rows.append([t] + cells)
        L += [f"{m}", ""] + table(["target"] + CHANGES + ["correlation"], rows)
        L += ["", f"Share of each month in the Pearson correlation between {m}'s class changes and the target's NDVI "
              "changes over 2024-06 to 2024-09. The four shares add to the correlation. Targets are listed as in "
              "table 2a.", ""]

    # 3
    L += ["## 3. Which targets move with each change of class", "", "### 3a. NDVI directions by month", ""]
    rows = []
    for k in CHANGES:
        d = [direction(v) for v in dn[k]]
        rows.append([k] + [reg(f"an_n_{w}_{k}", str(d.count(w)), f"targets whose NDVI change of {k} is a {w}", src_m,
                               "sign of change_ndvi") for w in ("fall", "rise")])
    L += table(["month", "targets whose NDVI fell", "targets whose NDVI rose"], rows)
    L += ["", "Number of the 15 targets whose monthly NDVI fell or rose from the month before.", ""]
    L += ["### 3b. Agreement with each change of class", ""]
    rows, lists = [], []
    for m in MODELS:
        ch = ag.chosen(m)
        for i, k in enumerate(CHANGES):
            if cc[m][i] == 0:
                continue
            prev = MONTHS[MONTHS.index(k) - 1]
            a = [t for t in order if agrees(cc[m][i], dn.at[t, k]) == "agree"]
            b = [t for t in order if agrees(cc[m][i], dn.at[t, k]) == "disagree"]
            label = f"{ch[prev][0]} to {ch[k][0]}"
            rows.append([m, k, label,
                         reg(f"an_agree_{m}_{k}", str(len(a)), f"targets whose NDVI change of {k} has the direction of {m}'s class change", src_m, "agree_analysis.agrees"),
                         reg(f"an_disagree_{m}_{k}", str(len(b)), f"targets whose NDVI change of {k} has the opposite direction of {m}'s class change", src_m, "agree_analysis.agrees")])
            lists.append([m, k, label, ", ".join(a) or "none", ", ".join(b) or "none"])
    L += table(["model", "month", "class change", "targets that agree", "targets that disagree"], rows)
    L += ["", "Number of the 15 targets whose NDVI change has the same direction as the model's class change (agree) "
          "or the opposite direction (disagree), for every model and month in which the class changed.", ""]
    L += table(["model", "month", "class change", "targets that agree", "targets that disagree"], lists)
    L += ["", "The targets of the table above by id, listed as in table 2a.", ""]

    # 4
    L += ["## 4. What the reports say", "",
          f"The {reg('an_n_reports', '21', 'weekly Virginia reports released 2024-05 to 2024-09', ag.NARRATIVE, 'agree_lib.reports')} "
          "reports describe the state as a whole, which they call the State. "]
    named = rep.set_index("week_ending").name
    L[-1] += " ".join(f"The one place they name is {p}, in {named[w]}, for the week ending {w}." for p, w in PLACES.items())
    L += ["", "### 4a. Every sentence that holds the word drought", ""]
    rows = []
    for n, w, s in drought_sentences(rep):
        mon = rep[rep.week_ending == w].release_month.iloc[0]
        rows.append([mon, n, w, " ".join(s) if s else "no sentence holds the word"])
    L += table(["released", "report", "week ending", "sentences"], rows)
    L += ["", "Sentences of the Agricultural News of each weekly Virginia report that hold the word drought, copied "
          "word for word, in week order.", ""]

    # 5
    L += ["## 5. What covers each target's patch", ""]
    rows = []
    for t in order:
        rows.append([t] + [reg(f"an_cover_{t}_{g.split()[0]}", num(100 * cv.at[t, g], 1),
                               f"percent of {t}'s patch in the 2024 CDL group {g}", CDL, "sum of share by group, times 100")
                           for g in GROUPS])
    L += table(["target"] + GROUPS, rows)
    L += ["", "Percent of the 3,840 m patch of each target in each group of 2024 Cropland Data Layer classes. Crop is "
          "the agricultural classes of the CDL metadata, hay included. Grassland or pasture is class "
          f"{reg('an_cdl_grass_code', '176', 'CDL class code of Grassland/Pasture', CDL, 'code of class_name Grassland/Pasture')}. Forest is "
          "Deciduous, Evergreen and Mixed Forest. Other is every remaining class. Targets are listed from the largest "
          "forest share to the smallest.", ""]

    # 6
    L += ["## 6. How the three models read the reports", ""]
    for field, title in (("reasoning", "chains"), ("content", "replies")):
        texts = {m: [rec[(m, k)][field] or "" for k in MONTHS] for m in MODELS}
        wc = word_counts(texts)
        L += [f"### 6{'a' if field == 'reasoning' else 'b'}. Words in the {title}", ""]
        L += table(["word"] + MODELS, [[w] + [str(wc[w][m]) for m in MODELS] for w in WORDS])
        L += ["", f"Number of each model's five {title} (one per month, 2024-05 to 2024-09) that hold the word as a whole "
              "word, case not counted.", ""]
    L += ["### 6c. Length of the chains", ""]
    rows = [[m] + [reg(f"an_chain_{m}_{k}", f"{len(rec[(m, k)]['reasoning'] or ''):,}", f"characters of {m}'s chain for {k}",
                       src_rec, "len(reasoning)") for k in MONTHS] for m in MODELS]
    L += table(["model"] + MONTHS, rows)
    L += ["", "Characters of each model's reasoning chain for each month.", ""]
    L += ["### 6d. What each model used to decide", ""]
    L += hand("reading", blocks, "Written from agreement/reading.md once the 15 records are read.")
    L += ["", "## 7. What this means for the next run", ""]
    L += hand("next", blocks, "Written once sections 1 to 6 exist.")
    MD.write_text("\n".join(L) + "\n")
    write_registry()
    print(f"wrote {MD} and {len(REG)} registry rows")


def write_registry():
    p = ag.HERE / "NUMBERS.md"
    txt = p.read_text()
    if BEGIN in txt:
        txt = txt[:txt.index(BEGIN)] + txt[txt.index(END) + len(END) + 1:]
    block = [BEGIN] + ["| " + " | ".join(r) + " |" for r in REG] + [END]
    p.write_text(txt.rstrip("\n") + "\n" + "\n".join(block) + "\n")


# ---------------------------------------------------------------- reading check

def quotes_of(line):
    """(item, quote, fields the quote is searched in) for every quote of one reading line."""
    out = []
    for f in line.get("facts", []):
        out.append(("report fact", f.get("report_quote"), ["prompt"]))
        out.append(("use of the fact", f.get("use_quote"), [f.get("use_from")]))
    d = line.get("decision") or {}
    out.append(("decision", d.get("quote"), [d.get("from")]))
    for r in line.get("rejected", []):
        out.append((f"class {r.get('class')} not chosen", r.get("quote"), ["reasoning", "content"]))
    w = line.get("week_order") or {}
    if w.get("quote"):
        out.append(("week order", w.get("quote"), ["reasoning", "content"]))
    for o in line.get("other_subjects", []):
        out.append(("other subject", o.get("quote"), [o.get("from")]))
    rm = line.get("reply_matches_chain") or {}
    out.append(("reply reason", rm.get("reply_quote"), ["content"]))
    out.append(("chain deciding sentence", rm.get("chain_quote"), ["reasoning"]))
    for x in line.get("beyond_the_reports", []):
        out.append(("beyond the reports", x.get("quote"), [x.get("from")]))
    return out


def found(rec, quote, fields):
    return bool(quote) and any(quote in (rec.get(f) or "") for f in fields if f)


def check_reading():
    rec = records()
    lines = [json.loads(l) for l in READING.read_text().splitlines() if l.strip()]
    keys = [(l["model"], l["month"]) for l in lines]
    dropped = []
    for l in lines:
        r = rec[(l["model"], l["month"])]
        for item, q, fields in quotes_of(l):
            if not found(r, q, fields):
                dropped.append((l["model"], l["month"], item, q))
    return lines, keys, dropped


def write_reading():
    rec = records()
    lines, keys, dropped = check_reading()
    bad = {(m, k, q) for m, k, _, q in dropped}
    ok = lambda l, q: (l["model"], l["month"], q) not in bad
    L = ["# How each model decided the crop condition of each month", "",
         "My reading of the 15 agreement records, each prompt, reply and chain read in full (departure 3 of the plan "
         "of 2026-11-14). Every quote was found by exact search in the field it names. Quotes not found are listed at "
         "the end and used nowhere. Beyond the six reading items, the lines headed Beyond the reports quote a chain "
         "stating something the reports do not hold.", ""]
    for m in MODELS:
        for k in MONTHS:
            l = next((x for x in lines if x["model"] == m and x["month"] == k), None)
            L += [f"## {m}, {k}, {rec[(m, k)]['answer']}", ""]
            if l is None:
                L += ["Not read.", ""]
                continue
            L += ["Report facts used."]
            for f in l.get("facts", []):
                if ok(l, f["report_quote"]) and ok(l, f["use_quote"]):
                    L.append(f"- \"{f['report_quote']}\" ({f['direction']}), used as \"{f['use_quote']}\" ({f['use_from']})")
            L += ["", "Classes considered. " + ", ".join(l.get("classes_considered", [])) + "."]
            d = l.get("decision") or {}
            if ok(l, d.get("quote")):
                L.append(f"Decision. \"{d['quote']}\" ({d['from']})")
            for r in l.get("rejected", []):
                if ok(l, r["quote"]):
                    L.append(f"Not {r['class']}. \"{r['quote']}\"")
            for c in l.get("rejected_without_reason", []):
                L.append(f"Not {c}. The chain gives no reason.")
            w = l.get("week_order") or {}
            L.append(f"Week order. {w.get('answer')}" + (f", \"{w['quote']}\"" if w.get("quote") and ok(l, w["quote"]) else ""))
            for o in l.get("other_subjects", []):
                if ok(l, o["quote"]):
                    L.append(f"Other subject. \"{o['quote']}\" ({o['from']}), class rests on it {o['class_rests_on_it']}")
            rm = l.get("reply_matches_chain") or {}
            L.append(f"Reply against chain. {rm.get('answer')}")
            for x in l.get("beyond_the_reports", []):
                if ok(l, x["quote"]):
                    L.append(f"Beyond the reports. \"{x['quote']}\" ({x['from']}), {x['what']}")
            L += [""]
    L += ["## Quotes not found", ""] + ([f"- {m}, {k}, {i}: \"{q}\"" for m, k, i, q in dropped] or ["None."]) + [""]
    READING_MD.write_text("\n".join(L) + "\n")
    print(f"wrote {READING_MD}, {len(lines)} lines, {len(dropped)} quotes not found")
    for x in dropped:
        print("not found", x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reading", action="store_true")
    a = ap.parse_args()
    build()
    if a.reading:
        write_reading()
