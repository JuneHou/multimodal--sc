"""Gates G0 to G4 of the step 2 plan (Verification). No model is called.

    python notebooks/prompt_real/pr_tests.py        from Satellite/
"""
import json
import re

import numpy as np
import pandas as pd

import pr_lib as pr

FAILS = []


def gate(name, ok, detail=""):
    print(f"{name}: {'pass' if ok else 'FAIL ' + detail}")
    if not ok:
        FAILS.append(name)


def is_row(line):
    return bool(re.match(r"^(\d+|\d{4}-\d{2}),", line)) or line.startswith("period,")


def skeleton(text):
    return "\n".join(l for l in text.splitlines() if not is_row(l))


def g0(rows):
    """Undo the agreed changes and the donor count; the text outside the tables equals step 1's."""
    step1 = {m: skeleton(pc_prompt) for m, pc_prompt in
             (("without_donors", pr.pc_lib.prompt("without_donors", "1.0", "dgp1")),
              ("with_donors", pr.pc_lib.prompt("with_donors", "1.0", "dgp1")))}
    bad = []
    for r in rows:
        shown, asked, _ = pr.WINDOWS[r["run"]]
        s = skeleton(r["prompt"])
        for new, old in ((" (NDVI)", ""), (f"periods {shown[0]} to {shown[-1]}", "periods 1 to 40"),
                         ("natural disaster, Hurricane Helene.", "natural disaster."),
                         (f"at {pr.EVENT}.", "at period 41."),
                         (f"from {asked[0]} to {asked[-1]}", "from 41 to 60"),
                         (f"counterfactual: {asked[0]} <value>, {asked[1]} <value>, ..., {asked[-1]} <value>",
                          "counterfactual: 41 <value>, 42 <value>, ..., 60 <value>"),
                         (f"We also have {r['n_donors']} control sites", "We also have 29 control sites")):
            s = s.replace(new, old, 1)
        if s != step1[r["method"]]:
            bad.append(r["prompt_id"])
    gate("G0 wording equals step 1 with only the agreed changes undone, 60 prompts", not bad and len(rows) == 60, str(bad[:3]))


def g1():
    g = pr.groups()
    gate("G1 15 groups at 3.84 km and the 15 targets", len(g) == 15 and pr.picks() == pr.TARGETS, str(pr.picks()))


def table(text, header):
    lines = text.splitlines()
    i = [k for k, l in enumerate(lines) if l.startswith(header)][-1 if header == "period,donor" else 0]
    out = []
    for l in lines[i + 1:]:
        if not is_row(l):
            break
        out.append(l.split(","))
    return lines[i].split(","), out


def g2(rows, treat, ctrl):
    pairs = pd.read_csv(pr.PAIRS)
    bad = []
    for r in rows:
        text, site, run = r["prompt"], r["site"], r["run"]
        shown, asked, dmonths = pr.WINDOWS[run]
        _, trows = table(text, "period,target")
        months = [x[0] for x in trows]
        if any(x[1] != pr.fmt(treat[site][x[0]]) for x in trows):
            bad.append((r["prompt_id"], "target value"))
        if months != [m for m in shown if m in treat[site]] or any(m > shown[-1] for m in months):
            bad.append((r["prompt_id"], "target months"))
        if site == "T0061" and "2024-01" in months:
            bad.append((r["prompt_id"], "T0061 2024-01"))
        if r["method"] == "with_donors":
            head, drows = table(text, "period,donor")
            order = list(pairs[pairs.treatment_id == site].sort_values("selection_order").control_id)
            if r["donors"] != [c for c in order if c in r["donors"]] or len(head) - 1 != r["n_donors"]:
                bad.append((r["prompt_id"], "donor order or count"))
            if [x[0] for x in drows] != dmonths:
                bad.append((r["prompt_id"], "donor months"))
            for x in drows:
                if x[1:] != [pr.fmt(ctrl[c][x[0]]) for c in r["donors"]]:
                    bad.append((r["prompt_id"], "donor value " + x[0]))
                    break
            avail = [c for c in order if all(m in ctrl.get(c, {}) for m in dmonths)]
            if r["donors"] != avail:
                bad.append((r["prompt_id"], "available donors"))
        low = text.lower()
        if any(w in low for w in ("synthetic", "regression", "weight", "difference", "import ", "def ")):
            bad.append((r["prompt_id"], "method or code word"))
        if "NDVI" not in text or "Hurricane Helene" not in text:
            bad.append((r["prompt_id"], "NDVI or Helene missing"))
    gate("G2 prompt content, values, months, donors and words", not bad, str(bad[:4]))


def g3():
    asked = pr.WINDOWS["disaster"][1]
    good = "counterfactual: " + ", ".join(f"{m} {0.5 + i / 100:.3f}" for i, m in enumerate(asked))
    cases = [(good, True), ("Reasoning first.\n" + good, True), ("**" + good + "**", True),
             ("counterfactual: 1 0.5\n" + good, True), (good + "\ncounterfactual: 2024-10 0.5", False),
             (good.rsplit(",", 1)[0], False), (good.replace("2025-09", "2025-08"), False), ("no line", False)]
    ok = all((pr.parse(c, asked) is not None) == want for c, want in cases)
    h = pr.WINDOWS["held_out"][1]
    ok = ok and pr.parse("counterfactual: 2024-07 0.9, 2024-08 0.8, 2024-09 0.7", h) == {"2024-07": 0.9, "2024-08": 0.8, "2024-09": 0.7}
    gate(f"G3 parser, {len(cases) + 1} planted replies", ok)


def g4():
    shown, asked, dm = pr.WINDOWS["held_out"]
    y = {m: 0.1 * pr.position(m) for m in shown}                    # a line, slope 0.1 per month
    y.update({m: 0.1 * pr.position(m) for m in asked})
    treat = {"X": y}
    ctrl = {"A": {m: 1.0 + 0.1 * pr.position(m) for m in dm}, "B": {m: 2.0 + 0.1 * pr.position(m) for m in dm}}
    r = pr.rules("held_out", "X", treat, ctrl, ["A", "B"])
    want_mean = np.mean([0.1 * pr.position(m) for m in shown])
    ok = (all(abs(r["pre_mean"][m] - want_mean) < 1e-12 for m in asked)
          and all(abs(r["last_value"][m] - 0.1 * pr.position(shown[-1])) < 1e-12 for m in asked)
          and all(abs(r["linear_trend"][m] - 0.1 * pr.position(m)) < 1e-9 for m in asked)
          and all(abs(r["did_donor_mean"][m] - 0.1 * pr.position(m)) < 1e-9 for m in asked))
    cf = {m: y[m] - 0.2 for m in asked}
    ok = ok and abs(pr.effect("held_out", "X", treat, cf) - 0.2) < 1e-12
    gate("G4 rules and effect on a planted series", ok)


def main():
    rows = [json.loads(l) for l in pr.PROMPTS.read_text().splitlines()]
    treat, ctrl = pr.series(pr.TREAT), pr.series(pr.CTRL)
    g0(rows)
    g1()
    g2(rows, treat, ctrl)
    g3()
    g4()
    print("all gates: pass" if not FAILS else f"FAILED: {FAILS}")
    raise SystemExit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
