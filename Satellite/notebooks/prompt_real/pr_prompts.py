"""Write prompts.jsonl (15 targets x 2 methods x 2 runs = 60 prompts) and review/prompts.md for Jun's review.

    python notebooks/prompt_real/pr_prompts.py        from Satellite/
"""
import json

import pr_lib as pr

CHANGES = [("a vegetation index time series", "a vegetation index (NDVI) time series", "NDVI"),
           ("periods 1 to 40", "periods 2023-09 to 2024-09 (held-out: 2023-09 to 2024-06)", "dates"),
           ("There is a natural disaster.", "There is a natural disaster, Hurricane Helene.", "Helene"),
           ("It hits the target at period 41.", f"It hits the target at {pr.EVENT}.", "dates"),
           ("table rows 1 to 40", "table rows 2023-09 to 2024-09 (held-out: 2023-09 to 2024-06)", "dates"),
           ("for each period from 41 to 60", "for each period from 2024-10 to 2025-09 (held-out: 2024-07 to 2024-09)", "dates"),
           ("counterfactual: 41 <value>, 42 <value>, ..., 60 <value>",
            "counterfactual: 2024-10 <value>, 2024-11 <value>, ..., 2025-09 <value> (held-out: 2024-07 <value>, 2024-08 <value>, ..., 2024-09 <value>)", "dates"),
           ("We also have 29 control sites", "We also have <k> control sites, k the target's available donors", "the data")]


def main():
    treat, ctrl = pr.series(pr.TREAT), pr.series(pr.CTRL)
    rows = []
    for run in pr.RUNS:
        for method in pr.METHODS:
            for site in pr.TARGETS:
                text, ds = pr.prompt(run, method, site, treat, ctrl)
                shown, asked, dm = pr.WINDOWS[run]
                rows.append({"prompt_id": pr.prompt_id(run, method, site), "run": run, "method": method, "site": site,
                             "donors": ds, "n_donors": len(ds), "target_months": [m for m in shown if m in treat[site]],
                             "asked_months": asked, "donor_months": dm if ds else [], "prompt": text})
    pr.PROMPTS.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = ["# Step 2 prompts for review", "",
           "Every prompt is the step 1 prompt word for word with only these changes (Jun \"the simulation prompt should "
           "ONLY ONLY ONLY CHANGE THREE THREE THREE agreed add in\", 2026-11-09).", "",
           "| step 1 words | step 2 words | change |", "|---|---|---|"]
    out += [f"| `{a}` | `{b}` | {c} |" for a, b, c in CHANGES]
    out += ["", "No prompt holds code or names a method. Target T0061 has no value for 2024-01, so that row is left out "
            "of its target table (Jun \"skip that time of this site\", 2026-11-09).", ""]
    for r in rows:
        if r["site"] == "T0001":
            out += [f"## {r['prompt_id']}", "", "```", r["prompt"], "```", ""]
    out += ["## Every prompt", "", "| prompt id | donors | characters | first table line | last table line |", "|---|---|---|---|---|"]
    for r in rows:
        lines = [l for l in r["prompt"].splitlines() if l[:4].isdigit() and "," in l]
        out.append(f"| {r['prompt_id']} | {r['n_donors']} | {len(r['prompt'])} | `{lines[0]}` | `{lines[-1]}` |")
    (pr.HERE / "review").mkdir(exist_ok=True)
    (pr.HERE / "review" / "prompts.md").write_text("\n".join(out) + "\n")
    print(f"wrote {len(rows)} prompts to {pr.PROMPTS} and review/prompts.md")


if __name__ == "__main__":
    main()
