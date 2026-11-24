## On the Sentinel bands the same feature step lowered the error in most bands, with the collaborator's donors

The first adoption also ran on the Sentinel-1 and Sentinel-2 monthly band features, in front of the SCM of the collaborator's notebook 15 with its ten donors per target, fitted on November 2023 to July 2024 and scored on August 2024. In Sentinel-1 all four LLM-FE searches have a lower mean squared error than the collaborator's SCM in all three bands. In Sentinel-2 it depends on the model, from all eight bands for DeepSeek with search b to three for gpt-oss-120b with search a. Donor choice was not run on the Sentinel data. The [report of 19 November](https://claude.ai/artifact/38ZATxcEP3isYadPjjtGij) holds those tables.

## Limits of these results

- Each search ran once, on 15 targets, and the held-out check covers three months, with no interval on the differences.
- After Helene there is no observed untreated NDVI, so the effect tables compare methods without showing which is right. The gap before Helene and the held-out error are the checks against a truth.
- Most of what donor choice changes comes from choosing among all the controls, which NDVI alone already does. The share of LLM-FE shows on the held-out months.
- The LLM-FE donor-choice searches also fit SCM on their programs' columns, so the swapped donors and the reweighting of the kept ones are not separated.
- Search b with DeepSeek holds 15 programs and each other search 21.

## Reproducibility

- Code in `Satellite/notebooks/llm_fe/hls/`. `hls_lib.py` and `hls_fit.R` run the collaborator's SCM call and the donor choice, `hls_main.py` runs a search, `hls_eval.py` makes every prediction, `hls_compare.py` writes Tables 1 to 5 of `results_hls.md`, `donor_analysis.py` writes the donor tables and `search_summary.py` the search counts.
- Search logs in `Satellite/notebooks/llm_fe/LLMFE/logs/`, one folder per search, with every model call in its `calls.jsonl`.
- The collaborator's SCM rows come from `Satellite/HLS Test results/ascm/monthly/tables/`.
- LLM-FE is the authors' code at commit e9a58ca of github.com/nikhilsab/LLMFE, with the model calls sent to the VT ARC endpoint.
- Every number in this report is registered in `Satellite/notebooks/llm_fe/NUMBERS.md` and was checked against it on 23 November 2026.
