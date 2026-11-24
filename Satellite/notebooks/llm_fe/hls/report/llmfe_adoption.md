# LLM-FE Adoption for the collaborator's synthetic control on HLS NDVI

LLM-FE was adopted in two ways in front of the collaborator's synthetic control (SCM) on the HLS monthly NDVI of the 15 Hurricane Helene targets. As a feature step it leaves the collaborator's estimate of Helene's effect where it was. As a donor choice it closes the gap the collaborator's fit leaves before Helene and removes most of the estimated effect.

## Every method is scored against the same observed NDVI of the 15 Helene targets

- The targets are the 15 Helene sites of the collaborator's HLS design. Each has the collaborator's monthly grid from September 2023 to September 2025, and the collaborator's post period starts in October 2024.
- One table of observed NDVI, the treatment file of the collaborator's HLS data, is what every method is scored against. The collaborator's SCM rows are read from the collaborator's result tables, never fitted again.
- After Helene the score is the collaborator's effect, observed minus counterfactual. It is averaged per target over the months of the collaborator's grid after September 2024 (140 target months, seven to 11 per target), then over the 15 targets.
- July to September 2024 lies before Helene, so its observed NDVI is the truth. Methods fitted on the months before July 2024 are scored there by the RMSE per target over the three months (45 target months), then the mean over the targets, the formula of the collaborator's HLS script.
- Every table holds synthetic control methods only, each fitted on donor sites.

## Step 1 put the collaborator's SCM where LLM-FE puts its prediction model

(mapping table, no numbers)

## Step 2 gave the models LLM-FE's own prompt with a one-sentence task and kNDVI as the starting feature

- The task is one sentence, as in all 25 of LLM-FE's task files.

## Step 3 scored each program by how well SCM on its columns predicts months the search holds out

(months only)
