LEAD
LLM-FE was adopted in two ways in front of the collaborator's synthetic control (SCM) on the HLS monthly NDVI of the 15 Hurricane Helene targets. As a feature step it lowers the collaborator's bias before Helene from 0.0415 to between 0.0352 and 0.0396 and leaves the estimated effect after Helene near the collaborator's. As a donor choice it lowers the bias to between 0.0175 and 0.0221, and the estimated effect falls from 0.0470 to between 0.0034 and 0.0060.

COMPARISON
- The targets are the 15 Helene sites of the collaborator's HLS design. Each has the collaborator's monthly grid from September 2023 to September 2025, and the collaborator's post period starts in October 2024.
- One table of observed NDVI, the treatment file of the collaborator's HLS data, is what every method is scored against.
- Methods are compared by their bias on July to September 2024, the last three months before Helene, where the true effect is zero. Every method is fitted on the months before July 2024. The bias is observed minus prediction, averaged per target over the three months (45 target months), then over the 15 targets.
- The collaborator's bias comes from the collaborator's own SCM call fitted on the months before July 2024. On the collaborator's own window that call gives the collaborator's result table exactly. The collaborator's effect after Helene is read from that table.

STEP5LIST
- SCM is then fitted on the target and those ten donors with the program's columns, and the search score is the one of Step 3.
- Four searches ran with the same models and search scores. Search b with DeepSeek stopped after 15 programs when the server went down, and its three best programs come from those 15.

LIMITS
- Each search ran once, on 15 targets, and the bias is measured on three months, with no interval on the differences.
- After Helene there is no observed untreated NDVI, so the estimated effects are compared without a truth. The bias before Helene is the check against a truth.
- LLM-FE donor choice both chooses the donors and fits SCM on the programs' columns, and the two parts are not separated.
- Search b with DeepSeek holds 15 programs and each other search 21.
