- The targets are the 15 Helene sites of the collaborator's HLS design. Each has the collaborator's monthly grid from September 2023 to September 2025, and the collaborator's post period starts in October 2024.
- One table of observed NDVI, the treatment file of the collaborator's HLS data, is what every method is scored against.
- Methods are compared by their bias on July to September 2024, the last three months before Helene, where the true effect is zero. Every method is fitted on the months before July 2024. The bias is observed minus prediction, averaged per target over the three months (45 target months), then over the 15 targets.
- The collaborator's bias comes from the collaborator's own SCM call fitted on the months before July 2024. On the collaborator's own window that call gives the collaborator's result table exactly. The collaborator's effect after Helene is read from that table.

- Each search ran once, on 15 targets, and the bias is measured on three months, with no interval on the differences.
- After Helene there is no observed untreated NDVI, so the estimated effects are compared without a truth. The bias before Helene is the check against a truth.
- LLM-FE donor choice both chooses the donors and fits SCM on the programs' columns, and the two parts are not separated.
- Search b with DeepSeek holds 15 programs and each other search 21.
## The collaborator's donors share almost nothing with the donors LLM-FE chooses, and that difference is the effect

The collaborator's design draws donors at random from across the contiguous United States. The donors LLM-FE chooses are closer to the target in place, rainfall, farmland share, NDVI level and seasonal cycle. Means over the 15 targets, fits on the months before October 2024, distances and trait differences averaged over a target's donors, traits from the site file of the collaborator's design.

| donor set | distance to target, km | rainfall difference, mm per year | farmland share difference | target NDVI minus donors' mean | months the target is above every donor, % | seasonal correlation with the target | donors shared with the collaborator's, of ten |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the collaborator's donors | 1,817 | 563 | 0.28 | 0.276 | 34 | 0.52 | all |
| LLM-FE donor choice, gpt-oss-120b, search a | 816 | 259 | 0.15 | 0.003 | 14 | 0.97 | 0.13 |
| LLM-FE donor choice, gpt-oss-120b, search b | 802 | 250 | 0.15 | 0.004 | 13 | 0.97 | 0.13 |
| LLM-FE donor choice, DeepSeek, search a | 804 | 252 | 0.15 | 0.005 | 14 | 0.97 | 0.13 |
| LLM-FE donor choice, DeepSeek, search b | 807 | 251 | 0.15 | 0.005 | 13 | 0.96 | 0.13 |

- At all 15 targets the collaborator's donors have a lower NDVI than the target on average, and in 34% of the months before Helene the target lies above every one of its donors. SCM weights are non-negative and sum to one, so the fit cannot reach the target in those months.
- The donors LLM-FE chooses include almost none of the collaborator's, two in total across the 15 targets. Their counterfactuals lie 0.041 to 0.044 above the collaborator's after Helene, nearly all of the 0.0470 effect.
