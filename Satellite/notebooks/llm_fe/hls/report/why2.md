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
