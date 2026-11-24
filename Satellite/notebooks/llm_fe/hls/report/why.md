## The collaborator's donors share almost nothing with the chosen donors, and that difference is the effect

The collaborator's design draws donors at random from across the contiguous United States. Donors chosen on NDVI are closer to the target in place, rainfall, farmland share, NDVI level and seasonal cycle, and SCM spreads its weight over more of them. Means over the 15 targets, fits on the months before October 2024, distances and trait differences averaged over a target's donors, traits from the site file of the collaborator's design.

| donor set | distance to target, km | rainfall difference, mm per year | farmland share difference | target NDVI minus donors' mean | months the target is above every donor, % | seasonal correlation with the target | largest weight | fit RMSE before Helene |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the collaborator's donors | 1,817 | 563 | 0.28 | 0.276 | 34 | 0.52 | 0.71 | 0.055 |
| donors chosen by NDVI | 810 | 256 | 0.15 | 0.003 | 12 | 0.97 | 0.41 | 0.017 |
| LLM-FE donor choice, gpt-oss-120b, search a | 816 | 259 | 0.15 | 0.003 | 14 | 0.97 | 0.48 | 0.019 |
| LLM-FE donor choice, gpt-oss-120b, search b | 802 | 250 | 0.15 | 0.004 | 13 | 0.97 | 0.50 | 0.019 |
| LLM-FE donor choice, DeepSeek, search a | 804 | 252 | 0.15 | 0.005 | 14 | 0.97 | 0.52 | 0.021 |
| LLM-FE donor choice, DeepSeek, search b | 807 | 251 | 0.15 | 0.005 | 13 | 0.96 | 0.46 | 0.020 |

- At all 15 targets the collaborator's donors have a lower NDVI than the target on average, and in 34% of the months before Helene the target lies above every one of its donors. SCM weights are non-negative and sum to one, so the fit cannot reach the target in those months, and it misses by 0.055 RMSE over the months it is fitted on.
- The chosen donors share almost none of the collaborator's donors, two in total across the 15 targets, and between 0.95 and 1.00 of the weight sits on other sites. Their counterfactuals lie 0.041 to 0.044 above the collaborator's after Helene, nearly all of the 0.0470 effect.
- LLM-FE keeps 8.42 to 9.07 of the ten donors of the NDVI choice on average. It also fits SCM on its programs' columns, which moves 0.29 to 0.41 of the weight, and its counterfactuals stay within 0.011 of the NDVI choice before Helene and nearly the same after, as the last column shows.

| set a | set b | shared donors, of ten | weight on other donors | counterfactuals apart before Helene, RMS | counterfactual b minus a after Helene |
| --- | --- | --- | --- | --- | --- |
| the collaborator's | chosen by NDVI | 0.13 | 1.00 | 0.049 | +0.043 |
| the collaborator's | LLM-FE donor choice, gpt-oss-120b, search a | 0.13 | 0.97 | 0.049 | +0.044 |
| the collaborator's | LLM-FE donor choice, gpt-oss-120b, search b | 0.13 | 0.95 | 0.048 | +0.043 |
| the collaborator's | LLM-FE donor choice, DeepSeek, search a | 0.13 | 0.99 | 0.050 | +0.041 |
| the collaborator's | LLM-FE donor choice, DeepSeek, search b | 0.13 | 0.97 | 0.048 | +0.042 |
| chosen by NDVI | LLM-FE donor choice, gpt-oss-120b, search a | 9.07 | 0.29 | 0.008 | +0.001 |
| chosen by NDVI | LLM-FE donor choice, gpt-oss-120b, search b | 8.62 | 0.38 | 0.010 | 0.000 |
| chosen by NDVI | LLM-FE donor choice, DeepSeek, search a | 8.56 | 0.41 | 0.011 | -0.002 |
| chosen by NDVI | LLM-FE donor choice, DeepSeek, search b | 8.42 | 0.39 | 0.010 | 0.000 |

The donors LLM-FE swaps in, against the ones it drops from the NDVI choice, with the donors chosen on the months before July 2024, averaged over all swapped donors of a search.

| search | donors | swapped | NDVI RMSE to target, fit months | NDVI RMSE to target, July to September 2024 | distance to target, km | farmland share difference |
| --- | --- | --- | --- | --- | --- | --- |
| gpt-oss-120b, search a | taken in | 49 | 0.051 | 0.047 | 727 | 0.18 |
| gpt-oss-120b, search a | dropped | 49 | 0.047 | 0.060 | 1,200 | 0.17 |
| gpt-oss-120b, search b | taken in | 68 | 0.053 | 0.058 | 679 | 0.20 |
| gpt-oss-120b, search b | dropped | 68 | 0.046 | 0.053 | 1,098 | 0.19 |
| DeepSeek, search a | taken in | 94 | 0.054 | 0.053 | 677 | 0.18 |
| DeepSeek, search a | dropped | 94 | 0.045 | 0.059 | 1,194 | 0.17 |
| DeepSeek, search b | taken in | 72 | 0.051 | 0.054 | 707 | 0.18 |
| DeepSeek, search b | dropped | 72 | 0.046 | 0.049 | 1,085 | 0.17 |

In all four searches the donors LLM-FE takes in lie nearer the target on the map than the ones it drops, and they fit the target's NDVI slightly worse in the months used to choose. On July to September 2024 their NDVI is closer to the target's than that of the dropped ones in two searches and farther in the other two.
