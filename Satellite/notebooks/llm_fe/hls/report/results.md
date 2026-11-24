## LLM-FE features leave the collaborator's effect after Helene in place, and LLM-FE donor choice brings it near zero

Each value is observed minus counterfactual, averaged per target over the months of the collaborator's grid after September 2024, then over the 15 targets, on the same 140 target months. Every fit uses the months before October 2024.

| method | donors | mean effect after Helene |
| --- | --- | --- |
| the collaborator's SCM | the collaborator's, seven to ten | 0.0470 |
| LLM-FE features, gpt-oss-120b, search a | the collaborator's, seven to ten | 0.0433 |
| LLM-FE features, gpt-oss-120b, search b | the collaborator's, seven to ten | 0.0435 |
| LLM-FE features, DeepSeek, search a | the collaborator's, seven to ten | 0.0489 |
| LLM-FE features, DeepSeek, search b | the collaborator's, seven to ten | 0.0435 |
| donors chosen by NDVI | ten of 495 to 704 controls | 0.0041 |
| LLM-FE donor choice, gpt-oss-120b, search a | ten of 495 to 704 controls | 0.0034 |
| LLM-FE donor choice, gpt-oss-120b, search b | ten of 495 to 704 controls | 0.0043 |
| LLM-FE donor choice, DeepSeek, search a | ten of 495 to 704 controls | 0.0060 |
| LLM-FE donor choice, DeepSeek, search b | ten of 495 to 704 controls | 0.0045 |
| prompt with donors, gpt-oss-120b | the prompt's own | 0.0144 |

With the collaborator's donors, the four feature searches give effects of 0.0433 to 0.0489, against the collaborator's 0.0470. With chosen donors, the effect is 0.0034 to 0.0060, and 0.0041 when the donors are chosen on NDVI alone. The prompt with donors from DeepSeek answered 14 of the 15 targets, and the one from GLM-5.3 answered a single target, so neither has a row.

## Before Helene the collaborator's fit already misses by 0.0300, and donor choice closes that gap

Each value is observed minus counterfactual over July, August and September 2024, averaged per target and then over the 15 targets, on the same 45 target months. These months lie inside every fit, which uses the months before October 2024, so the value is the miss of each fit just before the storm. The collaborator's value is read from the collaborator's result table.

| method | donors | mean gap before Helene |
| --- | --- | --- |
| the collaborator's SCM | the collaborator's, seven to ten | 0.0300 |
| LLM-FE features, gpt-oss-120b, search a | the collaborator's, seven to ten | 0.0250 |
| LLM-FE features, gpt-oss-120b, search b | the collaborator's, seven to ten | 0.0258 |
| LLM-FE features, DeepSeek, search a | the collaborator's, seven to ten | 0.0304 |
| LLM-FE features, DeepSeek, search b | the collaborator's, seven to ten | 0.0264 |
| donors chosen by NDVI | ten of 495 to 704 controls | 0.0051 |
| LLM-FE donor choice, gpt-oss-120b, search a | ten of 495 to 704 controls | 0.0033 |
| LLM-FE donor choice, gpt-oss-120b, search b | ten of 495 to 704 controls | 0.0055 |
| LLM-FE donor choice, DeepSeek, search a | ten of 495 to 704 controls | 0.0027 |
| LLM-FE donor choice, DeepSeek, search b | ten of 495 to 704 controls | 0.0047 |

With the collaborator's donors, the miss before the storm is 0.0250 to 0.0304, most of the 0.0470 effect. With chosen donors it falls to 0.0027 to 0.0055, about the size of the effect those fits give after Helene.

## On July to September 2024 held out, LLM-FE donor choice has the lowest error

Each value is the RMSE per target over July, August and September 2024, then the mean over the 15 targets, on the same 45 target months. Every fit uses the months before July 2024, so these months are held out. The collaborator's result tables hold no fit that leaves these months out, so the collaborator's SCM has no row.

| method | donors | mean per-target RMSE |
| --- | --- | --- |
| LLM-FE features, gpt-oss-120b, search a | the collaborator's, seven to ten | 0.0471 |
| LLM-FE features, gpt-oss-120b, search b | the collaborator's, seven to ten | 0.0484 |
| LLM-FE features, DeepSeek, search a | the collaborator's, seven to ten | 0.0502 |
| LLM-FE features, DeepSeek, search b | the collaborator's, seven to ten | 0.0477 |
| donors chosen by NDVI | ten of 495 to 704 controls | 0.0374 |
| LLM-FE donor choice, gpt-oss-120b, search a | ten of 495 to 704 controls | 0.0339 |
| LLM-FE donor choice, gpt-oss-120b, search b | ten of 495 to 704 controls | 0.0318 |
| LLM-FE donor choice, DeepSeek, search a | ten of 495 to 704 controls | 0.0268 |
| LLM-FE donor choice, DeepSeek, search b | ten of 495 to 704 controls | 0.0306 |
| prompt with donors, gpt-oss-120b | the prompt's own | 0.1217 |
| prompt with donors, DeepSeek | the prompt's own | 0.0510 |

Donors chosen by NDVI alone reach 0.0374, below the 0.0471 to 0.0502 of the feature searches with the collaborator's donors. The four LLM-FE donor-choice searches go lower, to 0.0268 to 0.0339, and each is below the NDVI choice at nine or ten of the 15 targets. The prompt with donors from GLM-5.3 answered four of the 15 targets and has no row.
