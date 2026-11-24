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
