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
