## LLM-FE lowers the collaborator's bias before Helene, most when it chooses the donors

Each value is observed minus prediction over July, August and September 2024, averaged per target and then over the 15 targets, on the same 45 target months. Every method is fitted on the months before July 2024.

| method | donors | bias |
| --- | --- | --- |
| the collaborator's SCM | the collaborator's, seven to ten | 0.0415 |
| LLM-FE features, gpt-oss-120b, search a | the collaborator's, seven to ten | 0.0352 |
| LLM-FE features, gpt-oss-120b, search b | the collaborator's, seven to ten | 0.0371 |
| LLM-FE features, DeepSeek, search a | the collaborator's, seven to ten | 0.0396 |
| LLM-FE features, DeepSeek, search b | the collaborator's, seven to ten | 0.0374 |
| LLM-FE donor choice, gpt-oss-120b, search a | ten of 495 to 704 controls | 0.0221 |
| LLM-FE donor choice, gpt-oss-120b, search b | ten of 495 to 704 controls | 0.0219 |
| LLM-FE donor choice, DeepSeek, search a | ten of 495 to 704 controls | 0.0175 |
| LLM-FE donor choice, DeepSeek, search b | ten of 495 to 704 controls | 0.0210 |

After Helene, where the true effect is unknown, the estimated effect is 0.0470 for the collaborator's SCM, 0.0433 to 0.0489 with LLM-FE features and 0.0034 to 0.0060 with LLM-FE donor choice.
LLM-FE was adopted in two ways in front of the collaborator's synthetic control (SCM) on the HLS monthly NDVI of the 15 Hurricane Helene targets. As a feature step it lowers the collaborator's bias before Helene from 0.0415 to between 0.0352 and 0.0396 and leaves the estimated effect after Helene near the collaborator's. As a donor choice it lowers the bias to between 0.0175 and 0.0221, and the estimated effect falls from 0.0470 to between 0.0034 and 0.0060.

