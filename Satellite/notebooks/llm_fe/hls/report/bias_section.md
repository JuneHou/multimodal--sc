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
