# LLM-FE in front of her SCM on her simulated data, feature arm

Table 1. Counterfactual MSE over periods 41 to 60, one number per method and DGP: the mean over the 20 periods of (counterfactual minus her Y0_true) squared, on her shipped datasets (sigma 1.0, her replication 1). Her SCM is her counterfactual RMSE of replication 1 squared, from her mc_replications files. LLM-FE rows are her SCM on all 29 donors refitted on the columns of the three best programs of the search, fitted on periods 1 to 40, counterfactuals averaged over the three.

| method | DGP 1 | DGP 2 |
|---|---|---|
| her SCM | 1.1986 | 0.7936 |
| LLM-FE, gpt-oss-120b, search a | 1.5554 | 1.0283 |
| LLM-FE, gpt-oss-120b, search b | 1.4707 | 0.9401 |
| LLM-FE, DeepSeek-V4.1-Flash-thinking-low, search a | 1.4556 | 0.8806 |
| LLM-FE, DeepSeek-V4.1-Flash-thinking-low, search b | 1.6991 | 0.9595 |

The ATT error is the estimated ATT minus the true ATT of -3. The ATT error of her SCM is 0.1444 in DGP 1 and -0.5343 in DGP 2. The ATT error of LLM-FE, gpt-oss-120b, search a is 0.3958 in DGP 1 and -0.6917 in DGP 2. The ATT error of LLM-FE, gpt-oss-120b, search b is 0.3571 in DGP 1 and -0.7114 in DGP 2. The ATT error of LLM-FE, DeepSeek-V4.1-Flash-thinking-low, search a is 0.3358 in DGP 1 and -0.4487 in DGP 2. The ATT error of LLM-FE, DeepSeek-V4.1-Flash-thinking-low, search b is 0.4577 in DGP 1 and -0.5986 in DGP 2.
