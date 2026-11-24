| set a | set b | shared donors | weight moved | nearest donor of a, km | counterfactual difference before Helene, RMS | counterfactual b minus a after Helene |
|---|---|---|---|---|---|---|
| her | NDVI | 0.13 | 1.000 | 441 | 0.0490 | +0.0429 |
| her | LLM-FE, gpt-oss-120b, search a | 0.13 | 0.967 | 438 | 0.0487 | +0.0436 |
| her | LLM-FE, gpt-oss-120b, search b | 0.13 | 0.950 | 426 | 0.0483 | +0.0427 |
| her | LLM-FE, DeepSeek-V4.1-Flash-thinking-low, search a | 0.13 | 0.990 | 451 | 0.0498 | +0.0409 |
| her | LLM-FE, DeepSeek-V4.1-Flash-thinking-low, search b | 0.13 | 0.969 | 442 | 0.0485 | +0.0425 |
| NDVI | LLM-FE, gpt-oss-120b, search a | 9.07 | 0.291 | 9 | 0.0084 | +0.0007 |
| NDVI | LLM-FE, gpt-oss-120b, search b | 8.62 | 0.378 | 19 | 0.0099 | -0.0002 |
| NDVI | LLM-FE, DeepSeek-V4.1-Flash-thinking-low, search a | 8.56 | 0.412 | 17 | 0.0111 | -0.0019 |
| NDVI | LLM-FE, DeepSeek-V4.1-Flash-thinking-low, search b | 8.42 | 0.387 | 28 | 0.0101 | -0.0004 |

| arm | side | swapped donors | rmse_fit | rmse_held | r_fit | km | d_temp | d_precip | d_elev | d_forest | d_agri |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LLM-FE, gpt-oss-120b, search a | in | 49 | 0.0509 | 0.0473 | 0.9542 | 727.4293 | 3.0509 | 231.1113 | 517.3174 | 0.1337 | 0.1837 |
| LLM-FE, gpt-oss-120b, search a | out | 49 | 0.0465 | 0.0600 | 0.9619 | 1200.2914 | 2.6276 | 227.1964 | 510.8870 | 0.1832 | 0.1659 |
| LLM-FE, gpt-oss-120b, search b | in | 68 | 0.0525 | 0.0580 | 0.9606 | 678.9230 | 2.5471 | 205.7905 | 493.3451 | 0.1571 | 0.1989 |
| LLM-FE, gpt-oss-120b, search b | out | 68 | 0.0465 | 0.0533 | 0.9541 | 1097.6845 | 2.8179 | 208.1881 | 554.3250 | 0.1977 | 0.1916 |
| LLM-FE, DeepSeek-V4.1-Flash-thinking-low, search a | in | 94 | 0.0541 | 0.0534 | 0.9658 | 676.6719 | 2.5783 | 210.2212 | 519.6699 | 0.1703 | 0.1833 |
| LLM-FE, DeepSeek-V4.1-Flash-thinking-low, search a | out | 94 | 0.0448 | 0.0587 | 0.9598 | 1193.7663 | 2.9616 | 241.6760 | 513.2272 | 0.2097 | 0.1657 |
| LLM-FE, DeepSeek-V4.1-Flash-thinking-low, search b | in | 72 | 0.0515 | 0.0539 | 0.9509 | 707.2636 | 2.8727 | 220.7392 | 518.2339 | 0.1617 | 0.1766 |
| LLM-FE, DeepSeek-V4.1-Flash-thinking-low, search b | out | 72 | 0.0458 | 0.0491 | 0.9593 | 1084.6716 | 2.9225 | 217.1818 | 521.6706 | 0.1809 | 0.1747 |
