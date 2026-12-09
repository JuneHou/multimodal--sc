# LLM-FE in front of the paper's SCM on the smoking data, feature arm

Table 1. Pre-Proposition 99 MSPE over 1970 to 1988, one number per method: the mean over the 19 years of (California's observed cigarette sales per capita minus its synthetic California) squared, in packs squared. The paper's row is the value printed on p. 501, from Synth on the 38 donor states with cigarette sales in 1975, 1980 and 1988 and four covariates. LLM-FE rows are the paper's SCM through Synth on all 38 donor states refitted on the columns of the three best programs of the search, fitted on 1970 to 1988, synthetic paths averaged over those of the three whose final fit runs (three for every row except two for the rows LLM-FE fit-years score, gpt-oss-120b, search b; LLM-FE fit-years score, DeepSeek-V4.1-Flash-thinking-low, search b). Each search scored a program by the fit of its synthetic California over the search's own fit years, with a task text that says how the donor weights are chosen. In rows named LLM-FE fit-years score the program sees cigarette sales only, and cigarette sales and every column the program adds enter at 1975, 1980 and 1988, with no covariates.

| method | MSPE 1970 to 1988 |
|---|---|
| the paper's SCM (Abadie, Diamond and Hainmueller 2010) | about 3 |
| LLM-FE fit-years score, gpt-oss-120b, search a | 7.9558 |
| LLM-FE fit-years score, gpt-oss-120b, search b | 3.8668 |
| LLM-FE fit-years score, DeepSeek-V4.1-Flash-thinking-low, search a | 9.0637 |
| LLM-FE fit-years score, DeepSeek-V4.1-Flash-thinking-low, search b | 6.7291 |

The paper prints California's sales as 24 packs lower than its synthetic California by 1997, about 26 packs lower in 2000 and almost 20 packs lower on average over 1989 to 2000. For LLM-FE fit-years score, gpt-oss-120b, search a, California's sales minus the synthetic path are -27.65 packs in 1997, -27.95 in 2000 and -21.41 on average over 1989 to 2000. For LLM-FE fit-years score, gpt-oss-120b, search b, California's sales minus the synthetic path are -24.18 packs in 1997, -24.45 in 2000 and -17.81 on average over 1989 to 2000. For LLM-FE fit-years score, DeepSeek-V4.1-Flash-thinking-low, search a, California's sales minus the synthetic path are -28.11 packs in 1997, -30.60 in 2000 and -23.23 on average over 1989 to 2000. For LLM-FE fit-years score, DeepSeek-V4.1-Flash-thinking-low, search b, California's sales minus the synthetic path are -28.98 packs in 1997, -31.26 in 2000 and -23.32 on average over 1989 to 2000.
