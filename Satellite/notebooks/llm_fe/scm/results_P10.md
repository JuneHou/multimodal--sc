Table 1. The comparison target: each target site's observed value in August 2024 (P10), the one table every method is scored against (Sentinel-1 in dB; Sentinel-2 reflectance and indices)

Sentinel-1

| target site | VV | VH | VV_minus_VH |
|---|---|---|---|
| treatment_0015 | -10.4499 | -16.7269 | 6.2770 |
| treatment_0016 | -10.1566 | -16.3765 | 6.2199 |
| treatment_0017 | -7.4130 | -13.9993 | 6.5863 |
| treatment_0018 | -9.0993 | -15.6962 | 6.5969 |
| treatment_0019 | -8.5193 | -15.1128 | 6.5935 |
| treatment_0020 | -8.7076 | -15.1591 | 6.4515 |
| treatment_0021 | -10.3955 | -16.1463 | 5.7508 |
| treatment_0022 | -10.1699 | -15.9569 | 5.7870 |
| treatment_0023 | -9.7723 | -16.1797 | 6.4133 |
| treatment_0024 | -8.7874 | -15.4862 | 6.6987 |
| treatment_0025 | -8.5642 | -15.1343 | 6.5701 |
| treatment_0027 | -9.6379 | -16.0006 | 6.3628 |

Sentinel-2

| target site | B2 | B3 | B4 | B8 | B11 | B12 | NDVI | NDWI |
|---|---|---|---|---|---|---|---|---|
| treatment_0001 | 0.0503 | 0.0692 | 0.0523 | 0.3668 | 0.2076 | 0.1068 | 0.7455 | -0.6777 |
| treatment_0002 | 0.0333 | 0.0525 | 0.0335 | 0.3684 | 0.1825 | 0.0845 | 0.8322 | -0.7500 |
| treatment_0003 | 0.0745 | 0.0886 | 0.0595 | 0.4527 | 0.2024 | 0.0967 | 0.7741 | -0.6767 |
| treatment_0004 | 0.0542 | 0.0739 | 0.0566 | 0.3597 | 0.2251 | 0.1176 | 0.7247 | -0.6510 |
| treatment_0005 | 0.0447 | 0.0585 | 0.0427 | 0.3237 | 0.1819 | 0.0870 | 0.7741 | -0.6961 |
| treatment_0006 | 0.0523 | 0.0701 | 0.0544 | 0.3651 | 0.2008 | 0.1029 | 0.7523 | -0.6863 |
| treatment_0007 | 0.0345 | 0.0522 | 0.0285 | 0.3878 | 0.1996 | 0.0823 | 0.8629 | -0.7609 |
| treatment_0008 | 0.0374 | 0.0576 | 0.0340 | 0.3879 | 0.2125 | 0.0959 | 0.8378 | -0.7430 |
| treatment_0009 | 0.0377 | 0.0581 | 0.0353 | 0.3832 | 0.2156 | 0.0989 | 0.8310 | -0.7393 |
| treatment_0010 | 0.0463 | 0.0677 | 0.0477 | 0.3703 | 0.2375 | 0.1188 | 0.7682 | -0.6843 |
| treatment_0011 | 0.0374 | 0.0562 | 0.0327 | 0.3949 | 0.2045 | 0.0880 | 0.8368 | -0.7416 |
| treatment_0012 | 0.0333 | 0.0497 | 0.0273 | 0.3595 | 0.1894 | 0.0778 | 0.8575 | -0.7558 |
| treatment_0013 | 0.0428 | 0.0616 | 0.0384 | 0.4048 | 0.2079 | 0.0936 | 0.8291 | -0.7353 |
| treatment_0014 | 0.0492 | 0.0670 | 0.0398 | 0.4251 | 0.2256 | 0.0979 | 0.8264 | -0.7232 |
| treatment_0015 | 0.0454 | 0.0651 | 0.0464 | 0.3923 | 0.2108 | 0.1066 | 0.7906 | -0.7127 |

Table 2. Sentinel-1, 12 target sites, one number per method and band: her notebook 15 Block 10 (cell 20) run unchanged on every method's predictions: per target site and band the squared error of August 2024 (observed from Table 1), then the mean over the target sites (her mean_mse), in band units; Sentinel-2 values multiplied by 10,000

| method | design | VV | VH | VV_minus_VH |
|---|---|---|---|---|
| LLM-FE DeepSeek-V4.1-Flash-thinking-low, search a | SCM | 0.0633 | 0.0920 | 0.0435 |
| LLM-FE DeepSeek-V4.1-Flash-thinking-low, search b | SCM | 0.0685 | 0.1041 | 0.0444 |
| LLM-FE gpt-oss-120b, search a | SCM | 0.0680 | 0.1040 | 0.0456 |
| LLM-FE gpt-oss-120b, search b | SCM | 0.0674 | 0.0973 | 0.0437 |
| her SCM, notebook 15 code | SCM | 0.0711 | 0.1142 | 0.0505 |
| SHC prompt [anon], Kimi-K3-thinking-low | SHC | 0.1067 | 0.1765 | 0.0286 |
| SHC prompt [anon], gpt-oss-120b | SHC | 0.1519 | 0.2965 | 0.0508 |
| SHC prompt [nocal], Kimi-K3-thinking-low | SHC | 0.1047 | 0.1536 | 0.0232 |
| SHC prompt [nocal], gpt-oss-120b | SHC | 0.0933 | 0.4135 | 0.1928 |
| SHC prompt [noguide], Kimi-K3-thinking-low | SHC | 0.1146 | 0.1697 | 0.0368 |
| SHC prompt [noguide], gpt-oss-120b | SHC | 0.0770 | 0.1434 | 0.0396 |
| SHC prompt [rule], Kimi-K3-thinking-low | SHC | 0.1061 | 0.2079 | 0.0357 |
| SHC prompt [rule], gpt-oss-120b | SHC | 0.1003 | 0.1709 | 0.0346 |
| SHC prompt [steps], gpt-5.5 | SHC | 0.1374 | 0.3135 | 0.0710 |
| SHC prompt [steps], gpt-oss-120b | SHC | 0.1254 | 0.3080 | 0.0749 |
| SHC prompt, DeepSeek-V4.1-Flash-thinking-low | SHC | 0.1144 | 0.2097 | 0.0419 |
| SHC prompt, gpt-5.5 | SHC | 0.1285 | 0.2363 | 0.0354 |
| SHC prompt, gpt-oss-120b | SHC | 0.1907 | 0.2811 | 0.0287 |
| SHC prompt, gpt-oss-120b (default effort) | SHC | 0.1147 | 0.1789 | 0.0375 |
| SkillFoundry profile deepseek code provided, DeepSeek-V4.1-Flash-thinking-low | SHC | 0.2017 | 0.4336 | 0.0410 |
| SkillFoundry profile deepseek code provided, GLM-5.3 | SHC | 0.1954 | 0.4336 | 0.0410 |
| SkillFoundry profile deepseek code provided, openai:gpt-5.5 | SHC | 0.1888 | 0.4336 | 0.0410 |
| SkillFoundry profile deepseek code written, GLM-5.3 | SHC | 0.1366 | 0.6874 | 0.4047 |
| SkillFoundry profile deepseek code written, openai:gpt-5.5 | SHC | 0.1608 | 0.2101 | 0.0554 |
| SkillFoundry profile gpt-5.4 code provided, DeepSeek-V4.1-Flash-thinking-low | SHC | 0.5645 | 1.2239 | 0.3190 |
| SkillFoundry profile gpt-5.4 code provided, GLM-5.3 | SHC | 0.5645 | 1.2239 | 0.3190 |
| SkillFoundry profile gpt-5.4 code provided, openai:gpt-5.5 | SHC | 0.5645 | 1.2239 | 0.3190 |
| SkillFoundry profile gpt-5.4 code written, openai:gpt-5.5 | SHC | 0.1709 | 0.4023 | 0.1226 |
| her SHC, notebook 10 code | SHC | 0.1631 | 0.2417 | 0.0269 |
| rule: holt_damped | SHC | 0.0852 | 0.1290 | 0.0214 |
| rule: last3_mean | SHC | 0.0747 | 0.1179 | 0.0222 |
| rule: linear4 | SHC | 0.1308 | 0.1578 | 0.2337 |
| rule: linear9 | SHC | 0.1078 | 0.1311 | 0.0251 |
| rule: own_mean | SHC | 0.0565 | 0.5264 | 0.3472 |
| rule: persistence | SHC | 0.1631 | 0.2417 | 0.0269 |
| skill shc-configure, GLM-5.3 | SHC | 0.1635 | 0.2407 | 0.0265 |
| skill shc-configure, gpt-oss-120b | SHC | 0.1403 | 0.2752 | 0.1072 |
| skill shc-configure, openai:gpt-5.5 | SHC | 0.1635 | 0.2407 | 0.0265 |
| skill shc-design, GLM-5.3 | SHC | 0.0717 | 0.3329 | 0.1394 |
| skill shc-design, gpt-oss-120b | SHC | 0.0413 | 0.3842 | 0.2597 |
| skill shc-design, openai:gpt-5.5 | SHC | 0.0868 | 0.3063 | 0.0932 |
| skill shc-implement, DeepSeek-V4.1-Flash-thinking-low | SHC | 0.1380 | 0.4517 | 0.1421 |
| skill shc-implement, GLM-5.3 | SHC | 9.3280 | 67.7203 | 41.4807 |
| skill shc-implement, gpt-oss-120b | SHC | 1.0098 | 8.3400 | 12.9388 |
| skill shc-implement, openai:gpt-5.5 | SHC | 0.1004 | 0.4307 | 0.1489 |

Table 3. Sentinel-2, 15 target sites, one number per method and band: her notebook 15 Block 10 (cell 20) run unchanged on every method's predictions: per target site and band the squared error of August 2024 (observed from Table 1), then the mean over the target sites (her mean_mse), in band units; Sentinel-2 values multiplied by 10,000

| method | design | B2 | B3 | B4 | B8 | B11 | B12 | NDVI | NDWI |
|---|---|---|---|---|---|---|---|---|---|
| LLM-FE DeepSeek-V4.1-Flash-thinking-low, search a | SCM | 0.67 | 0.62 | 0.76 | 11.15 | 2.66 | 1.17 | 18.19 | 6.50 |
| LLM-FE DeepSeek-V4.1-Flash-thinking-low, search b | SCM | 0.58 | 0.55 | 0.70 | 10.47 | 2.51 | 1.14 | 18.68 | 6.75 |
| LLM-FE gpt-oss-120b, search a | SCM | 0.77 | 0.70 | 0.81 | 11.29 | 2.63 | 1.18 | 19.08 | 7.03 |
| LLM-FE gpt-oss-120b, search b | SCM | 0.71 | 0.64 | 0.78 | 10.91 | 2.59 | 1.20 | 20.01 | 7.20 |
| her SCM, notebook 15 code | SCM | 0.74 | 0.65 | 0.80 | 11.03 | 2.68 | 1.20 | 19.19 | 6.94 |
| SHC prompt [anon], gpt-oss-120b | SHC | 3.10 | 2.13 | 2.79 | 44.19 | 11.28 | 5.51 | 27.87 | 14.27 |
| SHC prompt [nocal], Kimi-K3-thinking-low | SHC | 3.35 | 3.49 | 4.79 | 17.12 | 18.24 | 8.48 | 78.39 | 35.77 |
| SHC prompt [nocal], gpt-oss-120b | SHC | 4.18 | 3.30 | 3.72 | 56.01 | 14.57 | 4.99 | 30.36 | 21.05 |
| SHC prompt [noguide], Kimi-K3-thinking-low | SHC | 2.85 | 2.51 | 5.26 | 9.39 | 17.58 | 8.73 | 82.95 | 29.84 |
| SHC prompt [noguide], gpt-oss-120b | SHC | 2.78 | 3.02 | 2.89 | 55.77 | 10.93 | 4.57 | 34.85 | 17.22 |
| SHC prompt [rule], Kimi-K3-thinking-low | SHC | 3.05 | 2.90 | 5.29 | 13.70 | 21.36 | 8.82 | 88.51 | 37.39 |
| SHC prompt [rule], gpt-oss-120b | SHC | 3.84 | 3.66 | 3.55 | 39.06 | 11.10 | 3.71 | 44.05 | 21.96 |
| SHC prompt [steps], gpt-5.5 | SHC | 2.96 | 2.63 | 2.90 | 26.86 | 12.36 | 4.77 | 23.68 | 13.89 |
| SHC prompt [steps], gpt-oss-120b | SHC | 2.88 | 2.68 | 2.90 | 27.91 | 12.11 | 4.75 | 24.48 | 14.43 |
| SHC prompt, Kimi-K3-thinking-low | SHC | 3.21 | 3.18 | 6.22 | 11.98 | 19.17 | 9.91 | 106.97 | 41.04 |
| SHC prompt, gpt-5.5 | SHC | 3.53 | 3.51 | 6.68 | 14.01 | 25.66 | 15.23 | 135.50 | 56.93 |
| SHC prompt, gpt-oss-120b | SHC | 2.22 | 1.97 | 2.03 | 21.45 | 6.98 | 2.97 | 42.75 | 13.52 |
| SHC prompt, gpt-oss-120b (default effort) | SHC | 2.70 | 2.04 | 3.27 | 13.72 | 17.44 | 6.94 | 63.54 | 21.30 |
| SkillFoundry profile deepseek code provided, DeepSeek-V4.1-Flash-thinking-low | SHC | 3.97 | 3.99 | 2.81 | 90.87 | 29.55 | 12.13 | 38.45 | 19.36 |
| SkillFoundry profile deepseek code provided, GLM-5.3 | SHC | 3.97 | 3.99 | 2.81 | 90.87 | 29.55 | 12.13 | 38.45 | 19.36 |
| SkillFoundry profile deepseek code provided, gpt-oss-120b | SHC | 5.10 | 5.99 | 2.75 | 173.66 | 31.34 | 13.70 | 116.25 | 19.81 |
| SkillFoundry profile deepseek code provided, openai:gpt-5.5 | SHC | 3.85 | 3.99 | 2.81 | 89.53 | 31.39 | 13.12 | 34.68 | 17.38 |
| SkillFoundry profile deepseek code written, GLM-5.3 | SHC | 5.73 | 3.36 | 5.72 | 209.90 | 14.57 | 14.37 | 461.67 | 117.11 |
| SkillFoundry profile deepseek code written, openai:gpt-5.5 | SHC | 4.00 | 3.43 | 3.68 | 21.09 | 14.05 | 5.53 | 27.63 | 17.13 |
| SkillFoundry profile gpt-5.4 code provided, DeepSeek-V4.1-Flash-thinking-low | SHC | 27.40 | 45.08 | 14.54 | 154.08 | 123.22 | 70.39 | 184.34 | 185.63 |
| SkillFoundry profile gpt-5.4 code provided, GLM-5.3 | SHC | 27.40 | 45.08 | 14.54 | 154.08 | 123.22 | 70.39 | 184.34 | 185.63 |
| SkillFoundry profile gpt-5.4 code provided, openai:gpt-5.5 | SHC | 27.40 | 45.08 | 14.54 | 154.08 | 123.22 | 70.39 | 184.34 | 185.63 |
| SkillFoundry profile gpt-5.4 code written, openai:gpt-5.5 | SHC | 6.17 | 6.31 | 5.86 | 77.84 | 15.53 | 5.01 | 39.45 | 374.45 |
| her SHC, notebook 10 code | SHC | 2.85 | 2.74 | 2.89 | 28.12 | 12.39 | 4.91 | 22.53 | 12.81 |
| rule: holt_damped | SHC | 2.31 | 2.47 | 2.24 | 19.97 | 10.99 | 3.90 | 60.11 | 42.77 |
| rule: last3_mean | SHC | 1.98 | 2.56 | 1.58 | 84.01 | 8.20 | 2.72 | 17.57 | 12.88 |
| rule: linear4 | SHC | 7.34 | 4.72 | 7.85 | 210.27 | 5.97 | 6.52 | 273.31 | 201.58 |
| rule: linear9 | SHC | 4.31 | 8.08 | 3.14 | 185.12 | 23.18 | 7.14 | 35.27 | 14.04 |
| rule: own_mean | SHC | 1.47 | 1.32 | 5.38 | 102.06 | 6.91 | 15.46 | 473.31 | 108.32 |
| rule: persistence | SHC | 2.92 | 2.76 | 2.91 | 28.58 | 12.34 | 4.87 | 23.48 | 13.95 |
| skill shc-configure, GLM-5.3 | SHC | 3.22 | 3.06 | 3.36 | 27.10 | 12.84 | 5.43 | 28.97 | 16.85 |
| skill shc-configure, gpt-oss-120b | SHC | 3.65 | 4.09 | 5.69 | 26.94 | 17.85 | 12.09 | 103.86 | 55.06 |
| skill shc-configure, openai:gpt-5.5 | SHC | 3.47 | 3.39 | 3.95 | 27.55 | 13.67 | 6.61 | 41.30 | 22.55 |
| skill shc-design, GLM-5.3 | SHC | 2.91 | 2.60 | 3.20 | 26.90 | 6.06 | 3.91 | 62.58 | 22.62 |
| skill shc-design, gpt-oss-120b | SHC | 2.26 | 1.91 | 2.39 | 67.57 | 6.04 | 6.66 | 159.06 | 41.28 |
| skill shc-design, openai:gpt-5.5 | SHC | 2.75 | 2.62 | 2.86 | 19.20 | 9.65 | 5.13 | 37.71 | 19.18 |
| skill shc-implement, GLM-5.3 | SHC | 23.67 | 46.90 | 33.62 | 1142.66 | 537.46 | 168.33 | 4060.79 | 3561.89 |
| skill shc-implement, gpt-oss-120b | SHC | 3.00 | 3.53 | 2.49 | 48.99 | 12.11 | 8.65 | 69.17 | 59.72 |
| skill shc-implement, openai:gpt-5.5 | SHC | 2.19 | 1.93 | 3.94 | 37.27 | 11.70 | 11.86 | 198.71 | 51.07 |

Table 4. SCM with ten donors and with five donors, one number per method and band: her notebook 15 Block 10 (cell 20) run unchanged on every method's predictions: per target site and band the squared error of August 2024 (observed from Table 1), then the mean over the target sites (her mean_mse), in band units; Sentinel-2 values multiplied by 10,000

Sentinel-1

| method | donors | VV | VH | VV_minus_VH |
|---|---|---|---|---|
| LLM-FE DeepSeek-V4.1-Flash-thinking-low, search a | 10 | 0.0633 | 0.0920 | 0.0435 |
| LLM-FE DeepSeek-V4.1-Flash-thinking-low, search b | 10 | 0.0685 | 0.1041 | 0.0444 |
| LLM-FE gpt-oss-120b, search a | 10 | 0.0680 | 0.1040 | 0.0456 |
| LLM-FE gpt-oss-120b, search b | 10 | 0.0674 | 0.0973 | 0.0437 |
| her SCM, notebook 15 code | 10 | 0.0711 | 0.1142 | 0.0505 |
| SCM prompt, five donors, gpt-oss-120b | 5 | 0.1067 | 0.2788 | 0.1143 |
| her early SCM test (scripts/14_test_scm_validation), five donors | 5 | 0.3180 | 0.2202 | 0.0559 |

Sentinel-2

| method | donors | B2 | B3 | B4 | B8 | B11 | B12 | NDVI | NDWI |
|---|---|---|---|---|---|---|---|---|---|
| LLM-FE DeepSeek-V4.1-Flash-thinking-low, search a | 10 | 0.67 | 0.62 | 0.76 | 11.15 | 2.66 | 1.17 | 18.19 | 6.50 |
| LLM-FE DeepSeek-V4.1-Flash-thinking-low, search b | 10 | 0.58 | 0.55 | 0.70 | 10.47 | 2.51 | 1.14 | 18.68 | 6.75 |
| LLM-FE gpt-oss-120b, search a | 10 | 0.77 | 0.70 | 0.81 | 11.29 | 2.63 | 1.18 | 19.08 | 7.03 |
| LLM-FE gpt-oss-120b, search b | 10 | 0.71 | 0.64 | 0.78 | 10.91 | 2.59 | 1.20 | 20.01 | 7.20 |
| her SCM, notebook 15 code | 10 | 0.74 | 0.65 | 0.80 | 11.03 | 2.68 | 1.20 | 19.19 | 6.94 |
| SCM prompt, five donors, gpt-oss-120b | 5 | 1.87 | 1.75 | 2.21 | 15.66 | 7.07 | 3.52 | 36.57 | 32.01 |
| her early SCM test (scripts/14_test_scm_validation), five donors | 5 | 0.55 | 0.61 | 0.71 | 8.77 | 2.64 | 1.46 | 15.12 | 11.16 |

Not in Tables 2 to 4: methods without a prediction for every band of every target site of a sensor

| method | sensor | target sites predicted |
|---|---|---|
| SCM prompt, five donors, Kimi-K3-thinking-low | Sentinel-1 | 9 of 12 |
| SCM prompt, five donors, gpt-oss-120b (default effort) | Sentinel-1 | 11 of 12 |
| SHC prompt [steps], DeepSeek-V4-Flash-thinking-low | Sentinel-1 | 0 of 12 |
| SHC prompt [steps], DeepSeek-V4.1-Flash-thinking-low | Sentinel-1 | 1 of 12 |
| SHC prompt [steps], GLM-5.3 | Sentinel-1 | 0 of 12 |
| SHC prompt [steps], Kimi-K3-thinking-low | Sentinel-1 | 11 of 12 |
| SHC prompt, DeepSeek-V4-Flash-thinking-low | Sentinel-1 | 0 of 12 |
| SHC prompt, GLM-5.3 | Sentinel-1 | 0 of 12 |
| SHC prompt, Kimi-K3-thinking-low | Sentinel-1 | 11 of 12 |
| SkillFoundry profile deepseek code provided, gpt-oss-120b | Sentinel-1 | 11 of 12 |
| SkillFoundry profile deepseek code written, DeepSeek-V4.1-Flash-thinking-low | Sentinel-1 | 1 of 12 |
| SkillFoundry profile deepseek code written, gpt-oss-120b | Sentinel-1 | 6 of 12 |
| SkillFoundry profile gpt-5.4 code provided, gpt-oss-120b | Sentinel-1 | 11 of 12 |
| SkillFoundry profile gpt-5.4 code written, DeepSeek-V4.1-Flash-thinking-low | Sentinel-1 | 11 of 12 |
| SkillFoundry profile gpt-5.4 code written, GLM-5.3 | Sentinel-1 | 11 of 12 |
| SkillFoundry profile gpt-5.4 code written, gpt-oss-120b | Sentinel-1 | 11 of 12 |
| skill shc-configure, DeepSeek-V4.1-Flash-thinking-low | Sentinel-1 | 11 of 12 |
| SCM prompt, five donors, Kimi-K3-thinking-low | Sentinel-2 | 10 of 15 |
| SCM prompt, five donors, gpt-oss-120b (default effort) | Sentinel-2 | 2 of 15 |
| SHC prompt [anon], Kimi-K3-thinking-low | Sentinel-2 | 14 of 15 |
| SHC prompt [steps], DeepSeek-V4-Flash-thinking-low | Sentinel-2 | 0 of 15 |
| SHC prompt [steps], DeepSeek-V4.1-Flash-thinking-low | Sentinel-2 | 3 of 15 |
| SHC prompt [steps], GLM-5.3 | Sentinel-2 | 0 of 15 |
| SHC prompt [steps], Kimi-K3-thinking-low | Sentinel-2 | 8 of 15 |
| SHC prompt, DeepSeek-V4-Flash-thinking-low | Sentinel-2 | 0 of 15 |
| SHC prompt, DeepSeek-V4.1-Flash-thinking-low | Sentinel-2 | 8 of 15 |
| SHC prompt, GLM-5.3 | Sentinel-2 | 3 of 15 |
| SkillFoundry profile deepseek code written, DeepSeek-V4.1-Flash-thinking-low | Sentinel-2 | 0 of 15 |
| SkillFoundry profile deepseek code written, gpt-oss-120b | Sentinel-2 | 10 of 15 |
| SkillFoundry profile gpt-5.4 code provided, gpt-oss-120b | Sentinel-2 | 13 of 15 |
| SkillFoundry profile gpt-5.4 code written, DeepSeek-V4.1-Flash-thinking-low | Sentinel-2 | 13 of 15 |
| SkillFoundry profile gpt-5.4 code written, GLM-5.3 | Sentinel-2 | 13 of 15 |
| SkillFoundry profile gpt-5.4 code written, gpt-oss-120b | Sentinel-2 | 12 of 15 |
| skill shc-configure, DeepSeek-V4.1-Flash-thinking-low | Sentinel-2 | 9 of 15 |
| skill shc-implement, DeepSeek-V4.1-Flash-thinking-low | Sentinel-2 | 14 of 15 |
