# Agreement between the Virginia crop report text and the monthly NDVI of the 15 targets

A language model read all weekly Virginia crop reports released in each month from May to September 2024 and named the month's crop condition as poor, fair, good or excellent. For each target, the change of that class from the month before was set against the change of the target's monthly NDVI from the month before, and the Pearson correlation over June to September measures the agreement.

## The reports read in each month

| month | reports |
|---|---|
| 2024-05 | the 9th weekly report of 2024, week ending 2024-05-05; the 10th weekly report of 2024, week ending 2024-05-12; the 11th weekly report of 2024, week ending 2024-05-19; the 12th weekly report of 2024, week ending 2024-05-26 |
| 2024-06 | the 13th weekly report of 2024, week ending 2024-06-02; the 14th weekly report of 2024, week ending 2024-06-09; the 15th weekly report of 2024, week ending 2024-06-16; the 16th weekly report of 2024, week ending 2024-06-23 |
| 2024-07 | the 17th weekly report of 2024, week ending 2024-06-30; the 18th weekly report of 2024, week ending 2024-07-07; the 19th weekly report of 2024, week ending 2024-07-14; the 20th weekly report of 2024, week ending 2024-07-21; the 21st weekly report of 2024, week ending 2024-07-28 |
| 2024-08 | the 22nd weekly report of 2024, week ending 2024-08-04; the 23rd weekly report of 2024, week ending 2024-08-11; the 24th weekly report of 2024, week ending 2024-08-18; the 25th weekly report of 2024, week ending 2024-08-25 |
| 2024-09 | the 26th weekly report of 2024, week ending 2024-09-01; the 27th weekly report of 2024, week ending 2024-09-08; the 28th weekly report of 2024, week ending 2024-09-15; the 29th weekly report of 2024, week ending 2024-09-22 |

Weekly Virginia Crop Progress and Condition reports grouped by the month they were released.

## The crop condition each model gave each month

| month | gpt-oss-120b | GLM-5.3 | DeepSeek-V4.1-Flash-thinking-low |
|---|---|---|---|
| 2024-05 | fair | fair | fair |
| 2024-06 | fair | fair | fair |
| 2024-07 | fair | poor | fair |
| 2024-08 | fair | fair | fair |
| 2024-09 | poor | poor | fair |

Class each model named after reading the month's reports.

## The correlation of each target

| target | gpt-oss-120b | GLM-5.3 | DeepSeek-V4.1-Flash-thinking-low |
|---|---|---|---|
| T0001 | −0.008 | 0.081 | not defined |
| T0029 | −0.392 | −0.500 | not defined |
| T0035 | 0.582 | 0.995 | not defined |
| T0044 | −0.758 | 0.028 | not defined |
| T0047 | 0.528 | −0.357 | not defined |
| T0048 | 0.750 | 0.713 | not defined |
| T0053 | −0.232 | −0.702 | not defined |
| T0056 | 0.441 | 0.386 | not defined |
| T0057 | 0.127 | 0.638 | not defined |
| T0058 | 0.781 | 0.020 | not defined |
| T0061 | 0.416 | −0.085 | not defined |
| T0072 | 0.498 | 0.849 | not defined |
| T0074 | 0.241 | 0.430 | not defined |
| T0075 | 0.371 | 0.982 | not defined |
| T0080 | 0.766 | 0.923 | not defined |

Pearson correlation over the four changes from the month before, June to September 2024, of each model's coded crop condition (poor 1, fair 2, good 3, excellent 4) and each target's monthly NDVI.

## The summary of each model

| model | median correlation | targets with a positive correlation |
|---|---|---|
| gpt-oss-120b | 0.416 | 11 of 15 |
| GLM-5.3 | 0.386 | 11 of 15 |
| DeepSeek-V4.1-Flash-thinking-low | not defined | 0 of 0 |

Median and count over the targets whose correlation is defined.

