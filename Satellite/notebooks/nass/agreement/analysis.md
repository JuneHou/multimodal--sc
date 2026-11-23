# Where each model's reading of the Virginia crop reports moves with the targets' monthly NDVI, and how the three models read the reports

This analysis reads the records of the agreement check, in which three language models each read the weekly Virginia crop progress and condition reports released in each month from 2024-05 to 2024-09 and named the month's crop condition as poor, fair, good or excellent. Each model's change of class from the month before is set against each target's change of monthly NDVI from the month before, for the 15 targets. No model was called for this analysis.

## 1. The class changes each model gives every target

| model | 2024-06 | 2024-07 | 2024-08 | 2024-09 |
|---|---|---|---|---|
| gpt-oss-120b | 0 | 0 | 0 | −1 |
| GLM-5.3 | 0 | −1 | +1 | −1 |
| DeepSeek-V4.1-Flash-thinking-low | 0 | 0 | 0 | 0 |

Change of each model's coded crop condition (poor 1, fair 2, good 3, excellent 4) from the month before. A model gives one class per month for the whole state, so these changes are the same for every target.

## 2. When a correlation is high

### 2a. The NDVI change of each target

| target | 2024-06 | 2024-07 | 2024-08 | 2024-09 |
|---|---|---|---|---|
| T0029 | 0.008 | −0.004 | −0.011 | 0.004 |
| T0061 | 0.021 | 0.001 | −0.012 | −0.009 |
| T0058 | 0.010 | 0.003 | −0.017 | −0.030 |
| T0047 | 0.008 | 0.009 | −0.023 | −0.021 |
| T0001 | 0.002 | −0.012 | −0.010 | −0.007 |
| T0074 | 0.017 | −0.014 | −0.003 | −0.006 |
| T0053 | 0.016 | 0.008 | −0.014 | 0.010 |
| T0080 | 0.009 | −0.015 | 0.016 | −0.029 |
| T0057 | 0.013 | −0.006 | 0.007 | 0.002 |
| T0035 | −0.000 | −0.014 | 0.010 | −0.016 |
| T0056 | −0.026 | 0.021 | 0.033 | −0.015 |
| T0044 | −0.007 | −0.033 | −0.012 | 0.008 |
| T0072 | −0.029 | −0.017 | 0.057 | −0.040 |
| T0075 | −0.018 | −0.067 | 0.050 | −0.050 |
| T0048 | 0.008 | 0.022 | 0.040 | −0.006 |

Change of each target's monthly NDVI from the month before, three decimals. Targets are listed from the largest forest share of the patch to the smallest (section 5).

### 2b. Each month's share of the correlation

gpt-oss-120b

| target | 2024-06 | 2024-07 | 2024-08 | 2024-09 | correlation |
|---|---|---|---|---|---|
| T0029 | 0.168 | −0.062 | −0.204 | −0.294 | −0.392 |
| T0061 | 0.232 | 0.008 | −0.136 | 0.312 | 0.416 |
| T0058 | 0.166 | 0.107 | −0.078 | 0.586 | 0.781 |
| T0047 | 0.142 | 0.146 | −0.156 | 0.396 | 0.528 |
| T0001 | 0.234 | −0.138 | −0.098 | −0.006 | −0.008 |
| T0074 | 0.233 | −0.159 | −0.013 | 0.181 | 0.241 |
| T0053 | 0.144 | 0.038 | −0.240 | −0.174 | −0.232 |
| T0080 | 0.109 | −0.084 | 0.166 | 0.575 | 0.766 |
| T0057 | 0.183 | −0.212 | 0.061 | 0.095 | 0.127 |
| T0035 | 0.066 | −0.125 | 0.205 | 0.437 | 0.582 |
| T0056 | −0.170 | 0.103 | 0.178 | 0.331 | 0.441 |
| T0044 | 0.036 | −0.214 | −0.011 | −0.569 | −0.758 |
| T0072 | −0.082 | −0.038 | 0.244 | 0.373 | 0.498 |
| T0075 | 0.010 | −0.147 | 0.230 | 0.279 | 0.371 |
| T0048 | −0.066 | 0.050 | 0.204 | 0.563 | 0.750 |

Share of each month in the Pearson correlation between gpt-oss-120b's class changes and the target's NDVI changes over 2024-06 to 2024-09. The four shares add to the correlation. Targets are listed as in table 2a.

GLM-5.3

| target | 2024-06 | 2024-07 | 2024-08 | 2024-09 | correlation |
|---|---|---|---|---|---|
| T0029 | 0.088 | 0.098 | −0.532 | −0.153 | −0.500 |
| T0061 | 0.121 | −0.013 | −0.356 | 0.163 | −0.085 |
| T0058 | 0.087 | −0.168 | −0.204 | 0.306 | 0.020 |
| T0047 | 0.074 | −0.229 | −0.408 | 0.207 | −0.357 |
| T0001 | 0.122 | 0.216 | −0.255 | −0.003 | 0.081 |
| T0074 | 0.122 | 0.249 | −0.035 | 0.094 | 0.430 |
| T0053 | 0.075 | −0.059 | −0.627 | −0.091 | −0.702 |
| T0080 | 0.057 | 0.132 | 0.434 | 0.300 | 0.923 |
| T0057 | 0.096 | 0.333 | 0.160 | 0.050 | 0.638 |
| T0035 | 0.034 | 0.196 | 0.536 | 0.228 | 0.995 |
| T0056 | −0.089 | −0.162 | 0.464 | 0.173 | 0.386 |
| T0044 | 0.019 | 0.336 | −0.030 | −0.297 | 0.028 |
| T0072 | −0.043 | 0.059 | 0.638 | 0.195 | 0.849 |
| T0075 | 0.005 | 0.230 | 0.601 | 0.145 | 0.982 |
| T0048 | −0.034 | −0.078 | 0.531 | 0.294 | 0.713 |

Share of each month in the Pearson correlation between GLM-5.3's class changes and the target's NDVI changes over 2024-06 to 2024-09. The four shares add to the correlation. Targets are listed as in table 2a.

DeepSeek-V4.1-Flash-thinking-low read every month as the same class, so its class changes are all 0 and its correlation is not defined at any target.

## 3. Which targets move with each change of class

### 3a. NDVI directions by month

| month | targets whose NDVI fell | targets whose NDVI rose |
|---|---|---|
| 2024-06 | 5 | 10 |
| 2024-07 | 9 | 6 |
| 2024-08 | 8 | 7 |
| 2024-09 | 11 | 4 |

Number of the 15 targets whose monthly NDVI fell or rose from the month before.

### 3b. Agreement with each change of class

| model | month | class change | targets that agree | targets that disagree |
|---|---|---|---|---|
| gpt-oss-120b | 2024-09 | fair to poor | 11 | 4 |
| GLM-5.3 | 2024-07 | fair to poor | 9 | 6 |
| GLM-5.3 | 2024-08 | poor to fair | 7 | 8 |
| GLM-5.3 | 2024-09 | fair to poor | 11 | 4 |

Number of the 15 targets whose NDVI change has the same direction as the model's class change (agree) or the opposite direction (disagree), for every model and month in which the class changed.

| model | month | class change | targets that agree | targets that disagree |
|---|---|---|---|---|
| gpt-oss-120b | 2024-09 | fair to poor | T0061, T0058, T0047, T0001, T0074, T0080, T0035, T0056, T0072, T0075, T0048 | T0029, T0053, T0057, T0044 |
| GLM-5.3 | 2024-07 | fair to poor | T0029, T0001, T0074, T0080, T0057, T0035, T0044, T0072, T0075 | T0061, T0058, T0047, T0053, T0056, T0048 |
| GLM-5.3 | 2024-08 | poor to fair | T0080, T0057, T0035, T0056, T0072, T0075, T0048 | T0029, T0061, T0058, T0047, T0001, T0074, T0053, T0044 |
| GLM-5.3 | 2024-09 | fair to poor | T0061, T0058, T0047, T0001, T0074, T0080, T0035, T0056, T0072, T0075, T0048 | T0029, T0053, T0057, T0044 |

The targets of the table above by id, listed as in table 2a.

## 4. What the reports say

The 21 reports describe the state as a whole, which they call the State. The one place they name is Norfolk, in the 19th weekly report of 2024, for the week ending 2024-07-14.

### 4a. Every sentence that holds the word drought

| released | report | week ending | sentences |
|---|---|---|---|
| 2024-05 | the 9th weekly report of 2024 | 2024-05-05 | There are abnormally dry drought conditions in the State. |
| 2024-05 | the 10th weekly report of 2024 | 2024-05-12 | There are abnormally dry and moderate drought conditions in the State. |
| 2024-05 | the 11th weekly report of 2024 | 2024-05-19 | There are abnormally dry drought conditions in the State. |
| 2024-05 | the 12th weekly report of 2024 | 2024-05-26 | no sentence holds the word |
| 2024-06 | the 13th weekly report of 2024 | 2024-06-02 | There are abnormally dry drought conditions in the State. |
| 2024-06 | the 14th weekly report of 2024 | 2024-06-09 | There are abnormally dry drought conditions in the State. |
| 2024-06 | the 15th weekly report of 2024 | 2024-06-16 | There are abnormally dry drought conditions in the State. |
| 2024-06 | the 16th weekly report of 2024 | 2024-06-23 | There are abnormally dry and moderate drought conditions in the State. |
| 2024-07 | the 17th weekly report of 2024 | 2024-06-30 | There are abnormally dry to severe drought conditions in the State. |
| 2024-07 | the 18th weekly report of 2024 | 2024-07-07 | There are abnormally dry to severe drought conditions in the State. |
| 2024-07 | the 19th weekly report of 2024 | 2024-07-14 | High temperatures and dry conditions continue to impact crops and animals with drought stress. There are abnormally dry to severe drought conditions in the State. |
| 2024-07 | the 20th weekly report of 2024 | 2024-07-21 | Drought conditions continue to impact crop progress. There are abnormally dry to extreme drought conditions in the State. |
| 2024-07 | the 21st weekly report of 2024 | 2024-07-28 | There are abnormally dry to extreme drought conditions in the State. |
| 2024-08 | the 22nd weekly report of 2024 | 2024-08-04 | There are abnormally dry to extreme drought conditions in the State. |
| 2024-08 | the 23rd weekly report of 2024 | 2024-08-11 | There are abnormally dry to extreme drought conditions in the State. |
| 2024-08 | the 24th weekly report of 2024 | 2024-08-18 | There are abnormally dry to severe drought conditions in the State. |
| 2024-08 | the 25th weekly report of 2024 | 2024-08-25 | There are abnormally dry to severe drought conditions in the State. |
| 2024-09 | the 26th weekly report of 2024 | 2024-09-01 | There are abnormally dry to severe drought conditions in the State. |
| 2024-09 | the 27th weekly report of 2024 | 2024-09-08 | There are abnormally dry to severe drought conditions in the State. |
| 2024-09 | the 28th weekly report of 2024 | 2024-09-15 | There are abnormally dry to severe drought conditions in the State. |
| 2024-09 | the 29th weekly report of 2024 | 2024-09-22 | There are abnormally dry to extreme drought conditions in the State. |

Sentences of the Agricultural News of each weekly Virginia report that hold the word drought, copied word for word, in week order.

## 5. What covers each target's patch

| target | crop | grassland or pasture | forest | other |
|---|---|---|---|---|
| T0029 | 0.1 | 7.1 | 88.5 | 4.3 |
| T0061 | 0.0 | 7.9 | 86.4 | 5.7 |
| T0058 | 0.0 | 10.3 | 80.9 | 8.8 |
| T0047 | 0.0 | 11.6 | 80.0 | 8.4 |
| T0001 | 0.0 | 9.6 | 77.6 | 12.8 |
| T0074 | 0.0 | 17.8 | 75.8 | 6.3 |
| T0053 | 0.2 | 12.8 | 71.7 | 15.4 |
| T0080 | 0.0 | 28.0 | 59.1 | 12.9 |
| T0057 | 0.4 | 31.8 | 55.9 | 11.9 |
| T0035 | 1.7 | 33.3 | 54.9 | 10.2 |
| T0056 | 1.7 | 36.1 | 49.2 | 13.0 |
| T0044 | 1.8 | 52.0 | 40.8 | 5.4 |
| T0072 | 0.2 | 29.3 | 34.7 | 35.8 |
| T0075 | 0.9 | 50.4 | 33.3 | 15.4 |
| T0048 | 0.0 | 14.8 | 30.7 | 54.4 |

Percent of the 3,840 m patch of each target in each group of 2024 Cropland Data Layer classes. Crop is the agricultural classes of the CDL metadata, hay included. Grassland or pasture is class 176. Forest is Deciduous, Evergreen and Mixed Forest. Other is every remaining class. Targets are listed from the largest forest share to the smallest.

## 6. How the three models read the reports

### 6a. Words in the chains

| word | gpt-oss-120b | GLM-5.3 | DeepSeek-V4.1-Flash-thinking-low |
|---|---|---|---|
| poor | 5 | 5 | 5 |
| fair | 5 | 5 | 5 |
| good | 0 | 5 | 4 |
| excellent | 0 | 5 | 4 |
| yield | 4 | 5 | 5 |
| loss | 5 | 5 | 5 |
| losses | 0 | 2 | 1 |
| failure | 2 | 5 | 3 |
| stress | 4 | 5 | 2 |
| extent | 1 | 5 | 0 |
| drought | 5 | 5 | 5 |
| dry | 5 | 5 | 5 |
| rain | 2 | 4 | 1 |
| rains | 1 | 3 | 3 |
| hot | 1 | 4 | 1 |
| extreme | 4 | 5 | 5 |
| severe | 3 | 4 | 4 |
| corn | 2 | 4 | 2 |
| soybeans | 0 | 2 | 0 |
| wheat | 1 | 1 | 1 |
| barley | 1 | 1 | 1 |
| tobacco | 0 | 0 | 0 |
| cotton | 0 | 1 | 0 |
| peanuts | 2 | 3 | 0 |
| apples | 1 | 2 | 0 |
| hay | 3 | 4 | 2 |
| silage | 1 | 1 | 1 |
| pasture | 0 | 1 | 1 |
| pastures | 1 | 3 | 2 |
| forage | 2 | 2 | 1 |
| livestock | 0 | 2 | 1 |
| calves | 1 | 1 | 0 |
| animals | 0 | 1 | 0 |
| water | 0 | 1 | 0 |

Number of each model's five chains (one per month, 2024-05 to 2024-09) that hold the word as a whole word, case not counted.

### 6b. Words in the replies

| word | gpt-oss-120b | GLM-5.3 | DeepSeek-V4.1-Flash-thinking-low |
|---|---|---|---|
| poor | 1 | 5 | 0 |
| fair | 4 | 4 | 5 |
| good | 0 | 1 | 0 |
| excellent | 0 | 1 | 0 |
| yield | 5 | 5 | 5 |
| loss | 3 | 5 | 5 |
| losses | 0 | 3 | 1 |
| failure | 3 | 3 | 4 |
| stress | 5 | 4 | 1 |
| extent | 2 | 1 | 0 |
| drought | 5 | 5 | 5 |
| dry | 4 | 5 | 4 |
| rain | 1 | 1 | 1 |
| rains | 2 | 3 | 2 |
| hot | 1 | 3 | 1 |
| extreme | 3 | 5 | 2 |
| severe | 3 | 3 | 4 |
| corn | 1 | 3 | 2 |
| soybeans | 0 | 0 | 0 |
| wheat | 0 | 0 | 0 |
| barley | 0 | 0 | 0 |
| tobacco | 0 | 0 | 0 |
| cotton | 0 | 0 | 0 |
| peanuts | 1 | 2 | 0 |
| apples | 1 | 0 | 0 |
| hay | 1 | 2 | 1 |
| silage | 1 | 1 | 1 |
| pasture | 1 | 0 | 1 |
| pastures | 1 | 3 | 1 |
| forage | 1 | 1 | 1 |
| livestock | 1 | 1 | 1 |
| calves | 0 | 0 | 0 |
| animals | 0 | 1 | 0 |
| water | 2 | 1 | 1 |

Number of each model's five replies (one per month, 2024-05 to 2024-09) that hold the word as a whole word, case not counted.

### 6c. Length of the chains

| model | 2024-05 | 2024-06 | 2024-07 | 2024-08 | 2024-09 |
|---|---|---|---|---|---|
| gpt-oss-120b | 1,286 | 865 | 621 | 804 | 888 |
| GLM-5.3 | 3,227 | 2,256 | 2,749 | 4,708 | 8,416 |
| DeepSeek-V4.1-Flash-thinking-low | 1,716 | 839 | 849 | 567 | 671 |

Characters of each model's reasoning chain for each month.

### 6d. What each model used to decide

<!-- hand reading begin -->
All three models read the same facts and compare them with the same two definitions, fair as "Yield loss is a possibility, but the extent is unknown" and poor as a "heavy to extreme degree of loss". Where they part is the line between the two. The quotes below are from my reading of the 15 records in `reading.md`, where every quote was found by exact search.

July. GLM-5.3 takes the corn loss estimate of the 20th weekly report of 2024 as losses already happening and so beyond the possibility that defines fair ("The mention of "estimating corn crop losses" suggests actual losses, not just possibility."). DeepSeek reads the same sentence and the late July rains and keeps fair ("But not complete failure."). The chain and reply of gpt-oss-120b for July never mention the corn loss estimate, and it keeps fair because it finds "Not necessarily near total failure, but significant stress."

August. All three read fair. GLM-5.3 and DeepSeek weigh the corn chopped for silage against the rains, the greening pastures and the improved fields. GLM-5.3 moves from poor back to fair on these improvements ("But this is one crop; other crops (pastures, soybeans presumably) improved.").

September. gpt-oss-120b and GLM-5.3 read poor on the drought widening to extreme in the last report and on "Forage supplies remain tight." GLM-5.3 links the drought word to the definition word ("the word "extreme" appears in the poor definition"). DeepSeek reads fair and never weighs poor in its chain.

Subjects outside crops. Livestock, hauling water and forage enter the grounds of every poor class. GLM-5.3 lists "Farmers selling livestock due to conditions" and "Hauling water for animals" among its reasons for poor in July. Both poor classes of September rest in part on the tight forage supplies, which GLM-5.3 itself reads as "about hay/forage for livestock".

Statements beyond the reports. GLM-5.3 writes things the reports do not hold. In July it writes that drought "worsened to extreme in some areas" and that "The drought is described as causing heavy losses". In August and September it recalls USDA condition ratings that are not in the prompt, among them corn percentages for the week ending 2024-08-25, which I have not checked.

Week order and length. GLM-5.3 names the change over the month in all five chains, gpt-oss-120b in three and DeepSeek in two. GLM-5.3 writes the longest chains, and its September chain, the longest of all (table 6c), turns between fair and poor several times before it settles. The DeepSeek chains are short notes ("Need not overdo.").
<!-- hand reading end -->

## 7. What this means for the next run

<!-- hand next begin -->
Why a poor month agrees at some targets and not at others. A model gives one class for the whole state, so a poor month agrees at every target whose NDVI fell that month and disagrees at every target whose NDVI rose (tables 3b and 3c). The poor of September agrees at 11 of the 15 targets for both gpt-oss-120b and GLM-5.3, and the poor of July from GLM-5.3 at 9. Whether a month is read as poor at all turns on one or two sentences, the corn loss estimate in July and the tight forage supplies in September, and two of the three models read the same sentences differently.

When the correlations of 0.995 and 0.982 arise. At T0035 and T0075 the NDVI fell in July, rose in August and fell in September, the same down, up, down as the classes of GLM-5.3. August carries the largest share of both correlations, 0.536 at T0035 and 0.601 at T0075 (table 2b).

The pattern. August splits the targets by what covers the patch. The seven targets with the most forest all fell in August, and seven of the eight others rose (tables 2a and 5). The August reports say "Pastures are greening up" and "Fields have improved from the recent rains", and the patches with more grass and less forest are the ones whose NDVI rose with them. Under GLM-5.3, whose classes improve in August, the eight targets with the least forest all have a positive correlation, from 0.028 to 0.995, and the seven with the most forest range from −0.702 to 0.430. The fall in September agrees with most targets of every cover, and this check cannot tell a drought fall from the late season fall of NDVI.

For the next run, the held-out run with the NASS block. The reports describe the whole state, name no place in the six target counties, and are about crops that cover almost none of the target patches. What they can carry for our targets is the weather and how it reached vegetation, which here is mostly forest and grass, and in this season that showed in August at the targets with more grass. Since the three models read the same reports into different classes in two of the five months, the NASS block carries the report text, not one model's class. Which weeks of reports go with the held-out months 2024-07 to 2024-09 is a choice for the plan of that run.
<!-- hand next end -->
