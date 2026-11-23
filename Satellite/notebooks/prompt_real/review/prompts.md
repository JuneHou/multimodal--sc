# Step 2 prompts for review

Every prompt is the step 1 prompt word for word with only these changes (Jun "the simulation prompt should ONLY ONLY ONLY CHANGE THREE THREE THREE agreed add in", 2026-11-09).

| step 1 words | step 2 words | change |
|---|---|---|
| `a vegetation index time series` | `a vegetation index (NDVI) time series` | NDVI |
| `periods 1 to 40` | `periods 2023-09 to 2024-09 (held-out: 2023-09 to 2024-06)` | dates |
| `There is a natural disaster.` | `There is a natural disaster, Hurricane Helene.` | Helene |
| `It hits the target at period 41.` | `It hits the target at 2024-09-27.` | dates |
| `table rows 1 to 40` | `table rows 2023-09 to 2024-09 (held-out: 2023-09 to 2024-06)` | dates |
| `for each period from 41 to 60` | `for each period from 2024-10 to 2025-09 (held-out: 2024-07 to 2024-09)` | dates |
| `counterfactual: 41 <value>, 42 <value>, ..., 60 <value>` | `counterfactual: 2024-10 <value>, 2024-11 <value>, ..., 2025-09 <value> (held-out: 2024-07 <value>, 2024-08 <value>, ..., 2024-09 <value>)` | dates |
| `We also have 29 control sites` | `We also have <k> control sites, k the target's available donors` | the data |

No prompt holds code or names a method. Target T0061 has no value for 2024-01, so that row is left out of its target table (Jun "skip that time of this site", 2026-11-09).

## disaster_without_donors_T0001

```
This is a vegetation index (NDVI) time series of a target site, periods 2023-09 to 2024-09.
There is a natural disaster, Hurricane Helene. It hits the target at 2024-09-27.
We want to know the counterfactual state of the target and how large the impact of the disaster is.

period,target
2023-09,0.884
2023-10,0.851
2023-11,0.592
2023-12,0.581
2024-01,0.568
2024-02,0.526
2024-03,0.542
2024-04,0.663
2024-05,0.902
2024-06,0.904
2024-07,0.892
2024-08,0.882
2024-09,0.875

Generate the counterfactual state of the target for each period from 2024-10 to 2025-09, that is, the vegetation index the target would have if the disaster had not happened.
End your reply with this line:
counterfactual: 2024-10 <value>, 2024-11 <value>, ..., 2025-09 <value>
```

## disaster_with_donors_T0001

```
This is a vegetation index (NDVI) time series of a target site, periods 2023-09 to 2024-09.
There is a natural disaster, Hurricane Helene. It hits the target at 2024-09-27.
We want to know the counterfactual state of the target and how large the impact of the disaster is.
We also have 6 control sites as donors, which have no natural disaster.

Target:
period,target
2023-09,0.884
2023-10,0.851
2023-11,0.592
2023-12,0.581
2024-01,0.568
2024-02,0.526
2024-03,0.542
2024-04,0.663
2024-05,0.902
2024-06,0.904
2024-07,0.892
2024-08,0.882
2024-09,0.875

Donors:
period,donor_01,donor_02,donor_03,donor_04,donor_05,donor_06
2023-09,0.821,0.399,0.435,0.344,0.151,0.513
2023-10,0.792,0.502,0.398,0.336,0.146,0.507
2023-11,0.563,0.508,0.297,0.395,0.127,0.404
2023-12,0.514,0.516,0.280,0.522,0.116,0.350
2024-01,0.511,0.502,0.285,0.514,0.117,0.241
2024-02,0.498,0.524,0.231,0.512,0.114,0.274
2024-03,0.504,0.613,0.219,0.608,0.114,0.291
2024-04,0.666,0.647,0.232,0.704,0.117,0.336
2024-05,0.862,0.601,0.406,0.664,0.129,0.498
2024-06,0.863,0.600,0.534,0.396,0.130,0.696
2024-07,0.845,0.575,0.545,0.429,0.134,0.725
2024-08,0.831,0.573,0.427,0.397,0.150,0.716
2024-09,0.824,0.544,0.379,0.331,0.149,0.588
2024-10,0.701,0.432,0.313,0.285,0.145,0.409
2024-11,0.556,0.407,0.266,0.368,0.137,0.332
2024-12,0.502,0.390,0.268,0.349,0.117,0.321
2025-01,0.481,0.416,0.236,0.370,0.109,0.298
2025-02,0.474,0.401,0.226,0.375,0.112,0.273
2025-03,0.466,0.455,0.209,0.465,0.116,0.256
2025-04,0.586,0.554,0.224,0.608,0.117,0.306
2025-05,0.863,0.594,0.265,0.735,0.126,0.451
2025-06,0.865,0.627,0.449,0.475,0.126,0.659
2025-07,0.861,0.632,0.555,0.644,0.143,0.679
2025-08,0.835,0.597,0.526,0.585,0.145,0.619
2025-09,0.808,0.580,0.410,0.411,0.144,0.540

Generate the counterfactual state of the target for each period from 2024-10 to 2025-09, that is, the vegetation index the target would have if the disaster had not happened.
End your reply with this line:
counterfactual: 2024-10 <value>, 2024-11 <value>, ..., 2025-09 <value>
```

## held_out_without_donors_T0001

```
This is a vegetation index (NDVI) time series of a target site, periods 2023-09 to 2024-06.
There is a natural disaster, Hurricane Helene. It hits the target at 2024-09-27.
We want to know the counterfactual state of the target and how large the impact of the disaster is.

period,target
2023-09,0.884
2023-10,0.851
2023-11,0.592
2023-12,0.581
2024-01,0.568
2024-02,0.526
2024-03,0.542
2024-04,0.663
2024-05,0.902
2024-06,0.904

Generate the counterfactual state of the target for each period from 2024-07 to 2024-09, that is, the vegetation index the target would have if the disaster had not happened.
End your reply with this line:
counterfactual: 2024-07 <value>, 2024-08 <value>, ..., 2024-09 <value>
```

## held_out_with_donors_T0001

```
This is a vegetation index (NDVI) time series of a target site, periods 2023-09 to 2024-06.
There is a natural disaster, Hurricane Helene. It hits the target at 2024-09-27.
We want to know the counterfactual state of the target and how large the impact of the disaster is.
We also have 7 control sites as donors, which have no natural disaster.

Target:
period,target
2023-09,0.884
2023-10,0.851
2023-11,0.592
2023-12,0.581
2024-01,0.568
2024-02,0.526
2024-03,0.542
2024-04,0.663
2024-05,0.902
2024-06,0.904

Donors:
period,donor_01,donor_02,donor_03,donor_04,donor_05,donor_06,donor_07
2023-09,0.821,0.399,0.279,0.435,0.344,0.151,0.513
2023-10,0.792,0.502,0.285,0.398,0.336,0.146,0.507
2023-11,0.563,0.508,0.234,0.297,0.395,0.127,0.404
2023-12,0.514,0.516,0.226,0.280,0.522,0.116,0.350
2024-01,0.511,0.502,0.207,0.285,0.514,0.117,0.241
2024-02,0.498,0.524,0.215,0.231,0.512,0.114,0.274
2024-03,0.504,0.613,0.209,0.219,0.608,0.114,0.291
2024-04,0.666,0.647,0.241,0.232,0.704,0.117,0.336
2024-05,0.862,0.601,0.336,0.406,0.664,0.129,0.498
2024-06,0.863,0.600,0.300,0.534,0.396,0.130,0.696
2024-07,0.845,0.575,0.255,0.545,0.429,0.134,0.725
2024-08,0.831,0.573,0.206,0.427,0.397,0.150,0.716
2024-09,0.824,0.544,0.202,0.379,0.331,0.149,0.588

Generate the counterfactual state of the target for each period from 2024-07 to 2024-09, that is, the vegetation index the target would have if the disaster had not happened.
End your reply with this line:
counterfactual: 2024-07 <value>, 2024-08 <value>, ..., 2024-09 <value>
```

## Every prompt

| prompt id | donors | characters | first table line | last table line |
|---|---|---|---|---|
| disaster_without_donors_T0001 | 0 | 747 | `2023-09,0.884` | `2024-09,0.875` |
| disaster_without_donors_T0029 | 0 | 747 | `2023-09,0.880` | `2024-09,0.890` |
| disaster_without_donors_T0035 | 0 | 747 | `2023-09,0.859` | `2024-09,0.849` |
| disaster_without_donors_T0044 | 0 | 747 | `2023-09,0.858` | `2024-09,0.811` |
| disaster_without_donors_T0047 | 0 | 747 | `2023-09,0.872` | `2024-09,0.860` |
| disaster_without_donors_T0048 | 0 | 747 | `2023-09,0.812` | `2024-09,0.808` |
| disaster_without_donors_T0053 | 0 | 747 | `2023-09,0.860` | `2024-09,0.875` |
| disaster_without_donors_T0056 | 0 | 747 | `2023-09,0.844` | `2024-09,0.836` |
| disaster_without_donors_T0057 | 0 | 747 | `2023-09,0.845` | `2024-09,0.860` |
| disaster_without_donors_T0058 | 0 | 747 | `2023-09,0.873` | `2024-09,0.855` |
| disaster_without_donors_T0061 | 0 | 733 | `2023-09,0.880` | `2024-09,0.886` |
| disaster_without_donors_T0072 | 0 | 747 | `2023-09,0.830` | `2024-09,0.797` |
| disaster_without_donors_T0074 | 0 | 747 | `2023-09,0.851` | `2024-09,0.864` |
| disaster_without_donors_T0075 | 0 | 747 | `2023-09,0.823` | `2024-09,0.765` |
| disaster_without_donors_T0080 | 0 | 747 | `2023-09,0.833` | `2024-09,0.838` |
| disaster_with_donors_T0001 | 6 | 1997 | `2023-09,0.884` | `2025-09,0.808,0.580,0.410,0.411,0.144,0.540` |
| disaster_with_donors_T0029 | 2 | 1361 | `2023-09,0.880` | `2025-09,0.821,0.821` |
| disaster_with_donors_T0035 | 6 | 2034 | `2023-09,0.859` | `2025-09,0.402,-0.752,0.319,0.470,0.140,0.784` |
| disaster_with_donors_T0044 | 5 | 1838 | `2023-09,0.858` | `2025-09,0.127,0.136,0.489,0.526,0.245` |
| disaster_with_donors_T0047 | 3 | 1520 | `2023-09,0.872` | `2025-09,0.770,0.291,0.184` |
| disaster_with_donors_T0048 | 6 | 1997 | `2023-09,0.812` | `2025-09,0.197,0.476,0.392,0.353,0.395,0.706` |
| disaster_with_donors_T0053 | 6 | 1997 | `2023-09,0.860` | `2025-09,0.203,0.209,0.864,0.536,0.335,0.841` |
| disaster_with_donors_T0056 | 3 | 1520 | `2023-09,0.844` | `2025-09,0.162,0.845,0.670` |
| disaster_with_donors_T0057 | 4 | 1679 | `2023-09,0.845` | `2025-09,0.692,0.292,0.222,0.453` |
| disaster_with_donors_T0058 | 4 | 1679 | `2023-09,0.873` | `2025-09,0.312,0.663,0.412,0.220` |
| disaster_with_donors_T0061 | 6 | 1983 | `2023-09,0.880` | `2025-09,0.707,0.329,0.566,0.284,0.169,0.126` |
| disaster_with_donors_T0072 | 5 | 1838 | `2023-09,0.830` | `2025-09,0.143,0.670,0.508,0.214,0.394` |
| disaster_with_donors_T0074 | 8 | 2315 | `2023-09,0.851` | `2025-09,0.843,0.316,0.597,0.139,0.289,0.474,0.451,0.565` |
| disaster_with_donors_T0075 | 4 | 1679 | `2023-09,0.823` | `2025-09,0.459,0.155,0.683,0.256` |
| disaster_with_donors_T0080 | 4 | 1679 | `2023-09,0.833` | `2025-09,0.812,0.817,0.739,0.692` |
| held_out_without_donors_T0001 | 0 | 705 | `2023-09,0.884` | `2024-06,0.904` |
| held_out_without_donors_T0029 | 0 | 705 | `2023-09,0.880` | `2024-06,0.901` |
| held_out_without_donors_T0035 | 0 | 705 | `2023-09,0.859` | `2024-06,0.869` |
| held_out_without_donors_T0044 | 0 | 705 | `2023-09,0.858` | `2024-06,0.848` |
| held_out_without_donors_T0047 | 0 | 705 | `2023-09,0.872` | `2024-06,0.895` |
| held_out_without_donors_T0048 | 0 | 705 | `2023-09,0.812` | `2024-06,0.753` |
| held_out_without_donors_T0053 | 0 | 705 | `2023-09,0.860` | `2024-06,0.871` |
| held_out_without_donors_T0056 | 0 | 705 | `2023-09,0.844` | `2024-06,0.797` |
| held_out_without_donors_T0057 | 0 | 705 | `2023-09,0.845` | `2024-06,0.858` |
| held_out_without_donors_T0058 | 0 | 705 | `2023-09,0.873` | `2024-06,0.899` |
| held_out_without_donors_T0061 | 0 | 691 | `2023-09,0.880` | `2024-06,0.905` |
| held_out_without_donors_T0072 | 0 | 705 | `2023-09,0.830` | `2024-06,0.798` |
| held_out_without_donors_T0074 | 0 | 705 | `2023-09,0.851` | `2024-06,0.887` |
| held_out_without_donors_T0075 | 0 | 705 | `2023-09,0.823` | `2024-06,0.832` |
| held_out_without_donors_T0080 | 0 | 705 | `2023-09,0.833` | `2024-06,0.866` |
| held_out_with_donors_T0001 | 7 | 1514 | `2023-09,0.884` | `2024-09,0.824,0.544,0.202,0.379,0.331,0.149,0.588` |
| held_out_with_donors_T0029 | 3 | 1166 | `2023-09,0.880` | `2024-09,0.817,0.821,0.436` |
| held_out_with_donors_T0035 | 7 | 1533 | `2023-09,0.859` | `2024-09,0.397,-0.428,0.263,0.539,0.803,0.147,0.797` |
| held_out_with_donors_T0044 | 6 | 1427 | `2023-09,0.858` | `2024-09,0.161,0.134,0.285,0.406,0.802,0.260` |
| held_out_with_donors_T0047 | 4 | 1253 | `2023-09,0.872` | `2024-09,0.819,0.340,0.221,0.422` |
| held_out_with_donors_T0048 | 7 | 1514 | `2023-09,0.812` | `2024-09,0.190,0.305,0.521,0.245,0.195,0.407,0.762` |
| held_out_with_donors_T0053 | 6 | 1427 | `2023-09,0.860` | `2024-09,0.224,0.241,0.866,0.590,0.301,0.844` |
| held_out_with_donors_T0056 | 3 | 1166 | `2023-09,0.844` | `2024-09,0.156,0.858,0.667` |
| held_out_with_donors_T0057 | 5 | 1340 | `2023-09,0.845` | `2024-09,0.170,0.667,0.244,0.242,0.440` |
| held_out_with_donors_T0058 | 6 | 1427 | `2023-09,0.873` | `2024-09,0.881,0.366,0.733,0.459,0.422,0.220` |
| held_out_with_donors_T0061 | 6 | 1413 | `2023-09,0.880` | `2024-09,0.711,0.265,0.360,0.364,0.182,0.129` |
| held_out_with_donors_T0072 | 6 | 1427 | `2023-09,0.830` | `2024-09,0.156,0.285,0.667,0.688,0.249,0.692` |
| held_out_with_donors_T0074 | 8 | 1601 | `2023-09,0.851` | `2024-09,0.842,0.234,0.469,0.157,0.298,0.451,0.282,0.607` |
| held_out_with_donors_T0075 | 5 | 1340 | `2023-09,0.823` | `2024-09,0.462,0.163,0.739,0.711,0.222` |
| held_out_with_donors_T0080 | 4 | 1253 | `2023-09,0.833` | `2024-09,0.814,0.820,0.576,0.740` |
