## Step 5 let the programs choose the ten donors from all of the collaborator's controls

The collaborator's design draws the donors of each treated site at random from across the contiguous United States, 791 control sites in all. In the second adoption the program's columns choose the donors, and the collaborator's SCM call stays unchanged.

- The candidates of a target are the controls with NDVI in every month of the target's grid, 495 to 704 per target, the rule the collaborator's script applies to its own donors.
- A program runs on the target and every candidate of its case. The prompt still shows ten example rows.
- Each numeric column the program returns is scaled by the candidates' standard deviation over the fit months. A candidate's distance to the target is the root mean squared scaled difference over all columns and fit months, and the ten closest candidates become the donors.

```latex
d_c = \sqrt{\frac{1}{KM}\sum_{k=1}^{K}\sum_{m=1}^{M}\left(\frac{x_{c,k,m} - x_{\text{target},k,m}}{s_k}\right)^{2}}
```

- SCM is then fitted on the target and those ten donors with the program's columns, and the search score is the one of Step 3.
- With NDVI as the only column, this rule takes the ten controls of lowest NDVI RMSE to the target. That gives the row donors chosen by NDVI in the tables below.
- Four searches ran with the same models and search scores. Search b with DeepSeek stopped after 15 programs when the server went down, and its three best programs come from those 15.

## Step 6 averaged the three best programs of each search

1. From each search, the three programs with the best search score are taken, the starting program among the candidates, as LLM-FE's evaluation notebook takes them.
2. For July to September 2024 each program rewrites the months before July 2024, SCM is fitted on its columns and predicts those three months. For the effect after Helene the fit uses the collaborator's own window, the months before October 2024.
3. With donor choice, each program chooses its own ten donors in each window.
4. The three predictions are averaged per target and month, as LLM-FE averages them. A program that fails on the longer table would be left out, as LLM-FE's evaluation leaves it out, and none failed.
5. Each chosen program gives its recorded search score again when replayed outside the search.

## Step 4 ran four searches with the collaborator's donors, and 40 of their 84 programs got a score

- Of the programs without a score, 20 gave the collaborator's fit no finite prediction, 14 stopped with "incorrect number of dimensions", and 10 failed in their own code.
- In search a the best score fell from 0.390 to 0.313 with gpt-oss-120b and 0.318 with DeepSeek, and in search b from 0.668 to 0.581 and 0.590.
- Each search wrote 21 programs.
