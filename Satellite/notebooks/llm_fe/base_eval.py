"""XGBoost without new features on LLM-FE's crab splits (plan of 2026-11-17, departure 6, Jun "a").

Follows cell 2 of LLMFE/evaluation.ipynb line for line, with the feature program replaced by the table as it is:
the same data loading and string encoding, KFold(5, shuffle=True, random_state=42), make_datasets_numeric from
caafe, torch tensors with nan_to_num, XGBRegressor(random_state=42), and minus the RMSE averaged over the five
test folds with its sample standard deviation. Cell 1's imports run first, as in the notebook.

    cd notebooks/llm_fe/LLMFE && /data/wang/junh/envs/llmfe/bin/python ../base_eval.py
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())                   # LLMFE/, where the notebook's own modules (utils, ...) live
nb = json.load(open("evaluation.ipynb"))
exec("".join(nb["cells"][0]["source"]))          # cell 1, the notebook's imports, unchanged
import statistics                                 # noqa: E402  (cell 2's own imports used below)
import torch                                      # noqa: E402

label_encoder = preprocessing.LabelEncoder()      # noqa: F821
seed = 42
for problem_name in ["crab"]:
    is_regression = problem_name in ["forest-fires", "housing", "insurance", "bike", "wine", "crab"]
    df = pd.read_csv(f"./data/{problem_name}.csv")                                    # noqa: F821
    target_attr = df.columns[-1]
    X = df.convert_dtypes()
    y = df[target_attr].to_numpy()
    X = X.drop(target_attr, axis=1)
    for col in X.columns:
        if X[col].dtype == "string":
            X[col] = label_encoder.fit_transform(X[col])
    skf = KFold(n_splits=5, shuffle=True, random_state=seed)                           # noqa: F821
    scores = []
    for train_idx, test_idx in skf.split(X, y):
        label_encoder = preprocessing.LabelEncoder()                                   # noqa: F821
        X_train_fold, X_test_fold = X.iloc[train_idx], X.iloc[test_idx]
        y_train_fold, y_test_fold = y[train_idx], y[test_idx]
        df_train_modified = X_train_fold.copy()   # no feature program: the table as it is
        df_test_modified = X_test_fold.copy()
        df_train_new, df_test_new = make_datasets_numeric(df_train_modified, df_test_modified, target_attr)  # noqa: F821
        X_train = torch.tensor(df_train_new.to_numpy())
        X_test = torch.tensor(df_test_new.to_numpy())
        model = xgb.XGBRegressor(random_state=42)                                       # noqa: F821
        model.fit(torch.nan_to_num(X_train), y_train_fold)
        pred = np.mean(np.stack([model.predict(torch.nan_to_num(X_test))], axis=0), axis=0)   # noqa: F821
        score = -mean_squared_error(y_test_fold, pred, squared=False)                  # noqa: F821
        scores.append(score)
        print(f"split {len(scores)}: {score:.4f}")
    print(f"{problem_name} base : {sum(scores) / len(scores):.3f} +- {statistics.stdev(scores):.3f}")
