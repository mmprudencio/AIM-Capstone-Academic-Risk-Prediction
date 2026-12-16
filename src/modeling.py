"""Frozen final-pipeline definitions. Instantiate only for explicitly authorized new research."""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from .BalancedXGBClassifier import BalancedXGBClassifier

def make_final_pipeline(name, X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    if name == "Model A":
        model = LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced", random_state=42)
        numeric_transform = StandardScaler()
        threshold_sparse = 0.3
    elif name == "Model B":
        model = BalancedXGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.05,
            min_child_weight=1, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            objective="binary:logistic", eval_metric="logloss", random_state=42,
            n_jobs=1, verbosity=0, enable_categorical=True)
        numeric_transform = "passthrough"
        threshold_sparse = 0
    else:
        raise ValueError(f"Unknown scenario: {name}")
    prep = ColumnTransformer([
        ("numerical", numeric_transform, numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)
    ], sparse_threshold=threshold_sparse)
    return Pipeline([("preprocessor", prep), ("classifier", model)])
