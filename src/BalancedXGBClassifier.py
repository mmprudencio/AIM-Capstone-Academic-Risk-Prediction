from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

class BalancedXGBClassifier(XGBClassifier):
    def fit(self, X, y, **kwargs):
        sample_weights = compute_sample_weight(
            class_weight="balanced", y=y
        )
        return super().fit(
            X, y,
            sample_weight=sample_weights,
            **kwargs
        )
