# Preserved fitted model packages — research only

The two joblib files are the original Phase 5 verified estimator packages, not newly trained models. Each contains a dictionary with a fitted `pipeline`, ordered `features` and `threshold` among other metadata. The configuration manifest records the original fingerprints and the configuration selected before reserved holdout evaluation.

- Model A: balanced logistic regression, 30 contextual predictors, threshold 0.45.
- Model B: custom balanced XGBoost, 37 grade-informed predictors, threshold 0.50.

**Security:** Joblib/pickle deserialization may execute code. Do not load untrusted or modified artifacts. Use the original package hashes and the recorded compatible software versions; the custom class source is in `../src/BalancedXGBClassifier.py`. These historical packages were pickled with the class defined in the notebook's `__main__` namespace. If an authorized researcher loads the original trusted package in a new process, the original class definition may need to be available in that same namespace. Do not pass the dictionary to `check_is_fitted`; the estimator is the package's `pipeline` member.

The no-fit verification command validates file checksums and stored aggregate confusion matrices without deserialization. The original recovery report verified fitted pipelines, learned parameters and fingerprints. The release packaging does not repeat that evaluation.

No clinical inference service or real-world use is authorized. See the final manuscript and governance decision.
