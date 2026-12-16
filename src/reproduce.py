"""Independent optional locked-configuration run; never alters the preserved evidence."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-run", action="store_true", help="Explicitly authorize new model fits and one new internal holdout evaluation per scenario")
    parser.add_argument("--local-csv", type=Path, help="Optional original semicolon-separated UCI student-por.csv")
    parser.add_argument("--out", type=Path, help="New directory below repository runs/ (must not exist)")
    parser.add_argument("--training-cv", action="store_true", help="Optional training-only five-fold comparison of the locked final pipelines")
    args = parser.parse_args()
    if not args.fresh_run:
        parser.error("This command fits new models; pass --fresh-run explicitly. For no-fit verification use python -m src.verify_release.")
    if args.out is None:
        parser.error("--out is required")
    dest = args.out.resolve()
    runs = (ROOT / "runs").resolve()
    if runs not in dest.parents or dest.exists():
        parser.error("Choose a new subdirectory inside runs/, never reports/ or models/.")
    import numpy as np
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
        fbeta_score, balanced_accuracy_score, confusion_matrix, roc_auc_score, average_precision_score)
    from sklearn.model_selection import StratifiedKFold, cross_validate
    from .data import load_data, split_scenarios
    from .modeling import make_final_pipeline
    manifest = json.loads((ROOT / "models/Final_Model_Lock_Manifest.json").read_text())
    data = split_scenarios(load_data(args.local_csv), manifest)
    dest.mkdir(parents=True)
    rows, cv_rows = [], []
    for name, (Xtrain, Xtest, ytrain, ytest) in data.items():
        pipeline = make_final_pipeline(name, Xtrain)
        if args.training_cv:
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scores = cross_validate(pipeline, Xtrain, ytrain, cv=cv, n_jobs=1,
                scoring=["roc_auc", "recall", "precision", "f1", "balanced_accuracy", "average_precision"])
            cv_rows.append({"Scenario": name, **{k: float(np.mean(v)) for k, v in scores.items() if k.startswith("test_")}})
        pipeline.fit(Xtrain, ytrain)
        pos = list(pipeline.classes_).index(1)
        probabilities = pipeline.predict_proba(Xtest)[:, pos]
        threshold = manifest["models"][name]["threshold"]
        predictions = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = map(int, confusion_matrix(ytest, predictions, labels=[0,1]).ravel())
        rows.append({"Scenario":name,"Threshold":threshold,"Holdout Records":len(ytest),
            "Accuracy":accuracy_score(ytest,predictions),"Precision":precision_score(ytest,predictions,zero_division=0),
            "Recall":recall_score(ytest,predictions,zero_division=0),"Specificity":tn/(tn+fp),
            "Negative Predictive Value":tn/(tn+fn) if tn+fn else 0,"F1":f1_score(ytest,predictions,zero_division=0),
            "F2":fbeta_score(ytest,predictions,beta=2,zero_division=0),"Balanced Accuracy":balanced_accuracy_score(ytest,predictions),
            "ROC-AUC":roc_auc_score(ytest,probabilities),"Average Precision":average_precision_score(ytest,probabilities),
            "True Positives":tp,"False Positives":fp,"True Negatives":tn,"False Negatives":fn,"Flagged Students":tp+fp})
    def save(filename, data):
        if data:
            with (dest/filename).open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    save("new_holdout_metrics.csv",rows)
    save("new_training_cv.csv",cv_rows)
    (dest/"RUN_NOTE.txt").write_text("Independent reproduction attempt, not original results. No original evidence was overwritten. This is educational research, not a clinical validation. Compare with preserved tables and report any differences.\n")
    print(f"Independent results saved to {dest}. Original evidence unchanged.")
if __name__ == "__main__":
    main()
