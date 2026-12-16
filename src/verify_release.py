"""Read-only checks of the archived evidence. Requires only standard-library Python."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def verify(root=ROOT):
    hashes = json.loads((root/"models/SHA256SUMS.json").read_text())
    for name, expected in hashes.items():
        p = root/name
        assert p.is_file(), f"Missing: {name}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == expected, f"Digest mismatch: {name}"
    manifest = json.loads((root/"models/Final_Model_Lock_Manifest.json").read_text())
    assert manifest["training_records"] == 519 and manifest["reserved_holdout_records"] == 130
    assert manifest["holdout_evaluations_at_lock"] == 0
    assert len(manifest["models"]["Model A"]["features"]) == 30
    assert len(manifest["models"]["Model B"]["features"]) == 37
    assert not {"G1","G2","G3","low_performance","grade_change"}.intersection(manifest["models"]["Model A"]["features"])
    assert not {"G3","low_performance"}.intersection(manifest["models"]["Model B"]["features"])
    with (root/"reports/results/Table_Final_Holdout_Performance.csv").open(newline="") as f:
        rows = {row["Scenario"]:row for row in csv.DictReader(f)}
    for name, expected in {"Model A":(.45,14,27,83,6,.79),"Model B":(.50,17,12,98,3,.9481818181818181)}.items():
        threshold,tp,fp,tn,fn,auc = expected
        row = rows[name]
        assert manifest["models"][name]["threshold"] == threshold == float(row["Threshold"])
        assert [int(row[key]) for key in ("True Positives","False Positives","True Negatives","False Negatives")] == [tp,fp,tn,fn]
        assert tp+fp+tn+fn==130 and tp+fn==20
        assert int(row["Flagged Students"])==tp+fp
        for key,value in {"Accuracy":(tp+tn)/130,"Recall":tp/(tp+fn),"Precision":tp/(tp+fp),"Specificity":tn/(tn+fp),"F1":2*tp/(2*tp+fp+fn),"ROC-AUC":auc}.items():
            assert math.isclose(float(row[key]),value,abs_tol=1e-10), f"{name}: {key}"
    return len(hashes)

if __name__ == "__main__":
    count=verify()
    print(f"PASS: {count} SHA-256 checks; frozen feature order/counts, thresholds, holdout counts and aggregate metric consistency verified.")
    print("New model fits: 0 | New holdout predictions: 0 | New holdout evaluations: 0 | Threshold changes: 0")
