import unittest
from pathlib import Path
from src.verify_release import verify
import json

class ReleaseTests(unittest.TestCase):
    def test_archived_evidence(self):
        self.assertGreater(verify(), 20)
    def test_review_notebook_does_not_fit(self):
        path = Path(__file__).resolve().parents[1]/"notebooks/Review_Preserved_Research.ipynb"
        nb=json.loads(path.read_text())
        for cell in nb["cells"]:
            if cell["cell_type"]=="code":
                s="".join(cell["source"])
                for command in (".fit(", ".predict(", ".predict_proba(", "joblib.load("):
                    self.assertNotIn(command,s)
if __name__=="__main__":
    unittest.main()
