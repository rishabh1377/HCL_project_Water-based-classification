"""Unit, integration and system tests for the water-quality classifier.

Run from the project root:  python -m unittest discover -s tests -v
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import water_quality_classifier as wq  # noqa: E402


def rule_label(ph, turbidity, tds):
    """Reference implementation of the report's classification rules (Sec. 3.2)."""
    if ph < 6.5 or ph > 8.5 or turbidity > 5 or tds > 2000:
        return "Poor"
    if turbidity <= 1 and tds <= 500:
        return "Good"
    return "Moderate"


class TestDatasetGeneration(unittest.TestCase):
    """Unit tests for generate_synthetic_dataset()."""

    @classmethod
    def setUpClass(cls):
        cls.df = wq.generate_synthetic_dataset(samples_per_class=400)

    def test_01_total_records(self):
        self.assertEqual(len(self.df), 1200)

    def test_02_columns(self):
        self.assertEqual(list(self.df.columns), wq.FEATURES + ["Water_Quality_Class"])

    def test_03_class_balance(self):
        counts = self.df["Water_Quality_Class"].value_counts().to_dict()
        self.assertEqual(counts, {"Good": 400, "Moderate": 400, "Poor": 400})

    def test_04_no_missing_values(self):
        self.assertEqual(int(self.df.isna().sum().sum()), 0)

    def test_05_reproducible(self):
        again = wq.generate_synthetic_dataset(samples_per_class=400)
        pd.testing.assert_frame_equal(self.df, again)

    def test_06_labels_follow_rules(self):
        wrong = [
            i for i, r in self.df.iterrows()
            if rule_label(r["pH"], r["Turbidity_NTU"], r["TDS_mg_L"]) != r["Water_Quality_Class"]
        ]
        self.assertEqual(wrong, [], f"{len(wrong)} rows disagree with the rules")

    def test_07_value_ranges(self):
        self.assertTrue(self.df["pH"].between(5.0, 10.0).all())
        self.assertTrue(self.df["Turbidity_NTU"].between(0.1, 30.0).all())
        self.assertTrue(self.df["TDS_mg_L"].between(100, 3000).all())
        self.assertTrue(self.df["Temperature_C"].between(18, 34).all())


class TestRuleFunction(unittest.TestCase):
    """Boundary checks of the reference classification rules."""

    def test_good_boundary(self):
        self.assertEqual(rule_label(6.5, 1.0, 500), "Good")

    def test_moderate_turbidity(self):
        self.assertEqual(rule_label(7.0, 1.5, 300), "Moderate")

    def test_moderate_tds(self):
        self.assertEqual(rule_label(7.0, 0.5, 1200), "Moderate")

    def test_poor_ph_low(self):
        self.assertEqual(rule_label(6.0, 0.5, 300), "Poor")

    def test_poor_ph_high(self):
        self.assertEqual(rule_label(9.0, 0.5, 300), "Poor")

    def test_poor_turbidity(self):
        self.assertEqual(rule_label(7.0, 5.5, 300), "Poor")

    def test_poor_tds(self):
        self.assertEqual(rule_label(7.0, 0.5, 2500), "Poor")


class TestEndToEnd(unittest.TestCase):
    """System tests: run the whole program and inspect its outputs."""

    @classmethod
    def setUpClass(cls):
        cls.proc = subprocess.run(
            [sys.executable, str(ROOT / "water_quality_classifier.py")],
            capture_output=True, text=True, cwd=ROOT,
        )
        cls.out = ROOT / "outputs"

    def test_01_program_exits_cleanly(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)

    def test_02_expected_files_created(self):
        files = [
            ROOT / "data" / "water_quality_simulated_dataset.csv",
            self.out / "water_quality_random_forest.joblib",
            self.out / "classification_report.txt",
            self.out / "confusion_matrix.csv",
            self.out / "test_set_predictions.csv",
            self.out / "sample_input_predictions.csv",
            self.out / "feature_importance.csv",
            self.out / "metrics.json",
        ]
        for f in files:
            self.assertTrue(f.exists(), f"missing {f}")

    def test_03_split_sizes(self):
        m = json.loads((self.out / "metrics.json").read_text())
        self.assertEqual((m["training_records"], m["testing_records"]), (900, 300))

    def test_04_accuracy_at_least_95_percent(self):
        m = json.loads((self.out / "metrics.json").read_text())
        self.assertGreaterEqual(m["test_accuracy"], 0.95)

    def test_05_confusion_matrix_sums_to_300(self):
        cm = pd.read_csv(self.out / "confusion_matrix.csv", index_col=0)
        self.assertEqual(int(cm.values.sum()), 300)

    def test_06_saved_model_reloads_and_predicts(self):
        model = joblib.load(self.out / "water_quality_random_forest.joblib")
        row = pd.DataFrame([{"pH": 7.2, "Turbidity_NTU": 0.6, "TDS_mg_L": 320, "Temperature_C": 25.0}])
        self.assertEqual(model.predict(row)[0], "Good")


class TestSamplePredictions(unittest.TestCase):
    """Functional test cases TC1-TC5 from the report (Sec. 7.1)."""

    @classmethod
    def setUpClass(cls):
        cls.model = joblib.load(ROOT / "outputs" / "water_quality_random_forest.joblib")

    def _predict(self, ph, turb, tds, temp):
        row = pd.DataFrame([{"pH": ph, "Turbidity_NTU": turb, "TDS_mg_L": tds, "Temperature_C": temp}])
        return self.model.predict(row)[0]

    def test_tc1_good(self):
        self.assertEqual(self._predict(7.2, 0.6, 320, 25.0), "Good")

    def test_tc2_moderate(self):
        self.assertEqual(self._predict(7.4, 3.2, 850, 27.0), "Moderate")

    def test_tc3_poor_low_ph(self):
        self.assertEqual(self._predict(5.8, 0.8, 280, 23.0), "Poor")

    def test_tc4_poor_turbidity(self):
        self.assertEqual(self._predict(7.1, 8.5, 600, 29.0), "Poor")

    def test_tc5_poor_tds(self):
        self.assertEqual(self._predict(8.0, 0.9, 2300, 30.0), "Poor")


if __name__ == "__main__":
    unittest.main(verbosity=2)
