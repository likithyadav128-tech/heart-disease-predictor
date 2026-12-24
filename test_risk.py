import unittest
import pandas as pd

from engine import FIELDS, MODELS, predict, extract_clinical_fields


class RiskTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame([
            [54, "F", "NAP", 130, 200, 0, "Normal", 140, "N", 0, "Up"],
            [65, "M", "ASY", 160, 290, 1, "LVH", 105, "Y", 3, "Flat"]
        ], columns=FIELDS)

    def test_both_classes(self):
        for model in MODELS:
            with self.subTest(model=model):
                results = predict(self.df, model)
                self.assertEqual([x["high"] for x in results], [False, True])
                self.assertTrue(all(0 <= x["score"] <= 100 for x in results))

    def test_missing(self):
        with self.assertRaises(ValueError):
            predict(self.df.drop(columns="Age"), "Voting Ensemble")

    def test_invalid(self):
        self.df.loc[0, "Sex"] = "unknown"
        with self.assertRaises(ValueError):
            predict(self.df, "KNN")

    def test_report(self):
        fields = extract_clinical_fields("Age: 54\nSex: Female\nResting ECG: abnormal")
        self.assertEqual(fields["Sex"][0], "F")
        self.assertIsNone(fields["RestingECG"][0])


if __name__ == "__main__":
    unittest.main()
