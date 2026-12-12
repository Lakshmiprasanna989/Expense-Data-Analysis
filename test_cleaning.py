"""Boundary and normal-case tests. Run: python -m unittest -v"""
import unittest
import pandas as pd
from main import clean_expenses, category_summary


class ExpenseCleaningTests(unittest.TestCase):
    def setUp(self):
        self.sample = pd.DataFrame([
            ["A1", "2026-01-01", " Food ", 100, "valid"],
            ["A2", "2026-01-02", None, None, "missing category and amount"],
            ["A2", "2026-01-02", None, None, "duplicate transaction ID"],
            ["A3", "2026-01-03", "Travel", 0, "zero is allowed"],
        ], columns=["transaction_id", "date", "category", "amount", "description"])

    def test_normal_cleaning(self):
        result = clean_expenses(self.sample)
        self.assertEqual(len(result), 3)
        self.assertIn("Food", result["category"].tolist())
        self.assertIn("Other", result["category"].tolist())
        self.assertTrue((result["amount"] >= 0).all())

    def test_duplicate_id_removed(self):
        result = clean_expenses(self.sample)
        self.assertEqual(result["transaction_id"].tolist().count("A2"), 1)

    def test_missing_amount_filled(self):
        result = clean_expenses(self.sample)
        amount = result.loc[result["transaction_id"] == "A2", "amount"].iloc[0]
        self.assertEqual(float(amount), 50.0)

    def test_zero_amount_is_preserved(self):
        result = clean_expenses(self.sample)
        amount = result.loc[result["transaction_id"] == "A3", "amount"].iloc[0]
        self.assertEqual(float(amount), 0.0)

    def test_missing_required_column_raises_error(self):
        with self.assertRaises(ValueError):
            clean_expenses(pd.DataFrame({"transaction_id": ["A1"]}))

    def test_category_summary(self):
        result = clean_expenses(self.sample)
        summary = category_summary(result)
        self.assertIn("total_expense", summary.columns)
        self.assertEqual(round(summary["total_expense"].sum(), 2), 150.0)


if __name__ == "__main__":
    unittest.main()
