import unittest

import pandas as pd
import numpy as np

from ml.evaluate import chronological_date_folds, time_based_split
from ml.save_metrics import baseline_predictions


class BaselinePredictionTests(unittest.TestCase):
    def test_uses_training_combination_mean_and_store_fallback(self):
        train = pd.DataFrame(
            {
                "Store": [1, 1, 1, 2, 2],
                "DayOfWeek": [1, 1, 2, 1, 1],
                "Promo": [0, 0, 1, 1, 1],
                "Sales": [100.0, 200.0, 300.0, 400.0, 600.0],
            }
        )
        test = pd.DataFrame(
            {
                "Store": [1, 1, 2],
                "DayOfWeek": [1, 3, 2],
                "Promo": [0, 0, 0],
            }
        )

        predictions = baseline_predictions(train, test)

        np.testing.assert_allclose(predictions, [150.0, 200.0, 500.0])

    def test_falls_back_to_store_training_mean_for_missing_combination(self):
        train = pd.DataFrame(
            {
                "Store": [7, 7, 9],
                "DayOfWeek": [1, 2, 1],
                "Promo": [0, 0, 1],
                "Sales": [100.0, 300.0, 500.0],
            }
        )
        test = pd.DataFrame(
            {"Store": [7, 9], "DayOfWeek": [3, 3], "Promo": [1, 0]}
        )

        predictions = baseline_predictions(train, test)

        np.testing.assert_allclose(predictions, [200.0, 500.0])


class TimeBasedSplitTests(unittest.TestCase):
    def test_split_reserves_six_weeks_for_validation_and_test(self):
        data = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=180)})

        train, validation, test = time_based_split(data)

        self.assertEqual(len(validation), 42)
        self.assertEqual(len(test), 42)
        self.assertLess(train["Date"].max(), validation["Date"].min())
        self.assertLess(validation["Date"].max(), test["Date"].min())
        self.assertEqual(train["Date"].max(), pd.Timestamp("2025-04-06"))
        self.assertEqual(validation["Date"].min(), pd.Timestamp("2025-04-07"))
        self.assertEqual(test["Date"].min(), pd.Timestamp("2025-05-19"))

    def test_split_keeps_all_rows_for_a_date_together(self):
        dates = pd.date_range("2025-01-01", periods=180)
        data = pd.DataFrame(
            {
                "Date": list(dates) * 2,
                "Store": [1] * len(dates) + [2] * len(dates),
            }
        )

        train, validation, test = time_based_split(data)

        for partition in (train, validation, test):
            rows_per_date = partition.groupby("Date")["Store"].nunique()
            self.assertTrue(rows_per_date.eq(2).all())

    def test_chronological_folds_use_expanding_six_week_date_windows(self):
        calendar = pd.date_range("2025-01-01", periods=210)
        dates = pd.Series(list(calendar) * 2)
        folds = list(chronological_date_folds(dates, n_splits=3))

        self.assertEqual(len(folds), 3)
        expected_validation_periods = [
            (pd.Timestamp("2025-03-26"), pd.Timestamp("2025-05-06")),
            (pd.Timestamp("2025-05-07"), pd.Timestamp("2025-06-17")),
            (pd.Timestamp("2025-06-18"), pd.Timestamp("2025-07-29")),
        ]
        previous_train_size = 0
        for (train_indices, validation_indices), (expected_start, expected_end) in zip(
            folds, expected_validation_periods
        ):
            train_dates = dates.iloc[train_indices]
            validation_dates = dates.iloc[validation_indices]
            self.assertLess(train_dates.max(), validation_dates.min())
            self.assertEqual(validation_dates.min(), expected_start)
            self.assertEqual(validation_dates.max(), expected_end)
            self.assertEqual(len(validation_dates.unique()), 42)
            self.assertEqual(len(train_indices), 2 * len(train_dates.unique()))
            self.assertEqual(
                len(validation_indices),
                2 * len(validation_dates.unique()),
            )
            self.assertGreater(len(train_indices), previous_train_size)
            previous_train_size = len(train_indices)

    def test_chronological_folds_require_training_data_before_each_window(self):
        dates = pd.Series(pd.date_range("2025-01-01", periods=126))

        with self.assertRaisesRegex(ValueError, "training rows before"):
            list(chronological_date_folds(dates))

    def test_chronological_folds_reject_nonpositive_window_settings(self):
        dates = pd.Series(pd.date_range("2025-01-01", periods=200))

        with self.assertRaisesRegex(ValueError, "greater than zero"):
            list(chronological_date_folds(dates, validation_weeks=0))


if __name__ == "__main__":
    unittest.main()
