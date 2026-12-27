"""Algebraic tests with tiny artificial arrays, unrelated to the measured dataset."""
import unittest

import numpy as np

from tools.grid_methods import (
    evaluate_knn,
    neighborhood,
    observed_means,
    paired_interval,
    position_folds,
    within_one,
)


class GridMethodsTest(unittest.TestCase):
    def test_one_unit_ties(self):
        self.assertEqual(within_one([0.1, 1.0, np.nextafter(1.0, 2.0), 1.00001]), 0.75)
        for invalid in [[], [np.nan], [-0.1]]:
            with self.assertRaises(ValueError):
                within_one(invalid)

    def test_group_isolation(self):
        labels = np.repeat(np.arange(6), 2)
        seen = []
        for a, b in position_folds(labels):
            self.assertFalse(set(labels[a]) & set(labels[b]))
            seen.extend(b)
        self.assertEqual(sorted(seen), list(range(len(labels))))
        x = np.zeros((12, 2))
        y = np.zeros((12, 2))
        self.assertEqual(evaluate_knn(x, y, labels, [1])[("KNN", 1)], 0.0)

    def test_query_only_columns_and_stable_ties(self):
        rows = [[-60.0, np.nan], [-60.0, np.nan]]
        ref = [[1.0, 2.0], [3.0, 4.0]]
        queries = [[-60.0, -80.0], [np.nan, -70.0]]
        pred = {(rule, k): p for rule, k, p in neighborhood(rows, ref, queries, [1, 2])}
        np.testing.assert_allclose(pred["WKNN", 1], [[1, 2], [2, 3]])
        np.testing.assert_allclose(pred["WKNN", 2], [[2, 3], [2, 3]])

    def test_observed_only_and_paired_sign(self):
        prefix = observed_means([[-70.0, np.nan], [-60.0, -50.0]])
        np.testing.assert_allclose(prefix, [[-70.0, np.nan], [-65.0, -50.0]], equal_nan=True)
        self.assertEqual(paired_interval([2, 4, 5], [1, 3, 4], ["a", "a", "b"]), (1, 1, 1))
