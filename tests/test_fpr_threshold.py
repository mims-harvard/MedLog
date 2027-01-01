import unittest

import numpy as np

from src.fairness.utils import compute_tpr_fpr_at_threshold, find_threshold_for_fpr


class ThresholdTest(unittest.TestCase):
    def rates(self, negatives, budget, dtype=np.float64):
        labels = np.array([0] * len(negatives) + [1])
        scores = np.array([*negatives, 0.95], dtype=dtype)
        threshold = find_threshold_for_fpr(labels, scores, budget)
        return compute_tpr_fpr_at_threshold(labels, scores, threshold)

    def test_skip_tied_boundary_but_keep_higher_scores(self):
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                tpr, fpr = self.rates([0.1, 0.8, 0.8, 0.9], 0.5, dtype)
                self.assertEqual(fpr, 0.25)
                self.assertEqual(tpr, 1.0)

    def test_include_ties_that_fit(self):
        self.assertEqual(self.rates([0.1, 0.2, 0.8, 0.8], 0.5), (1.0, 0.5))

    def test_budget_smaller_than_one_negative(self):
        self.assertEqual(self.rates([0.1, 0.2, 0.3], 0.01), (1.0, 0.0))

    def test_endpoints(self):
        self.assertEqual(self.rates([0.4, 0.4], 0.0), (1.0, 0.0))
        self.assertEqual(self.rates([0.4, 0.4], 1.0), (1.0, 1.0))

    def test_no_negatives(self):
        self.assertTrue(np.isnan(find_threshold_for_fpr(np.ones(2), np.array([0.5, 0.9]))))
