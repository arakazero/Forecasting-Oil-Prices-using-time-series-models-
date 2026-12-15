import unittest

import numpy as np
import torch

from backtest import TRAIN, VALID, TEST, blend, evaluate, series


class BacktestTests(unittest.TestCase):
    def test_gate_never_reads_current_or_future_truth(self):
        # Force clipping and expert disagreement. Changing truth must never
        # alter the forecast already issued for that same index.
        train = np.arange(10., 18.)
        actual = np.array([21., 10., 45., 24., 25.])
        experts = np.tile([15., 24.], (len(actual), 1))
        config = (.8, 2., .5, .15)
        reference = blend(train, actual, experts, config)
        for start in range(len(actual)):
            altered = actual.copy()
            altered[start:] += 80
            replay = blend(train, altered, experts, config)
            np.testing.assert_array_equal(replay[:start + 1], reference[:start + 1])

    def test_full_pipeline_ignores_unseen_prices(self):
        torch.set_num_threads(1)
        _, series_values = series()
        config, models = evaluate(series_values)
        changed = series_values.copy()
        split = TRAIN + VALID
        changed[split + 12:] *= 1.02
        new_config, rerun = evaluate(changed)
        self.assertEqual(config, new_config)
        for name in models:
            with self.subTest(model=name):
                self.assertEqual(len(models[name]), TEST)
                np.testing.assert_array_equal(models[name][:13], rerun[name][:13])
        np.testing.assert_array_equal(models["Yesterday"], series_values[split - 1:-1])
        self.assertNotEqual(models["Yesterday"][13], rerun["Yesterday"][13])

    def test_mismatched_lengths_are_rejected(self):
        with self.assertRaises(ValueError):
            blend(np.arange(10.), [10., 11.], [(9., 11.)], (.8, 2., .5, .15))
