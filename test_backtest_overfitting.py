"""Verification against direct CSCV enumeration and ranking identities."""
import unittest
from itertools import combinations
import numpy as np
from scipy.stats import rankdata
from backtest_overfitting import split_masks, cscv, rank_winner, experiment


class BacktestOverfittingTests(unittest.TestCase):
    def test_complementary_splits(self):
        masks = split_masks(8)
        self.assertEqual(masks.shape, (70, 8))
        self.assertTrue((masks.sum(axis=1) == 4).all())
        self.assertEqual({tuple(m) for m in masks}, {tuple(1-m) for m in masks})

    def test_direct_enumeration(self):
        x = np.random.default_rng(7).normal(size=(24, 5))
        actual = cscv(x, 4)
        expected = []
        blocks = np.split(x, 4)
        for subset in combinations(range(4), 2):
            a = np.concatenate([blocks[i] for i in subset])
            b = np.concatenate([blocks[i] for i in range(4) if i not in subset])
            sa = a.mean(axis=0)/a.std(axis=0, ddof=1)
            sb = b.mean(axis=0)/b.std(axis=0, ddof=1)
            w = sa.argmax()
            rank = rankdata(sb)[w]/6
            expected.append((w, sa[w], sb[w], np.log(rank/(1-rank))))
        np.testing.assert_allclose(np.column_stack(actual), expected)

    def test_rank_orientation_and_ties(self):
        a = np.array([[3., 2., 1.], [3., 2., 1.], [3., 3., 1.]])
        b = np.array([[1., 2., 3.], [3., 2., 1.], [2., 2., 2.]])
        winner, _, _, logits = rank_winner(a, b)
        np.testing.assert_array_equal(winner, [0, 0, 0])
        np.testing.assert_allclose(logits, [-np.log(3), np.log(3), 0])

    def test_batch_matches_single(self):
        x = np.random.default_rng(9).normal(size=(3, 24, 5))
        batched = cscv(x, 4)
        for i, path in enumerate(x):
            for a, b in zip(batched, cscv(path, 4)):
                np.testing.assert_allclose(a[i], b)

    def test_persistent_signal_wins_every_split(self):
        x = np.random.default_rng(15).normal(size=(24, 5))
        x[:, 0] += 100
        _, _, _, logits = cscv(x, 4)
        self.assertTrue(np.all(logits > 0))

    def test_invalid_returns(self):
        with self.assertRaises(ValueError):
            cscv(np.ones((24, 4)), 4)
        with self.assertRaises(ValueError):
            cscv(np.ones((25, 4)), 4)
        with self.assertRaises(ValueError):
            split_masks(3)

    def test_experiment_schema(self):
        rows = list(experiment(reps=40))
        self.assertEqual(len(rows), 24)
        for row in rows:
            self.assertTrue(0 <= row[5] <= 1)
            self.assertTrue(0 <= row[6] <= 1)
