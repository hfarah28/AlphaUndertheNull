"""Reproducibility and integrity checks for sharded bootstrap execution."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import confirmatory_runner as runner
import studentized_bootstrap as model


class ConfirmatoryRunnerTests(unittest.TestCase):
    config = (18, 39, 41, 123)

    def test_roundtrip_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            runner.save_cell(directory, 0, self.config)
            expected = model.run_cell(0, *self.config)
            actual, _ = runner.load_cell(directory, 0, self.config)
            np.testing.assert_array_equal(actual, expected)
            path = directory / "cell_0.npz"
            before = path.read_bytes()
            runner.save_cell(directory, 0, self.config)
            self.assertEqual(path.read_bytes(), before)
            with self.assertRaises(ValueError):
                runner.load_cell(directory, 0, (18, 39, 41, 124))

    def test_all_cells_match_monolithic(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            shards, direct = directory / "shards", directory / "direct"
            for index in reversed(range(8)):
                runner.save_cell(shards, index, self.config)
            runner.aggregate(shards, self.config)
            model.run(*self.config, direct)
            self.assertEqual((shards / "summary.csv").read_bytes(),
                             (direct / "summary.csv").read_bytes())
            a = json.loads((shards / "metadata.json").read_text())
            b = json.loads((direct / "metadata.json").read_text())
            self.assertEqual(a["paired_error_change"], b["paired_error_change"])
            with (shards / "summary.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 64)

    def test_missing_shard_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                runner.aggregate(Path(tmp), self.config)

    def test_invalid_outcomes_rejected(self):
        shape = (2, 4, self.config[0], 4)
        outcomes = np.zeros(shape)
        outcomes[0, 0, 0, 0] = .5
        with self.assertRaises(ValueError):
            runner.validate_cell(outcomes, self.config)
        outcomes = np.zeros(shape)
        outcomes[0, 2, 0, 0] = 1
        with self.assertRaises(ValueError):
            runner.validate_cell(outcomes, self.config)

    def test_mislabeled_shard_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            runner.save_cell(directory, 0, self.config)
            (directory / "cell_0.npz").rename(directory / "cell_1.npz")
            with self.assertRaises(ValueError):
                runner.load_cell(directory, 1, self.config)
