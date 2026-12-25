"""Deterministic checks of signal, trade timing, and self-financing accounting."""
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from industry_momentum import (COLUMNS, RULES, Rule, backtest, targets,
                               parse_archive)


class MomentumTests(unittest.TestCase):
    def setUp(self):
        self.dates = np.array(["1989-12-27", "1989-12-28", "1989-12-29",
                               "1990-01-02", "1990-01-03", "1990-01-31",
                               "1990-02-01", "1990-02-02"], dtype="datetime64[D]")
        self.start = self.dates[3]
        self.r = np.zeros((len(self.dates), 10))

    def test_unique_grid(self):
        self.assertEqual(len({r.name for r in RULES}), 20)

    def test_signal_skip_and_no_future(self):
        self.r[1, 0] = .2
        self.r[2, 1] = .5
        self.r[3, 2] = .9  # execution-day return cannot influence ranking
        a = targets(self.dates, self.r, self.start, Rule(2, 0, 1))
        b = targets(self.dates, self.r, self.start, Rule(2, 1, 1))
        self.assertEqual(a[3].argmax(), 1)
        self.assertEqual(b[3].argmax(), 0)
        changed = self.r.copy()
        changed[3:] = .8
        c = targets(self.dates, changed, self.start, Rule(2, 0, 1))
        np.testing.assert_array_equal(a[3], c[3])

    def test_tie_by_industry_code(self):
        a = targets(self.dates, self.r, self.start, Rule(2, 0, 1))
        self.assertEqual(COLUMNS[a[3].argmax()], min(COLUMNS))

    def test_execution_delay_and_drift(self):
        w = np.zeros(10); w[:2] = .5
        target = np.zeros(10); target[1] = 1.
        self.r[3, 0] = .9  # initial cash does not earn this
        self.r[4, 0] = .2
        self.r[6, 0] = .1
        self.r[6, 1] = -.1
        p = backtest(self.dates, self.r, {3:w, 6:target}, self.start, 10)
        self.assertAlmostEqual(p.net[0], -.001)
        self.assertAlmostEqual(p.net[1], .1)
        np.testing.assert_allclose(p.weights[1,:2], [6/11, 5/11])
        old_gross = (6/11)*.1-(5/11)*.1
        drift0 = (6/11)*1.1/(1+old_gross)
        self.assertAlmostEqual(p.gross[3], old_gross)
        self.assertAlmostEqual(p.turnover[3], 2*drift0)
        self.assertAlmostEqual(p.net[3], (1+old_gross)*(1-.001*2*drift0)-1)
        self.assertEqual(p.weights[3,1], 1)
        self.assertAlmostEqual(p.turnover[0], 1)

    def test_zero_cost_and_identical_benchmark(self):
        schedule = targets(self.dates, self.r, self.start)
        p = backtest(self.dates, self.r, schedule, self.start, 0)
        np.testing.assert_allclose(p.gross, p.net, atol=1e-15)
        np.testing.assert_allclose(p.weights.sum(axis=1), 1)

    def test_missing_warmup_rejected(self):
        with self.assertRaises(ValueError):
            targets(self.dates, self.r, self.start, Rule(378, 21, 3))

    def test_value_weighted_only_and_holdout_not_parsed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.zip"
            body = ("Vintage\nAverage Value Weighted Returns -- Daily\n,"+
                    ",".join(COLUMNS)+"\n19880104,"+",".join(["1"]*10)+
                    "\n19880129,"+",".join(["2"]*10)+
                    "\n19880201,"+",".join(["BAD"]*10)+
                    "\n\nAverage Equal Weighted Returns -- Daily\n")
            with zipfile.ZipFile(path,"w") as z:
                z.writestr("test.csv",body)
            d,r,meta = parse_archive(path, np.datetime64("1988-01-31"))
            np.testing.assert_allclose(r[:,0],[.01,.02])
            self.assertEqual(meta["loaded_sessions"],2)

    def test_missing_return_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"missing.zip"
            with zipfile.ZipFile(path,"w") as z:
                z.writestr("test.csv", "Vintage\nAverage Value Weighted Returns -- Daily\n,"+
                           ",".join(COLUMNS)+"\n19880104,"+",".join(["-99.99"]*10))
            with self.assertRaises(ValueError):
                parse_archive(path, np.datetime64("1988-01-31"))
