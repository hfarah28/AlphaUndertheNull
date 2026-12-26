"""Tests for chronology, joint resampling and inference."""
import unittest
import numpy as np

from industry_momentum import Rule, backtest
from industry_discovery import (hac_t, truncated_indices, max_t_null, adjusted_p,
                                annual_choices, switch_schedule)


class DiscoveryTests(unittest.TestCase):
    def test_truncated_wrap_and_joint_time_index(self):
        starts = np.array([[4, 2], [3, 1]])
        ix = truncated_indices(starts, 5, 3)
        np.testing.assert_array_equal(ix, [[4,0,1,2,3], [3,4,0,1,2]])
        a = np.column_stack((np.arange(5), np.arange(5)+100))
        np.testing.assert_array_equal(a[ix][:,:,1]-a[ix][:,:,0], 100)

    def test_hac_t_direct_formula(self):
        x = np.random.default_rng(11).normal(size=(100, 3))
        c = x-x.mean(axis=0)
        v = (c*c).mean(axis=0)
        for j in range(1,7):
            v += 2*(1-j/7)*(c[j:]*c[:-j]).sum(axis=0)/len(c)
        np.testing.assert_allclose(hac_t(x), np.sqrt(100)*x.mean(axis=0)/np.sqrt(v))

    def test_joint_bootstrap_matches_direct_draw(self):
        x = np.random.default_rng(2).normal(size=(43, 3))
        a = max_t_null(x, 7, np.random.default_rng(3), draws=15, batch=4)
        rng = np.random.default_rng(3)
        starts = rng.integers(0, 43, (15,7))
        centered = x-x.mean(axis=0)
        expected = np.array([hac_t(centered[ix]).max()
                             for ix in truncated_indices(starts,43,7)])
        np.testing.assert_allclose(a, expected)

    def test_plus_one_and_ties(self):
        np.testing.assert_allclose(adjusted_p([1,2,4], [0,1,2,3]), [.8,.6,.2])

    def test_annual_selection_future_perturbation(self):
        dates = np.arange("2003-01-01","2007-01-01",dtype="datetime64[D]")
        rng = np.random.default_rng(4)
        x = rng.normal(size=(len(dates),2))
        x[:,0] += .2
        rules = (Rule(63,0,3),Rule(126,0,3))
        a = annual_choices(dates,x,[2005,2006],rules)
        modified = x.copy()
        modified[dates >= np.datetime64("2005-01-01"),1] += 20
        b = annual_choices(dates,modified,[2005,2006],rules)
        self.assertEqual(a[2005],b[2005])
        self.assertNotEqual(a[2006][0],b[2006][0])
        self.assertEqual(a[2005][3],"2004-12-31")

    def test_switch_uses_old_position_and_charges_real_turnover(self):
        dates = np.array(["2005-01-03","2005-12-30","2006-01-03","2006-01-04"],
                         dtype="datetime64[D]")
        r1,r2 = Rule(63,0,3),Rule(126,0,3)
        w1,w2 = np.eye(10)[:2]
        schedule = switch_schedule(dates,{r1:{0:w1,2:w1},r2:{0:w2,2:w2}},
                                   {2005:(r1,),2006:(r2,)})
        returns = np.zeros((4,10)); returns[2,0]=.1; returns[2,1]=-.2
        path = backtest(dates,returns,schedule,dates[0],10)
        self.assertAlmostEqual(path.gross[2],.1)
        self.assertAlmostEqual(path.turnover[2],2.)
        self.assertAlmostEqual(path.net[2],1.1*.998-1)

if __name__ == "__main__":
    unittest.main()
