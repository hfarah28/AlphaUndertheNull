"""Independent checks of paired inference, frozen records and carryover."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from industry_discovery import truncated_indices, subset
from industry_holdout import lower_bound, frozen_record
from industry_momentum import backtest


class HoldoutTests(unittest.TestCase):
    def test_basic_paired_bound_direct(self):
        rng=np.random.default_rng(41)
        x=rng.normal(.02,.1,41)
        b=39
        starts=np.random.default_rng(9).integers(0,41,(b,6))
        ix=truncated_indices(starts,41,7)
        offsets=np.sort((x-x.mean())[ix].mean(axis=1))
        expected=x.mean()-offsets[int(np.ceil((b+1)*.95))-1]
        self.assertAlmostEqual(lower_bound(x,7,np.random.default_rng(9),b,batch=8),expected)

    def test_location_equivariance(self):
        x=np.random.default_rng(5).normal(size=63)
        a=lower_bound(x,7,np.random.default_rng(1),99)
        b=lower_bound(x+.3,7,np.random.default_rng(1),99)
        self.assertAlmostEqual(b-a,.3)

    def test_pairing_cancels_common_component(self):
        rng=np.random.default_rng(1)
        common=rng.normal(size=63)
        active=rng.normal(.01,.03,size=63)
        a=lower_bound((common+active)-common,7,np.random.default_rng(7),99)
        b=lower_bound(active,7,np.random.default_rng(7),99)
        self.assertAlmostEqual(a,b)

    def test_carryover_at_boundary(self):
        dates=np.array(["2015-12-30","2015-12-31","2016-01-04","2016-01-05"],dtype="datetime64[D]")
        r=np.zeros((4,10)); r[2,0]=.2
        w0,w1=np.eye(10)[:2]
        p=backtest(dates,r,{0:w0,2:w1},dates[0],10)
        h=subset(p,dates>=np.datetime64("2016-01-01"))
        self.assertAlmostEqual(h.gross[0],.2)
        self.assertAlmostEqual(h.turnover[0],2)
        self.assertAlmostEqual(h.net[0],1.2*.998-1)

    def test_frozen_record_rejects_changed_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"meta.json"
            p.write_text(json.dumps({"frozen_winner":"different"}))
            with self.assertRaises(ValueError):
                frozen_record(p,Path(tmp)/"not-read.csv")

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            lower_bound([1,float("nan")],1,np.random.default_rng(1))


if __name__=="__main__":
    unittest.main()
