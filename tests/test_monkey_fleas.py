import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import monkey_fleas as mf


class TestMonkeyFleas(unittest.TestCase):
    def test_entropy_gate_knowing_when(self):
        lo = mf.entropy_gate_decision([0.95, 0.05], tau_bits=0.5)
        hi = mf.entropy_gate_decision([0.50, 0.50], tau_bits=0.5)
        self.assertFalse(lo["wake_trunk"])
        self.assertTrue(hi["wake_trunk"])
        self.assertAlmostEqual(hi["entropy_bits"], 1.0, places=6)

    def test_log_pool_and_mdl_roi(self):
        p = mf.log_pool_distributions([0.8, 0.2], [0.6, 0.4], w_trunk=0.7)
        self.assertAlmostEqual(sum(p), 1.0, places=9)
        self.assertGreater(p[0], p[1])
        roi = mf.mdl_rent_roi(0.02901, 1_000_000_000, 223_370)
        self.assertTrue(roi["pays_own_rent"])
        self.assertGreater(roi["rent_roi_x"], 16.0)

    def test_utf8_hard_nogood_dfa(self):
        dfa = mf.Utf8HardNogoodDFA()
        for b in "Wikipedia — 100MB €5000".encode("utf-8"):
            self.assertTrue(dfa.step(b))
        dfa2 = mf.Utf8HardNogoodDFA()
        self.assertFalse(dfa2.step(0xFE))
        dfa3 = mf.Utf8HardNogoodDFA()
        self.assertTrue(dfa3.step(0xC3))
        mask = dfa3.legal_mask()
        self.assertEqual(sum(mask), 64)
        rw = mf.apply_hard_nogood_mask([1.0 / 256.0] * 256, mask)
        self.assertAlmostEqual(sum(rw), 1.0, places=9)
        self.assertEqual(rw[0x00], 0.0)
        self.assertAlmostEqual(rw[0xA9], 1.0 / 64.0, places=9)

    def test_smoke(self):
        res = mf.run_smoke(None)
        self.assertTrue(res["all_passed"])


if __name__ == "__main__":
    unittest.main()
