"""Offline unit tests for the Monkey Fleas standard-library module."""

from __future__ import annotations

import unittest

import monkey_fleas as mf


class TestMonkeyFleas(unittest.TestCase):
    """Verify entropy gating, log-pooling, MDL ROI, and UTF-8 DFA."""

    def test_entropy_gate_knowing_when(self) -> None:
        """Verify low-entropy cruise vs high-entropy trunk wake."""
        lo = mf.entropy_gate_decision([0.95, 0.05], tau_bits=0.5)
        hi = mf.entropy_gate_decision([0.50, 0.50], tau_bits=0.5)
        self.assertFalse(lo["wake_trunk"])
        self.assertTrue(hi["wake_trunk"])
        self.assertAlmostEqual(hi["entropy_bits"], 1.0, places=6)

    def test_log_pool_and_mdl_roi(self) -> None:
        """Verify log-pool normalization and 16.2x V2 MDL rent ROI."""
        pooled = mf.log_pool_distributions(
            [0.8, 0.2], [0.6, 0.4], w_trunk=0.7
        )
        self.assertAlmostEqual(sum(pooled), 1.0, places=9)
        self.assertGreater(pooled[0], pooled[1])
        roi = mf.mdl_rent_roi(0.02901, 1_000_000_000, 223_370)
        self.assertTrue(roi["pays_own_rent"])
        self.assertGreater(roi["rent_roi_x"], 16.0)

    def test_utf8_hard_nogood_dfa(self) -> None:
        """Verify valid multi-byte UTF-8 passes and illegal 0xFE fails."""
        dfa = mf.Utf8HardNogoodDFA()
        for byte_val in "Wikipedia — 100MB €5000".encode("utf-8"):
            self.assertTrue(dfa.step(byte_val))
        dfa2 = mf.Utf8HardNogoodDFA()
        self.assertFalse(dfa2.step(0xFE))
        dfa3 = mf.Utf8HardNogoodDFA()
        self.assertTrue(dfa3.step(0xC3))
        mask = dfa3.legal_mask()
        self.assertEqual(sum(mask), 64)
        reweighted = mf.apply_hard_nogood_mask([1.0 / 256.0] * 256, mask)
        self.assertAlmostEqual(sum(reweighted), 1.0, places=9)
        self.assertEqual(reweighted[0x00], 0.0)
        self.assertAlmostEqual(reweighted[0xA9], 1.0 / 64.0, places=9)

    def test_smoke(self) -> None:
        """Verify end-to-end smoke runner passes all self-checks."""
        res = mf.run_smoke(None)
        self.assertTrue(res["all_passed"])


if __name__ == "__main__":
    unittest.main()
