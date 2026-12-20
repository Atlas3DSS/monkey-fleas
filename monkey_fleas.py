#!/usr/bin/env python3
"""Plank-scale deterministic micromachines for entropy-gated routing.

Provides zero-dependency Python 3 primitives for:
1. Instantaneous Shannon-entropy gating (`H(P_flea) <= tau`).
2. Two-scale asymmetric log-odds product-of-experts pooling.
3. Minimum Description Length (MDL) weight-rent ROI calculation.
4. Zero-false-positive UTF-8 hard-nogood DFA probability masking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import time
from typing import Any, Dict, List, Optional, Sequence


def shannon_entropy_bits(probs: Sequence[float]) -> float:
    """Compute exact Shannon entropy H(P) in bits for a distribution.

    Args:
        probs: Discrete probability values (non-negative).

    Returns:
        Shannon entropy in bits rounded to 8 decimal places.
    """
    entropy = 0.0
    for prob in probs:
        if prob > 0.0:
            entropy -= prob * math.log2(prob)
    return round(max(0.0, entropy), 8)


def log_pool_distributions(
    p_trunk: Sequence[float],
    p_flea: Sequence[float],
    w_trunk: float = 0.70,
    eps: float = 1e-12,
) -> List[float]:
    """Combine two discrete distributions via weighted log-pooling.

    Args:
        p_trunk: Primary trunk probability vector.
        p_flea: Auxiliary Flea probability vector of equal length.
        w_trunk: Weight in `[0, 1]` assigned to `p_trunk`; `p_flea`
            receives `1.0 - w_trunk`.
        eps: Positive probability floor preventing `log(0)`.

    Returns:
        Normalized pooled probability list summing to 1.0.

    Raises:
        ValueError: If distributions are empty or differ in length.
    """
    if len(p_trunk) != len(p_flea) or not p_trunk:
        raise ValueError(
            "Distributions must be non-empty and equal length."
        )
    w_flea = 1.0 - w_trunk
    log_raw = [
        w_trunk * math.log(max(eps, pt)) + w_flea * math.log(max(eps, pf))
        for pt, pf in zip(p_trunk, p_flea)
    ]
    max_log = max(log_raw)
    exps = [math.exp(val - max_log) for val in log_raw]
    norm = sum(exps)
    return [val / norm for val in exps]


def entropy_gate_decision(
    p_flea: Sequence[float],
    tau_bits: float,
) -> Dict[str, Any]:
    """Evaluate the strictly causal 'knowing when' entropy gate.

    Computes `H(P_flea)` before observing the next symbol:
    - `H <= tau_bits`: `LOW_ENV_CRUISE` (stay on lightweight Flea).
    - `H > tau_bits`: `HIGH_ENV_WAKE` (escalate to heavy trunk).

    Args:
        p_flea: Flea predictive probability vector.
        tau_bits: Entropy threshold in bits.

    Returns:
        Dictionary containing `entropy_bits`, `tau_bits`, `decision`,
        and boolean `wake_trunk`.
    """
    entropy = shannon_entropy_bits(p_flea)
    wake = entropy > tau_bits
    return {
        "entropy_bits": entropy,
        "tau_bits": tau_bits,
        "decision": "HIGH_ENV_WAKE" if wake else "LOW_ENV_CRUISE",
        "wake_trunk": wake,
    }


def mdl_rent_roi(
    delta_bpb_saved: float,
    corpus_bytes: int,
    extra_weight_rent_bytes: int,
) -> Dict[str, float]:
    """Compute Minimum Description Length weight-rent return ratio.

    Args:
        delta_bpb_saved: Bits-per-byte reduction achieved by the model.
        corpus_bytes: Total corpus length in bytes.
        extra_weight_rent_bytes: Additional serialized weight bytes
            required by the model.

    Returns:
        Dictionary with `gross_bytes_saved`, `extra_weight_rent_bytes`,
        `net_mdl_bytes_saved`, `rent_roi_x`, and `pays_own_rent`.

    Raises:
        ValueError: If `extra_weight_rent_bytes <= 0`.
    """
    if extra_weight_rent_bytes <= 0:
        raise ValueError("extra_weight_rent_bytes must be > 0.")
    bytes_saved = (delta_bpb_saved * float(corpus_bytes)) / 8.0
    net_bytes = bytes_saved - float(extra_weight_rent_bytes)
    return {
        "gross_bytes_saved": round(bytes_saved, 2),
        "extra_weight_rent_bytes": float(extra_weight_rent_bytes),
        "net_mdl_bytes_saved": round(net_bytes, 2),
        "rent_roi_x": round(bytes_saved / float(extra_weight_rent_bytes), 4),
        "pays_own_rent": net_bytes > 0.0,
    }


class Utf8HardNogoodDFA:
    """Zero-false-positive UTF-8 legal-byte state machine.

    Tracks remaining UTF-8 continuation bytes so impossible lead or
    continuation bytes receive exact zero probability mass.

    Attributes:
        expected_cont: Number of continuation bytes (`0..3`) required
            next.
    """

    def __init__(self) -> None:
        """Initialize the UTF-8 DFA in ground state (`0` continuations)."""
        self.expected_cont = 0

    def legal_mask(self) -> List[bool]:
        """Return a 256-entry boolean mask of legal next byte values.

        Returns:
            List of 256 booleans (`True` for legal next bytes).
        """
        if self.expected_cont > 0:
            return [0x80 <= b <= 0xBF for b in range(256)]
        return [b <= 0x7F or (0xC2 <= b <= 0xF4) for b in range(256)]

    def step(self, byte_val: int) -> bool:
        """Advance the DFA by one observed byte and report legality.

        Args:
            byte_val: Unsigned byte value in `0..255`.

        Returns:
            True if `byte_val` is legal in the current state, else False.

        Raises:
            ValueError: If `byte_val` is outside `0..255`.
        """
        if not (0 <= byte_val <= 255):
            raise ValueError("byte_val must be in 0..255.")
        if self.expected_cont > 0:
            ok = 0x80 <= byte_val <= 0xBF
            self.expected_cont = (self.expected_cont - 1) if ok else 0
            return ok
        if byte_val <= 0x7F:
            return True
        if 0xC2 <= byte_val <= 0xDF:
            self.expected_cont = 1
            return True
        if 0xE0 <= byte_val <= 0xEF:
            self.expected_cont = 2
            return True
        if 0xF0 <= byte_val <= 0xF4:
            self.expected_cont = 3
            return True
        return False


def apply_hard_nogood_mask(
    probs: Sequence[float],
    legal_mask: Sequence[bool],
) -> List[float]:
    """Zero impossible symbols and renormalize remaining probabilities.

    Args:
        probs: Input discrete probability distribution.
        legal_mask: Equal-length boolean mask (`True` keeps symbol).

    Returns:
        Renormalized probability list summing to 1.0 over legal symbols.

    Raises:
        ValueError: If lengths mismatch or all mass is masked out.
    """
    if len(probs) != len(legal_mask):
        raise ValueError("probs and legal_mask must have equal length.")
    masked = [p if ok else 0.0 for p, ok in zip(probs, legal_mask)]
    norm = sum(masked)
    if norm <= 0.0:
        raise ValueError("All probability mass eliminated by nogood mask.")
    return [p / norm for p in masked]


def run_smoke(out_path: Optional[pathlib.Path]) -> Dict[str, Any]:
    """Run all offline self-checks and optionally write a JSON receipt.

    Args:
        out_path: Optional file path where the canonical JSON receipt
            is written.

    Returns:
        Summary dictionary recording check booleans, metrics, and
        optional SHA-256 digest of the written file.
    """
    t0 = time.perf_counter()
    p_low = [0.92, 0.04, 0.02, 0.02]
    p_high = [0.25, 0.25, 0.25, 0.25]
    g_low = entropy_gate_decision(p_low, tau_bits=1.0)
    g_high = entropy_gate_decision(p_high, tau_bits=1.0)
    gate_ok = (not g_low["wake_trunk"]) and g_high["wake_trunk"]

    pooled = log_pool_distributions(
        [0.60, 0.30, 0.10], [0.50, 0.40, 0.10], w_trunk=0.70
    )
    roi = mdl_rent_roi(
        delta_bpb_saved=0.02901,
        corpus_bytes=1_000_000_000,
        extra_weight_rent_bytes=223_370,
    )
    pool_ok = (
        abs(sum(pooled) - 1.0) < 1e-9
        and bool(roi["pays_own_rent"])
        and roi["rent_roi_x"] > 16.0
    )

    dfa = Utf8HardNogoodDFA()
    sample = "Pahrump — €5,000".encode("utf-8")
    all_legal = all(dfa.step(b) for b in sample)
    dfa_bad = Utf8HardNogoodDFA()
    illegal_caught = not dfa_bad.step(0xFF)
    dfa2 = Utf8HardNogoodDFA()
    dfa2.step(0xE2)
    mask = dfa2.legal_mask()
    reweighted = apply_hard_nogood_mask([1.0 / 256.0] * 256, mask)
    dfa_ok = (
        all_legal
        and illegal_caught
        and sum(mask) == 64
        and abs(reweighted[0x82] - 1.0 / 64.0) < 1e-9
    )

    summary: Dict[str, Any] = {
        "schema_version": "monkey-fleas-smoke/v1",
        "checks": {
            "entropy_gate": gate_ok,
            "two_scale_logpool_and_roi": pool_ok,
            "utf8_hard_nogood_dfa": dfa_ok,
        },
        "all_passed": gate_ok and pool_ok and dfa_ok,
        "low_env_entropy_bits": g_low["entropy_bits"],
        "high_env_entropy_bits": g_high["entropy_bits"],
        "measured_v2_flea_rent_roi_x": roi["rent_roi_x"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    raw = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw)
        summary["out_sha256"] = hashlib.sha256(raw).hexdigest()
    return summary


def main() -> None:
    """Parse CLI arguments and execute the Monkey Fleas smoke suite."""
    parser = argparse.ArgumentParser(
        description=(
            "Monkey Fleas: Plank-scale 'knowing when' micromachine primitives."
        )
    )
    parser.add_argument(
        "--run-smoke",
        action="store_true",
        help="Execute the offline verification suite.",
    )
    parser.add_argument(
        "--out",
        default="",
        help="Optional output path for the smoke JSON receipt.",
    )
    args = parser.parse_args()
    if args.run_smoke:
        out_p = pathlib.Path(args.out) if args.out else None
        res = run_smoke(out_p)
        print(json.dumps(res, indent=2))
        raise SystemExit(0 if res["all_passed"] else 1)
    parser.print_help()


if __name__ == "__main__":
    main()
