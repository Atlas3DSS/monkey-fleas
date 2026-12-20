#!/usr/bin/env python3
"""
PVFT-HUTTER-PUFFER-REGIME-SPECIALISTS-V2 (Confound-Free Matched-Step Control on RTX 3090)
Eliminates the V1 step-budget confound by comparing:
  1) Unified 2.07M trained for FULL 3,600 steps (matched total optimizer steps to 6x600!)
  2) Single Small 380K baseline trained for 3,600 steps (matched active compute!)
  3) 6 x 380K Plank-Scale "Monkey Flea" Regime Specialists trained 600 steps each (3,600 total)
     evaluated under Hard Switch vs Soft Relay-Runner Log-Pool vs All-6 Log-Pool!
Also measures exact per-byte instantaneous predictive entropy H(P_small) High/Low-Env gating!
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import time
import zlib
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, ".")
import pvft_hutter_puffer_regime_specialists_gpu as v1

OUT_PATH = pathlib.Path("evidence/axis6_puffer_regime_v2_converged_3090.json")


def main() -> None:
    torch.manual_seed(20261220)
    np.random.seed(20261220)
    device = torch.device("cuda:0")
    t_all0 = time.perf_counter()

    raw = v1.ENWIK8_PATH.read_bytes()
    train_u8 = np.frombuffer(raw[:20_000_000], dtype=np.uint8)
    test_u8 = np.frombuffer(raw[95_000_000:97_000_000], dtype=np.uint8)
    train_reg = v1.label_regimes_causal(train_u8)
    test_reg = v1.label_regimes_causal(test_u8)
    all_anchors = np.arange(128, len(train_u8) - 2, dtype=np.int64)

    # 1) Unified 2.07M converged at MATCHED 3,600 steps
    unified = v1.TinyByteLM(d=256, n_layers=3, n_heads=4)
    u_t = v1.train_model(unified, train_u8, all_anchors, device, steps=3600, lr=2e-3)
    u_rent = v1.int4_zlib_bytes(unified)
    print(f"V2 Unified 2.07M (3600 steps): rent={u_rent}B t={u_t}s", flush=True)

    # 2) Single 380K small baseline at 3,600 steps (matched active compute per byte!)
    small_single = v1.TinyByteLM(d=128, n_layers=2, n_heads=4)
    s_t = v1.train_model(small_single, train_u8, all_anchors, device, steps=3600, lr=3e-3)
    s_rent = v1.int4_zlib_bytes(small_single)
    print(f"V2 Single 380K (3600 steps): rent={s_rent}B t={s_t}s", flush=True)

    # 3) 6 x 380K Regime Specialists (600 steps each = 3,600 total steps!)
    specs: List[v1.TinyByteLM] = []
    spec_rents = []
    for r_id, r_name in enumerate(v1.REGIME_NAMES):
        anchors = np.where(train_reg == r_id)[0]
        if len(anchors) < 2000:
            anchors = all_anchors
        m = v1.TinyByteLM(d=128, n_layers=2, n_heads=4)
        ts = v1.train_model(m, train_u8, anchors, device, steps=600, lr=3e-3)
        rent = v1.int4_zlib_bytes(m)
        specs.append(m)
        spec_rents.append(rent)
        print(f"  V2 Spec {r_name}: rent={rent}B t={ts}s", flush=True)

    # Evaluate on 512 contiguous 128-byte windows = 65,536 held-out bytes
    seq_len = 128
    starts = list(range(0, min(len(test_u8) - seq_len - 1, 512 * seq_len), seq_len))
    unified.eval()
    small_single.eval()
    for m in specs:
        m.eval()

    total_bytes = 0
    b_u = 0.0
    b_s = 0.0
    b_hard = 0.0
    b_relay = 0.0
    b_all6 = 0.0
    b_u_plus_s_logpool = 0.0

    # Instantaneous causal entropy H(P_small) High/Low-Env gating Pareto (ZERO oracle leak!)
    # If H(P_small) <= tau bits, stay on fast 380K model (1x compute); else wake 2.07M Unified (5.5x compute)!
    h_taus = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    b_hgated = [0.0] * len(h_taus)
    w_hgated = [0] * len(h_taus)

    per_reg_u = np.zeros(6, dtype=np.float64)
    per_reg_s = np.zeros(6, dtype=np.float64)
    per_reg_hard = np.zeros(6, dtype=np.float64)
    per_reg_cnt = np.zeros(6, dtype=np.int64)
    inv_ln2 = 1.0 / math.log(2.0)

    with torch.no_grad():
        for i in range(0, len(starts), 32):
            bs = starts[i : i + 32]
            x = torch.tensor(np.stack([test_u8[s : s + seq_len] for s in bs]), dtype=torch.long, device=device)
            y = torch.tensor(np.stack([test_u8[s + 1 : s + 1 + seq_len] for s in bs]), dtype=torch.long, device=device)
            r = torch.tensor(np.stack([test_reg[s + 1 : s + 1 + seq_len] for s in bs]), dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lu = F.log_softmax(unified(x).float(), dim=-1)
                lsm = F.log_softmax(small_single(x).float(), dim=-1)
                ls = [F.log_softmax(m(x).float(), dim=-1) for m in specs]

            stack_ls = torch.stack(ls, dim=0)
            idx_r = r.unsqueeze(0).unsqueeze(-1).expand(1, -1, -1, 256)
            l_hard_dist = stack_ls.gather(0, idx_r).squeeze(0)
            l_relay_dist = F.log_softmax(0.75 * l_hard_dist + 0.25 * lsm, dim=-1)
            l_all6_dist = F.log_softmax(stack_ls.mean(dim=0), dim=-1)
            l_us_dist = F.log_softmax(0.7 * lu + 0.3 * lsm, dim=-1)

            def neg_bits(logp):
                return -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1) * inv_ln2

            nb_u = neg_bits(lu)
            nb_s = neg_bits(lsm)
            nb_hard = neg_bits(l_hard_dist)
            nb_relay = neg_bits(l_relay_dist)
            nb_all6 = neg_bits(l_all6_dist)
            nb_us = neg_bits(l_us_dist)

            b_u += float(nb_u.sum().item())
            b_s += float(nb_s.sum().item())
            b_hard += float(nb_hard.sum().item())
            b_relay += float(nb_relay.sum().item())
            b_all6 += float(nb_all6.sum().item())
            b_u_plus_s_logpool += float(nb_us.sum().item())
            total_bytes += y.numel()

            # Exact instantaneous Shannon entropy H(P_small) in bits BEFORE seeing y!
            p_sm = lsm.exp()
            H_sm = -(p_sm * lsm).sum(dim=-1) * inv_ln2  # [B, T]
            for ti, tau in enumerate(h_taus):
                wake = (H_sm > tau)
                w_hgated[ti] += int(wake.sum().item())
                b_hgated[ti] += float(torch.where(wake, nb_u, nb_s).sum().item())

            for rid in range(6):
                m_r = (r == rid)
                if m_r.any():
                    per_reg_u[rid] += float(nb_u[m_r].sum().item())
                    per_reg_s[rid] += float(nb_s[m_r].sum().item())
                    per_reg_hard[rid] += float(nb_hard[m_r].sum().item())
                    per_reg_cnt[rid] += int(m_r.sum().item())

    out = {
        "schema_version": "pvft-hutter-puffer-regime-v2-converged/v1",
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.perf_counter() - t_all0, 2),
        "eval_bytes": total_bytes,
        "matched_step_budget": 3600,
        "arms": {
            "unified_2p07m_3600steps": {"bpb": round(b_u / total_bytes, 6), "rent_bytes": u_rent},
            "single_380k_3600steps": {"bpb": round(b_s / total_bytes, 6), "rent_bytes": s_rent},
            "six_380k_hard_switch": {"bpb": round(b_hard / total_bytes, 6), "rent_bytes": sum(spec_rents)},
            "six_380k_soft_relay_with_380k": {"bpb": round(b_relay / total_bytes, 6), "rent_bytes": sum(spec_rents) + s_rent},
            "six_380k_all6_logpool": {"bpb": round(b_all6 / total_bytes, 6), "rent_bytes": sum(spec_rents)},
            "unified_plus_380k_logpool": {"bpb": round(b_u_plus_s_logpool / total_bytes, 6), "rent_bytes": u_rent + s_rent},
        },
        "instantaneous_entropy_highlow_env_pareto": [
            {
                "H_tau_bits": h_taus[ti],
                "wake_2p07m_frac": round(w_hgated[ti] / float(total_bytes), 4),
                "bpb": round(b_hgated[ti] / total_bytes, 6),
                "delta_vs_always_2p07m": round((b_hgated[ti] - b_u) / total_bytes, 6),
                "effective_active_params_k": round(380.16 + (w_hgated[ti] / float(total_bytes)) * 2074.11, 1),
            }
            for ti in range(len(h_taus))
        ],
        "per_regime_breakdown": [
            {
                "regime": v1.REGIME_NAMES[rid],
                "n_bytes": int(per_reg_cnt[rid]),
                "unified_2p07m_bpb": round(per_reg_u[rid] / max(1, per_reg_cnt[rid]), 4),
                "single_380k_bpb": round(per_reg_s[rid] / max(1, per_reg_cnt[rid]), 4),
                "specialist_380k_bpb": round(per_reg_hard[rid] / max(1, per_reg_cnt[rid]), 4),
                "spec_minus_unified": round((per_reg_hard[rid] - per_reg_u[rid]) / max(1, per_reg_cnt[rid]), 4),
            }
            for rid in range(6)
        ],
    }
    raw_out = (json.dumps(out, indent=2) + "\n").encode("utf-8")
    OUT_PATH.write_bytes(raw_out)
    print("WROTE", OUT_PATH, "sha256=", hashlib.sha256(raw_out).hexdigest(), flush=True)
    print(json.dumps(out["arms"], indent=2), flush=True)


if __name__ == "__main__":
    main()
