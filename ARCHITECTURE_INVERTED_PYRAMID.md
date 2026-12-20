# Inverted Atlas Pyramid: On-Disk Dense Linguistic Priors, Charge/Spin Next-Partial Lenses, and Hybrid Flea Councils

SPDX-License-Identifier: LicenseRef-MITNC-1.0

**Epistemic Stance:** `S = 0` (assume invalid until falsified on live silicon under frozen `0444` binary `PASS`/`FLOP` pre-registrations; `certifies_zero_unknowns: false`).

## 1. Architecture Summary

Monolithic language models memorize dense linguistic, structural, and factual priors inside expensive GPU weights while feeding opaque flat token IDs into dense KV caches. The Inverted Atlas Pyramid flips that allocation:

1. **Keep dense human priors on disk/RAM (`0` GPU VRAM, open-source linguistic corpora):** Build a paired **Flat + Manifold-Aware (`either`/`or`/`nor`) Tokenizer** and an `O(1)` Verified-Ledger / n-gram Host from authoritative open linguistic and syntactic resources (`Universal Dependencies`, `UniMorph`, `Wiktionary/kaikki`, `PHOIBLE`, `CLICS3`, `WOLD`, `WALS`, `Glottolog`, `Open Multilingual WordNet`, `Unicode UCD/CLDR`, and `Tree-sitter` grammars).
2. **Factor compound tokens into signed charge + 2D-spin subspace partials:** Surface tokens are compound objects rather than atomic symbols. Arriving representations are factored into subspace partials carrying both signed polarity ("partial charge": `-, 0, +`) and 2D-plane orientation/phase ("spin": `(2i, 2i+1)` in `SO(2)`, aligned with RoPE 2-spinor pairs) to prevent destructive phase interference that otherwise produces blind spots, noise, or false compactness.
3. **Derive a compact sparse compositional prior from the pre-factored coordinates:** Project the sparse prior strictly from those explicit partial coordinates rather than re-learning dense memorization inside GPU weights.
4. **Build a multi-scale Monkey-Digest (`1 · 3 · 5 · 12`) greedy filter/lens pyramid with a hard Cowan-4 cap (`<= 4`):** Each scale acts as a specialized filter/lens, and each lens is fractionalized at most `4` times so joint likelihood and decode latency remain bounded.
5. **Deploy per-subspace Hybrid Flea Councils under a 2-bit Host-as-ATC radar:** Each subspace lens pairs one shared `~105 KB` rANS-packed Manifold Flea with `0 B`-rent Verified-Ledger / bit-exact `Q16.32` error-feedback integer Microkernel scouts to probe ambiguous tangent overlaps at high probe density. The Host classifies trajectories into `00 CRUISE` (Sutton Limit to Monkey Bound), `01 SINGULARITY` (trapped loops logged as exact VL nogoods), `10 RIDGE-OFF` (high-entropy seams where global extrapolation stops and local primary-source custody takes over), and `11 GOLD` (verified lower-MDL shared tangents promoted to VL).

## 2. Verified Empirical Foundations (Bundled in `evidence/`)

1. **Dense-to-VL Compression (`evidence/pvft_flea_on_host_vl_gram_01.json`):** A `105.7 KB` Flea riding an `O(1)` Verified-Ledger + n-gram Host reached `2.1459 bpb` online (`2.2457 bpb` frozen), matching a `4.53M`-parameter standalone model (`2.1489 bpb`) at `42x` smaller weight rent.
2. **Bit-Exact Deterministic Integer Online Microkernel (`evidence/pvft_grav_boots_and_atc_01_results.json`, `KG1 PASS`):** Pure integer `Q16.32` error-feedback (`EF`) carry online adaptation hit `1.7336 bpb` vs FP32 `1.7296 bpb` (`|diff| = 0.0040`), saving `-0.1379 bpb` (`17.24 MB` projected on `enwik9`) for `0 B` weight rent with `0`-bit SHA-256 cross-CPU replay.
3. **Bit-Exact 32-Bit rANS Weight Packing (`evidence/axis9_real_rans_fixedpoint_online.json`):** Verified `0`-bit diff SHA-256 round-trip at `3.0251 bpw` vs `3.0249 bpw` Shannon entropy (`0.007%` overhead), reclaiming `1.474 MB` (`6.68M`-scaled `2x` rent) at `0` prediction loss.
4. **Compound-Token Proof (`evidence/pvft_subspace_partial_shadow_01_results.json`, `G3 PASS`):** At `<= 25%` net `TOCK` KV bytes (including bitmasks) on live `Qwen3.5-4B`, subspace-partial shadowing retained `12/32` (`CAND_A`) and `13/32` (`100%` of BF16 recall at `23.9%` bytes, `CAND_B`), while whole-token `25%` eviction and head-static `ThinK` collapsed to `0/32`.

## 3. Enforced Popped Nogoods (Already Falsified on Silicon)

- **No Plank-scale neural Top-1 MoE (`axis5 N4`) or starved disjoint Flea silos (`axis6_v2 K7`):** Councils share a converged trunk plus `0 B`-rent Microkernel scouts rather than splitting training budget across disjoint neural silos.
- **No untrained mid-trunk MLP hard-skip (`axis8 S2`) and no converged Plank-scale `G1` MLP cleaving (`axis8 S5`):** Gate between separate calibrated predictors, never zero untrained mid-layers.
- **No floor-shifted arithmetic right-shift (`>>`) integer SGD (`axis9`):** Always use symmetric `Q16.32` error-feedback carry (`KG1 PASS`).
- **No redundant cosine polarity lock under Frobenius clamp (`KG4 FLOP`) and no hair-trigger hard `W = W0` ATC resets (`KG3`/`KG5 FLOP`):** Smooth `epsilon`-modification tethering outperformed hard resets (`1.8792` vs `1.9393 bpb`).

## 4. Three Hard Open Binary Kill Gates (Not Yet Passed)

Before claiming end-to-end validation of the ground-up tokenizer and council stack, all three gates below must pass on live silicon under a frozen `0444` pre-registration:

1. **Beat the `Dense Uniform INT4` (`25%` KV) Zero-Sparsity Floor:** On a frozen flat-tokenized `Qwen3.5-4B` host (`evidence/pvft_subspace_partial_shadow_01_results.json`), `Dense Uniform INT4` (`1.9293` NLL, `13/32` recall) beat post-hoc partial shadowing (`1.9529`/`1.9768`, `G4 FLOP`). A ground-up manifold-aware tokenizer with `<= 4` charge/spin lenses must strictly beat `Dense INT4` on NLL, multi-needle exact recall, and wall-clock decode throughput (`<= 0.85x` dense TPOT).
2. **Exact Lossless UTF-8 Bijection and Bounded Parallel Mutual-Information Leak:** Fractionalized partials (`<= 4` per lens) must preserve unique lossless round-trip decoding (`H(Z | X) = 0`) and keep parallel-head mutual-information leakage `I(p_1; ...; p_k | c) <= 0.01 bpb` without multiplying autoregressive steps.
3. **Zero Unaccounted Metadata Rent or RoPE Aliasing:** All bitmask, charge, and spin metadata must stay inside the `<= 25%` net byte budget, preserve RoPE `(2i, 2i+1)` pairs and `K`/`V` asymmetry, and avoid non-contiguous GPU gather stalls.
