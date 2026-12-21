# Monkey Fleas (`monkey-fleas`)

**Tiny Deterministic "Knowing-When" Micromachines That Save Compute, Verify Every Seam, and Log Every Dead End.**

> **Ecosystem Links & Visual Demos:**
> - **Adapter Primitives + Video/Image/Voice Galleries:** [Atlas3DSS/atlas-microfiche-fleas](https://github.com/Atlas3DSS/atlas-microfiche-fleas) · [HF Weights](https://huggingface.co/Atlas3D/atlas-microfiche-fleas) · [HF Full-Motion Demos](https://huggingface.co/datasets/Atlas3D/atlas-microfiche-fleas-demos)
> - **1-CPU Lossless Compression Game & Scoreboard:** [Atlas3DSS/1-bit-palooza](https://github.com/Atlas3DSS/1-bit-palooza)
> - **License:** `MITNC-1.0` ([`LICENSE`](LICENSE)); OSI/MIT contest compatibility note below.

---

## Plain-English Guide (Who / What / Where / When / Why / What-Not)

- **Who:** Atlas 3DSS, building small, auditable, deterministic control and routing primitives for local AI and lossless compression.
- **What:** A zero-dependency Python 3 library (`monkey_fleas.py`) plus `15` JSON files in `evidence/` (`11` live-silicon evidence logs + `4` pre-registrations: `3` executed and `1` `PRE_REGISTERED_UNRUN` Optical-Flea DiT/ViT/VAE/TE kill-gate) and the [`ARCHITECTURE_INVERTED_PYRAMID.md`](ARCHITECTURE_INVERTED_PYRAMID.md) specification, testing tiny (`~220 KB` INT4) "knowing-when" micromachines: instantaneous Shannon-entropy gating (cruise on predictable spans, wake the big model only on surprise), 2-scale log-pooling (`16.2×` MDL rent ROI), zero-false-positive UTF-8/XML hard-nogood DFAs, bit-exact `rANS` weight packing, and `Q16.32` error-feedback integer online adaptation.
- **Where:** Core library + unit tests run **100% offline with Python 3.10+ standard library only** (`0` third-party dependencies, `< 0.1 s`). GPU/CPU silicon measurements ran on single-core AVX2 Linux (`g++ -O3 -march=native -mrecip=none`), RTX 3090, Tesla V100-32GB, and RTX PRO 6000 Blackwell.
- **When:** `axis1` to `axis9`, `KG1` to `KG5`, and `PVFT-SUBSPACE-PARTIAL-SHADOW-01` (`2026-12-19`); `REINFORCE-K` popped-nogood sync + reproducibility packaging (`2026-12-20`).
- **Why:** Running a large model on every predictable token wastes energy and hits single-core latency cliffs (`180 us/B`), while blindly fine-tuning one giant entangled mesh destroys auditability. Separating a frozen carrier from small deterministic gates and verified ledgers preserves exactness and exposes exactly where extrapolation fails.
- **What It Is NOT (Honest Popped Nogoods):**
  - **NOT a full Hutter Prize record compressor:** See [Atlas3DSS/1-bit-palooza](https://github.com/Atlas3DSS/1-bit-palooza) for honest comparison vs `fx2-cmix-T` (`100.42 MB`).
  - **Rigid `6 × 380K` regime silos FAILED** (`+1.14 bpb` worse than a converged shared trunk).
  - **Floor-shifted integer SGD FAILED** (`+0.06` to `+0.54 bpb` drift; replaced by `Q16.32 EF` carry).
  - **`REINFORCE-K` on tiny 28 KB Fleas FAILED (`0/3 FLOP`)** (`0/8` unseen exact, degenerate token loop vs `5/8` SFT Flea).
  - **Post-hoc KV partial shadowing beat whole-token eviction (`13/32` vs `0/32`) but still trailed Dense INT4 (`1.9293` nats):** Proving ground-up manifold-aware tokenizers are required.

### Opt-In Integration Hooks

All code, tests, evidence JSONs, and checksums run standalone with zero vendor lock-in:

- **Standalone local verification:** Run `python3 -B -m unittest discover -s tests -p 'test_*.py' -v` (`4/4` tests) and `sha256sum -c SHA256SUMS.txt` (`27/27` verified files; `28` tracked total including `SHA256SUMS.txt`).
- **Optional local inference (`atlas-ingine`):** Users reproducing `G1` Half-DMA socket maps or pairing compact Flea gates with native local serving can inspect [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine); optional and independent of this repository.
- **Optional verification and omni-modal tools (`omni`):** Users evaluating the `O(1)` Verified-Ledger host coupling (`Section 8`, `Section 11`) or modular authorization/decision primitives can inspect [`Atlas3DSS/atlas-verified-ledger`](https://github.com/Atlas3DSS/atlas-verified-ledger), [`Atlas3DSS/atlas-decision-966`](https://github.com/Atlas3DSS/atlas-decision-966), and [`Atlas3DSS/atlas-omni-wallet`](https://github.com/Atlas3DSS/atlas-omni-wallet); standalone and opt-in with zero forced workflow.
- **Sister Repositories:** [`Atlas3DSS/gutenbergs-manifold`](https://github.com/Atlas3DSS/gutenbergs-manifold), [`Atlas3DSS/unlv-masters-thesis`](https://github.com/Atlas3DSS/unlv-masters-thesis) (`01_` to `06_`), [`Atlas3DSS/atlas-stack-bench`](https://github.com/Atlas3DSS/atlas-stack-bench), and [`Atlas3DSS/atlas-anthro-bench`](https://github.com/Atlas3DSS/atlas-anthro-bench).

---

## Target System, Data Provenance & How to Reproduce

### Target System & Dependencies
- **Core Library (`monkey_fleas.py` & `tests/`):** Linux, macOS, or Windows (`x86_64` / `arm64`), Python **3.10 to 3.12**, standard library only (`0` external packages; declared in [`pyproject.toml`](pyproject.toml) and [`requirements.txt`](requirements.txt)).
- **Optional Research Case Scripts (`cases/`):** `g++` with AVX2 (`-O3 -march=native -mrecip=none`) for the C++ single-core benchmark, and PyTorch `>=2.2` + CUDA GPU (`>=16 GB` VRAM) for GPU training cases.

### Data Provenance & Limitations
- **Compression Benchmarks (`axis1` to `axis9`, `KG1` to `KG5`):** Evaluated on standard `enwik7` (`10 MB`) and `enwik8` (`100 MB`) English Wikipedia XML dumps (CC-BY-SA / GFDL) with strictly causal held-out evaluation slices and zero lookahead.
  - *Limitations:* `enwik8` is English Wikipedia XML (rich in markup and repetition); `enwik9` sizes are linear projections without Wikipedia-specific `fx2` dictionaries or full `cmix` mixers.
- **LLM Subspace & `REINFORCE-K` Benchmarks (`Qwen3.5-4B`):** Evaluated on disjoint post-cutoff prose continuations, multi-needle retrieval fixtures (`K=16`), and synthetic arithmetic verification prompts.
  - *Limitations:* Narrow controlled probes verify structural invariants and failure shapes rather than general open-domain chat quality.

### Step-by-Step Offline Reproduction

```bash
git clone https://github.com/Atlas3DSS/monkey-fleas.git
cd monkey-fleas
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
python3 -B -m unittest discover -s tests -p "test_*.py" -v
python3 -B monkey_fleas.py --run-smoke --out smoke_receipt.json
sha256sum -c SHA256SUMS.txt
```

> **License Note for Compression Contests:** This research repository is licensed under `MITNC-1.0` (`LICENSE`). Any standalone executable submitted to an OSI-only benchmark (such as the Hutter Prize) will be dual-released separately under an OSI-approved license (MIT / Apache-2.0) per contest rules.

---

## Full Technical Ledger & Sealed Evidence (Below the Fold)

<details>
<summary><strong>Expand Full 13-Section Empirical Ledger, External Baselines, Cross-Disciplinary Notes & Popped Nogoods</strong></summary>

## Measured Empirical Results & Honest Falsifications (`enwik8`, `100,000,000` Real Wikipedia XML Bytes)

All numbers below come from pre-registered live-CPU (`g++ -O3 -march=native -mrecip=none`, 1 core) and live-GPU (RTX 3090 and RTX PRO 6000 Blackwell) measurements bundled in `evidence/`.

### 1. What Survived vs. What Failed (Confound-Free Matched `3,600`-Step Control, RTX 3090)

| Arm (`65,536` held-out `enwik8` bytes, `3,600` total steps) | Held-Out `bpb` | INT4+zlib Weight Rent | Finding |
|---|---:|---:|---|
| `unified_2p07m_3600steps` (`2.07M` params) | `2.3076` | `1.16 MB` | Converged shared trunk (`XML_TAG = 0.163 bpb`) |
| **`single_380k_3600steps` (1 Monkey Flea, `380K` params)** | **`2.4327`** | **`223 KB`** | `5.46×` smaller (`~7 µs/step` AVX2); beat `2.07M` on `NUMERIC` (`3.095` vs `3.121`) |
| `six_380k_hard_switch` (`600` steps/regime) | `3.4481` | `1.39 MB` | **FALSIFIED:** rigid regime silos starved shared cross-regime representations (`+1.14 bpb` worse; earlier `V1` win was an undertraining confound) |
| `six_380k_soft_relay` | `2.8653` | `1.61 MB` | Still `+0.56 bpb` worse than converged unified |
| **`unified_plus_380k_logpool` (2-Scale Asymmetric Mix)** | **`2.2785`** | `1.38 MB` | **SURVIVED:** `-0.0290 bpb` (`3.63 MB` saved projected on `1 GB` `enwik9` for `+223 KB` rent = **`16.2×` MDL rent ROI**) |

### 2. Instantaneous Shannon-Entropy "Knowing When" Gate ($H(P_{\text{flea}}) \le \tau$, Zero Oracle Leak)

Measured strictly causally *before* observing the target byte (fast `380K` Flea decides whether to cruise solo or wake the `2.07M` trunk):

| Threshold $\tau$ (`bits`) | Trunk Wake Rate | Bytes Handled by Flea Solo | Held-Out `bpb` | $\Delta$ `bpb` vs Always-On `2.07M` |
|---:|---:|---:|---:|---:|
| `0.5` | `84.3%` | **`15.7%`** | `2.3079` | **`+0.000389`** |
| `1.0` | `77.0%` | **`23.0%`** | `2.3125` | **`+0.004967`** |
| `1.5` | `68.6%` | **`31.4%`** | `2.3230` | **`+0.015462`** |
| `2.0` | `58.7%` | `41.3%` | `2.3370` | `+0.029428` |

*(Naive lag-1 surprise gating failed on `enwik8` at `wake_frac = 94.3%` and `+0.093 bpb` loss, proving the gate must use instantaneous predictive entropy $H(P_{\text{flea}})$, not lagged error.)*

### 3. Single-Core AVX2 Hardware Wall & Zero-False-Positive Hard Nogoods (`100M` `enwik8` Bytes)

- **AVX2 INT8 Single-Core Wall (`<= 180 µs/byte` for `50h` on `10^9` bytes):**
  - `250K`: **`4.56 µs`** | `500K`: **`10.45 µs`** | `1M`: **`16.86 µs`** | `2M`: **`40.50 µs`** | `4M`: **`80.75 µs`** | **`6M`: `123.12 µs`** (under wall) | **`12M`: `511.51 µs`** (L3 cache spill cliff).
- **Online Bit-Level Logistic Mixing vs Linear Mixing (`8` identical base context models on `100M` bytes):**
  - Hard-switch `3.620 bpb` | Equal linear `4.625` | Adaptive linear Bayes `3.456` -> **Online logistic `2.625 bpb` (`-0.830 bpb` gain)** -> 6-regime logistic + UTF-8 hard nogood **`2.615 bpb`** (`2.97 µs/byte`).
- **Hard Nogood Audit Across All `100,000,000` Real Bytes:**
  - **UTF-8 Legal-Byte DFA:** **`0` violations** across `100M` bytes; still saved **`523.6 KB` projected on `enwik9`** *on top of* the 8-model online logistic mixer at `0` weight rent.
  - **XML `<` / `>` State Machine (`267,136` tags):** **`0` nested `<` and `0` unmatched `>` anomalies** across all `100M` bytes (because Wikipedia XML escapes prose `<`/`>` as `&lt;`/`&gt;`).
  - **False-Positive Catastrophe Contrast:** A naive ASCII nogood crashed at byte `#9,611` (`85,584` fatal $-\log_2(0) = \infty$ crashes in `10 MB`).

### 4. Plank-Scale Architecture Sweep (`axis5`, RTX PRO 6000 Blackwell, `900` Steps, `80 MB` `enwik8`)

| Arm | Params | `FP` `bpb` | Best PTQ (`INT8`) `bpb` | Rent (`zlib`) | Proj `enwik9` MDL | `G1` `12.5%` Cleave (`cold` vs `rand`) | Verdict |
|---|---:|---:|---:|---:|---:|---|---|
| **`N6_TOK4K_HYBRID_3TO1_2M`** | `4.53M` | **`2.1489`** | **`2.1526`** | `5.55 MB` (`15 KB` dict) | **`274.63 MB`** | n/a | Best `t=0` arm (`-0.856 bpb` vs byte attn) |
| **`N2_BYTE_GRU_RNN_2M`** | `1.97M` | `2.3089` | `2.3147` | `2.06 MB` | `291.39 MB` | n/a | Compact byte baseline |
| **`N3_BYTE_HYBRID_3TO1_2M`** | `3.54M` | `2.3538` | `2.3615` | `3.62 MB` | `298.81 MB` | `+0.0137` vs `+0.1110` PASS | 3:1 hybrid beats pure attn `-0.651 bpb` |
| `N5_TOK4K_ATTN_2M` | `4.52M` | `2.4307` | `2.4313` | `5.57 MB` | `309.48 MB` | `+0.0028` vs `+0.0553` PASS | `15 KB` 4K BPE cuts `-0.574 bpb` |
| `N1_BYTE_TINY_ATTN_2M` | `3.54M` | `3.0048` | `3.0096` | `3.63 MB` | `379.83 MB` | `+0.0042` vs `+0.0987` PASS | Vanilla byte attention baseline |
| `N4_BYTE_SPARSE_MOE_8X` | `4.23M` | `3.2726` | `3.2788` | `4.36 MB` | `414.21 MB` | n/a | **FALSIFIED:** pays 8x expert rent, worse loss |
| `N8_BYTE_ATTN_6M_SCALE` | `11.70M` | `3.8388` | `3.8474` | `11.88 MB` | `492.80 MB` | `-0.0002` vs `+0.0578` PASS | Under-trained at 900 steps + L3 spill cliff |
| `N7_BYTE_RESIDUAL_O1` | `3.61M` | `3.8674` | `3.8724` | `3.76 MB` | `487.81 MB` | n/a | **FALSIFIED:** naive static O1 logit add breaks training |

- **PTQ Cliff Across `8/8` Arms:** Naive post-training quantization at `INT4` degraded held-out loss by `+0.76` to `+2.14 bpb` (`INT3`/`INT2`/`E8_b2` collapsed `+2.6` to `+41.7 bpb`). `INT8` won `8/8` PTQ arms (`+0.0006` to `+0.0086 bpb`), proving QAT is mandatory below 8 bits.
- **`G1` Cold-Tail Cleaving Note:** `12.5%` cold-tail cleaving passed `< 0.015 bpb` on `4/4` applicable arms at `900` steps (`8x` to `23x` cleaner than random null), but remains flagged for re-verification after full multi-hundred-epoch convergence where superposition density rises.

### 5. STE-QAT vs. Zero-Rent Causal Online Adaptation (`axis7`, `1.50M` GRU, `131,072`-Byte Held-Out Stream)

Bundled in [`evidence/axis7_qat_vs_online_adapt_blackwell.json`](evidence/axis7_qat_vs_online_adapt_blackwell.json) (`sha256=d253c07c...`):

| Precision | Weight Rent (`zlib`) | Frozen `bpb` | Zero-Rent Causal Online Adapt `bpb` | Online Gain (`0 B` extra rent) |
|---|---:|---:|---:|---:|
| `FP32` (`FP16` packed) | `2.77 MB` | `1.9156` | **`1.8219`** (`lr=0.08`) | **`-0.0937 bpb`** (`~11.7 MB` proj. `enwik9`) |
| **`INT4` (per-channel STE-QAT)** | **`803 KB`** | `1.9637` (PTQ `1.9508`) | **`1.8478`** (`lr=0.05`) | **`-0.1159 bpb`** (beats `FP32` frozen at `3.4x` less rent) |
| `INT3` (STE-QAT) | `564 KB` | `2.2512` (PTQ `2.1193`) | `1.9497` (`lr=0.05`) | `-0.3015 bpb` recovery |
| `INT2` (STE-QAT) | `275 KB` | `10.3503` (PTQ `4.8645`) | `3.6581` (`lr=0.05`) | **FALSIFIED:** collapses without learned ParetoQ grids |

### 6. External Baseline Comparison (`fx2-cmix-T`, `cmix-obias`, `fx2-cmix`) & Unsealed Convergence

Prior to opening the July 2026 Hutter Prize winner writeup, `axis1234`, `axis5`, `axis6_v2`, and `axis7` were executed blind. Comparing our blind findings against three verified external `enwik9` baselines (hardware and workload differences labeled):

| External System (`enwik9`, `10^9` B, 1 x86 core, `<=10 GB` RAM, `<=50h`) | Total `S` (bytes) | `bpb` | Architecture Summary |
|---|---:|---:|---|
| **`fx2-cmix-T`** (Ivanov, 2026-07-24, `astOwOlfo/fx2-cmix-transformer-v1`) | `100,424,672` | `0.8034` | `2024 fx2-cmix` + offline `6M` byte Transformer (`75%` Kimi Linear / `25%` sliding-window `1024` attn, modified ParetoQ symmetric `-7..7` `INT4` per-input-channel weights `2.9 MB x 2 = 5.9 MB`, `INT8` AVX2 `VPMADDUBSW`, `PPMD` input features, `-mrecip=none`, trained 26h on 8x RTX 5090) |
| `cmix-obias` (Freelan, 2026-07-19) | `108,521,870` | `0.8682` | `cmix-lex` + online bias/statistical context mixing upgrades |
| `fx2-cmix` (Orav & Knoll, 2024-09-03) | `110,793,128` | `0.8863` | Wikipedia preprocessor + statistical context models + `0.4M` online FP32 LSTM |

**Independent blind convergences (`5/5`):** (1) `6M` AVX2 `INT8` single-core knee (`123 us/B` vs `511 us/B` at `12M`); (2) `75%` linear/recurrent + `25%` local attention ratio; (3) per-input-channel symmetric `INT4` QAT + `INT8` activations; (4) `-mrecip=none` to prevent 1-ULP Intel/AMD arithmetic-decoder drift; (5) feeding context probabilities as model inputs instead of adding raw logits (`N7` falsified).

**Five open engineering seams for next-generation Monkey Fleas and compression research:**
1. Orthogonal `cmix-lex` + `cmix-obias` base upgrades (`~2.27 MB` not merged into `fx2-cmix-T`).
2. Zero-rent causal test-time online head/adapter updates (`axis7`: `-0.094` to `-0.116 bpb`, `0 B` double-rent weight cost).
3. Instantaneous-entropy gating of stateless MLP/readout blocks (`axis6_v2`: `23%` to `31%` skip while keeping recurrent state synchronized).
4. Entropy-coded weight packing (`rANS`/Huffman over `-7..7` + layer-wise mixed precision), which receives `2x` score leverage under `S = |comp| + |decomp| + |archive|`.
5. Two-scale asymmetric log-pooling (`16.2x` MDL ROI) and compact subword-byte hybrids (`15 KB` 4K BPE cut `-0.205 bpb` in `axis5`).

### 7. Five-Seam `fx2-cmix-T`-Class Benchmark (`axis8`, `6.70M` Muon + `INT4` QAT, RTX PRO 6000 Blackwell)

Bundled in [`evidence/axis8_fx2_flea_seams_blackwell.json`](evidence/axis8_fx2_flea_seams_blackwell.json) (`6,695,424` params, `75%` recurrent / `25%` local attention, ReLU^2, QK-norm, Muon optimizer, per-input-channel symmetric `-7..7` `INT4` QAT, `195.8s`):

| Seam Tested | Held-Out Stream (`131,072` B) | Projected `enwik9` Impact | Verdict |
|---|---:|---:|---|
| `S0` Frozen `INT4` (`-7..7` flat `3.81 bpw`) | `1.6112 bpb` (beat `FP` `1.6263`) | `6.61 MB` `2x` double-rent | Baseline |
| **`S3` Weight Entropy Coding (`rANS` / `lzma`)** | **`1.6112 bpb` (`0` prediction loss)** | **`-1.492 MB` (`rANS`) / `-1.043 MB` (`lzma`) `2x` rent** | **SURVIVED (`>1%` solo, `0` decode FLOPs)** |
| **`S1` Zero-Rent Online Fast-Weight Head** | **`1.5737 bpb` (`lr=0.10`)** | **`-4.684 MB` (`0 B` extra rent)** | **SURVIVED (`4.7x` the `1%` bar)** |
| `S5` Converged `G1` `12.5%` MLP Cleave | `1.7609` vs `1.6333` (`+0.128 bpb`) | Worse than random null (`+0.106`) | **FALSIFIED:** `axis5` pass was under-training confound; `0.8B` capacity floor holds |
| `S2` Untrained Mid-Trunk MLP Hard Skip | `2.031` to `2.492 bpb` (`+0.42` to `+0.88`) | Residual norm corruption | **FALSIFIED:** gate between *separate calibrated* Fleas, never zero untrained mid-layers |
| `S4` Post-Hoc Mixed `INT3` MLP | `1.870` frozen / `1.774` online | `-0.86 MB` rent vs `+20 MB` loss | **FALSIFIED:** requires explicit `INT3` QAT |

### 8. Very-Small Flea Riding on Two Real Hosts (`pvft_flea_on_host_vl_gram_01.json`, `117.6s`, Blackwell)

Bundled in [`evidence/pvft_flea_on_host_vl_gram_01.json`](evidence/pvft_flea_on_host_vl_gram_01.json):

- **Track 2 (`K3` PASS: `105.7 KB` Flea on `O(1)` Verified-Ledger + n-gram `enwik8` Host):** Host-only scored `4.3183 bpb`; `104.7 KB` Flea-alone scored `2.5308 bpb` frozen (`2.3661 bpb` online); riding **`105.7 KB` Flea on the `VL + n-gram` Host (`+1.0 KB` weights, learned `vl_alpha = 2.748`)** dropped to **`2.2457 bpb` frozen (`-0.2851 bpb` = `35.6 MB` saved)** and **`2.1459 bpb` online (`-0.2202 bpb` = `27.5 MB` saved)**, matching our `4.53M` standalone model at `42x` less weight rent.
- **Track 1 (`K1`/`K2` FALSIFIED on `Qwen3.5-4B` Host, `4,047` post-cutoff Dec 2026 tokens):** `<10 KB` `L0` VL+Gram Fleas did not beat static global tile frequency (`L0: 0.703 vs 0.711`, `L15: 0.891 vs 0.894`, `L31: 0.969 vs 0.971`) or predict deep Host surprise (`VL AUC 0.5815`, `Gram 0.5630`, `VL+Gram 0.5536`). Measuring `L15`/`L31` top-8 tile stationarity directly (`89.4%` to `97.1%` static) explains why static `G1` Half-DMA socket maps work without a per-token tile router, and confirms entropy gating requires a calibrated predictive Flea rather than a raw `L0` probe.

### 9. Real Bit-Exact rANS Codec & Deterministic Integer Online Head (`axis9`, RTX 3090)

Bundled in [`evidence/axis9_real_rans_fixedpoint_online.json`](evidence/axis9_real_rans_fixedpoint_online.json):

- **Real Bit-Exact 32-Bit rANS Round-Trip (`1,392,640` `-7..7` weights):** `orig_sha256 == decoded_sha256` (`ac6a28c2...`, **`0`-bit diff verified**); achieved **`3.0251 bpw`** vs `3.0249 bpw` Shannon entropy (**`0.007%` overhead**), `0.287s` encode / `0.217s` decode in pure Python, saving **`306,990 B`** `2x` double-rent (**`1.474 MB`** scaled to `6.68M` weights).
- **Deterministic Fixed-Point (`Q16.16`) Online Head & Floor-Shift Bias Nogood:** Frozen `INT4` scored `1.9662 bpb`; FP32 online SGD hit `1.8141 bpb` (`-0.1521 bpb`); pure integer `shift_3` hit **`1.9425 bpb` (`-0.0237 bpb`, bit-exact replay verified)**, while `shift_4` to `shift_6` regressed (`2.027` to `2.505 bpb`). Root cause isolated: arithmetic right shift (`>>`) floors toward negative infinity (`(-1) >> k == -1` vs `(+1) >> k == 0`), injecting a systematic positive weight drift at small step sizes. Symmetric rounding or error-feedback accumulators are required before integer online SGD matches FP32.
- **Sutton-Limit Exact `VL` Profile (`299,991` held-out bytes):** `19.71%` of bytes had an exact causal `>=8`-byte match at `77.91%` exact next-byte accuracy.

### 10. Deterministic Binary `PASS`/`FLOP` Grav Boots & Host-ATC Evaluation (`pvft_grav_boots_and_atc_01_results.json`, `0444` Pre-Reg `8c39ab54`)

Bundled in [`evidence/PREREG_GRAV_BOOTS_AND_ATC_01.json`](evidence/PREREG_GRAV_BOOTS_AND_ATC_01.json) and [`evidence/pvft_grav_boots_and_atc_01_results.json`](evidence/pvft_grav_boots_and_atc_01_results.json) (`200,000`-byte multi-seam stream + `1%` deterministic 64-byte `10`-sigma hostile bursts every `4096` B, RTX PRO 6000 Blackwell):

| Pre-Registered Binary Kill Gate | Measured Result | Verdict |
|---|---|---|
| **`KG1_Q16_32_EF_PARITY`** | Deterministic integer **Q16.32 Error-Feedback (`EF`) carry** hit **`1.7336 bpb`** vs FP32 online SGD `1.7296 bpb` (`|diff| = 0.0040 <= 0.005`), **`-0.1379 bpb`** (`17.24 MB` proj. `enwik9`) vs frozen `INT4` (`1.8715`), `0`-bit SHA-256 replay verified | **`PASS`** |
| `KG2_TETHER_AND_EPSILON_MOD` | Surprisal-gated `epsilon`-Mod tether cut hostile mean `bpb` (`1.8792` vs `1.9118` unbooted = `-0.0326 bpb` / `4.08 MB`) and `p95` (`2.768` vs `2.852`), and cut unrecovered episodes (`133 -> 78`, fixed tether `64`), but failed strict `0`-episode and `1%`-pure-noise `p99` (`11.40` vs `10.82`) gates | **`FLOP`** |
| `KG3_SAR_RIDGE_OFF_AND_FROBENIUS` | Hard ATC `SINGULARITY` reset (`274` resets to `W0`) drove unrecovered episodes to **`0`**, but over-resetting discarded good local article memory (`1.9393` vs `1.8792` smooth tether) | **`FLOP`** |
| `KG4_POLARITY_LOCK_ABLATION` | Antipodal cosine lock (`cos(w_t, w_0) >= 0`) triggered `0/3,124` steps (`chatter = 0.0`, byte-identical SHA-256 to `{Tether+Frobenius+SAR}`); redundant dead weight once Frobenius clamp is active | **`FLOP`** |
| `KG5_HOST_ATC_4STATE_CLOSED_LOOP` | `0` unrecovered episodes and `18.81% >= 15%` Sutton-Limit `CRUISE` skip, but hard-reset mean `bpb` (`1.9393`) trailed unbooted (`1.9118`) | **`FLOP`** |

**Popped nogoods locked permanently:** (1) Replace floor-shifted integer SGD with **Q16.32 EF carry** (`PASS`, `0.004 bpb` from FP32, bit-exact across CPUs); (2) **Kill Antipodal Polarity Lock** (`0` activations under Frobenius clamp); (3) **Kill hair-trigger hard `W=W0` ATC resets** (use smooth `epsilon`-modification / `Dynamic Eval` tether, which beat unbooted by `-0.0326 bpb` on the hostile stream).

### 11. Architectural Synthesis: Two Flea Species & Host-as-ATC Radar

Empirical results across `axis1` through `axis9` separate two distinct sub-megabyte Flea species riding on a Host (spanning the deterministic **Sutton Limit** to the calibrated probabilistic **Monkey Bound**):

1. **Manifold Flea (offline-trained, rANS-packed `INT4`):** Separate calibrated subspace predictor (`223 KB` to `2.56 MB`) that cruises solo on low-entropy spans (`axis6_v2`) or log-pools with the Host (`16.2x` MDL ROI).
2. **Microkernel Flea (`0 B` weight rent):** Exact `O(1)` Verified-Ledger / DFA / n-gram rules paired with causal online fast-weights (`axis8 S1`, `Track 2 K3`) that track local flat-map residuals.
3. **Host as Air Traffic Controller (2-bit trajectory classification):** `00 CRUISE` (Flea runs solo within Sutton Limit to Monkey Bound), `01 SINGULARITY` (trapped basin / loop: evict Flea and log exact nogood in VL), `10 RIDGE-OFF` (surprisal / Gram-drift spike across a seam: wake Host and fetch local flat map), `11 GOLD` (verified lower-MDL shortcut: promote into Verified Ledger).

### 12. Compound-Token Prefill Subspace-Partial KV Shadowing (`PVFT-SUBSPACE-PARTIAL-SHADOW-01`, `0444` Pre-Reg `338d9074`)

Bundled in [`evidence/PREREG_SUBSPACE_PARTIAL_SHADOW_01.json`](evidence/PREREG_SUBSPACE_PARTIAL_SHADOW_01.json) and [`evidence/pvft_subspace_partial_shadow_01_results.json`](evidence/pvft_subspace_partial_shadow_01_results.json) (`Qwen3.5-4B`, `24` GDN layers intact, `8` `TOCK` attention layers compressed strictly to `<= 25.0%` net KV bytes including all bitmasks/metadata, `12` post-cutoff prose continuations + `32` `K=16` multi-needle queries, RTX PRO 6000 Blackwell, `109.1s`):

| Arm (`8` `TOCK` Attention Layers) | Net KV Bytes/Head/Tok | `%` of BF16 | Prose NLL (`nats`) | `K=16` Multi-Needle Exact Recall |
|---|---:|---:|---:|---:|
| `REF_BF16_100PCT` (Full reference) | `1024.0` | `100.0%` | `1.9281` | `13/32` (`40.6%`) |
| **`BASE1_DENSE_INT4_25PCT` (Zero-sparsity floor)** | **`256.0`** | **`25.0%`** | **`1.9293`** | **`13/32` (`40.6%`)** |
| `BASE2_WHOLE_TOKEN_25PCT` (Whole-token eviction) | `256.0` | `25.0%` | `2.1117` | `0/32` (`0.0%`) |
| `BASE3_THINK_STATIC_PAIR_K25_VINT4` (Head-static `K25`) | `256.0` | `25.0%` | `2.4349` | `0/32` (`0.0%`) |
| **`CAND_A_RESIDUAL_PARTIAL_SHADOW_25PCT`** | `256.0` | `25.0%` | `1.9529` | **`12/32` (`37.5%`)** |
| **`CAND_B_VL_PARTIAL_CHANGE_ADAPTIVE_25PCT`** | **`244.6`** | **`23.9%`** | `1.9768` | **`13/32` (`40.6%`, `100%` of BF16)** |

- **Binary Kill-Gate Verdicts:** **`G3_SUBSPACE_PARTIAL_BEATS_WHOLE_TOKEN_EVICTION` = `PASS`** (`+37.5` to `+40.6` pp recall and `-0.135` to `-0.159` nats over whole-token `25%` eviction and `ThinK`, confirming tokens behave as compound subspace objects rather than indivisible atoms). **`G1`, `G2`, `G4` = `FLOP`** because post-hoc shadowing on a frozen flat-tokenized host still trailed `BASE1 Dense Uniform INT4` (`1.9293` nats, `13/32`) on prose NLL.
- **Architectural Consequence:** Beating the `Dense Uniform INT4` floor requires building the paired flat + manifold-aware (`either`/`or`/`nor`) charge/spin tokenizer and `<= 4` fractionalized lens hierarchy from the ground up rather than retrofitting a flat host. See [`ARCHITECTURE_INVERTED_PYRAMID.md`](ARCHITECTURE_INVERTED_PYRAMID.md) for the canonical specification and the three open kill gates.

---

## Cross-Disciplinary Meaning: "Knowing When" Across ML, Anthropology, IR, Political Science & Economics

*Epistemic boundary: analogies across disciplines are stated strictly as structural decision-theoretic implications, never biological or social determinism.*

1. **Machine Learning & Lossless Compression (`enwik8` / `enwik9` MDL):**
   - **High-info / low-entropy regions ($H(P_{\text{flea}}) \le \tau$):** Deterministic hard-nogood DFAs (`UTF-8`, escaped XML) + a `223 KB` Flea cruise solo with near-zero loss (`+0.0004` to `+0.015 bpb`), avoiding both the `180 µs/byte` single-core wall and low-env mixing drag.
   - **Low-info / sparse-tangent seams ($H(P_{\text{flea}}) > \tau$):** Dual opposite of hard nogoods, pinpointing *exactly where* to wake the shared trunk, fetch local article context (`PVS` / local flat map), or deploy a cheap local greedy scout to discover new constraints and project back onto a clean discrete grid.
2. **Anthropology & Cross-Cultural Linguistics (`01_anthropology_linguistics/`):**
   - Under bounded attention (Simon 1955; Cowan 2001) and historical particularism (Boas; Geertz 1973), no global smooth prior covers local cultural flat maps. An entropy spike marks **where global extrapolation must stop**, forcing abstention and retrieval of verbatim local primary sources under community custody.
3. **International Relations & Political Science / Policy (`03_international_relations/`, `04_political_science_policy/`):**
   - **Knowing where to make policy (and where not to):** Blanket global rules applied to low-entropy, self-consistent local equilibria add administrative drag (analogous to the `-0.178 bpb` low-env dilution measured on `enwik7`). Lightweight local diagnostic monitors identify the exact **high-entropy jurisdictional or treaty seams** where rules collide and break, showing policymakers *where* targeted statutory or diplomatic intervention is needed and *why* existing boundaries are fracturing.
4. **Microeconomics (`05_business_microeconomics/`):**
   - **MDL Carrying Cost (`rent_roi_x`):** Every unit of model or institutional overhead pays continuous rent inside total description length and survives only when its uncertainty reduction exceeds its carrying cost (`16.2×` ROI for the `223 KB` Flea log-pool; rigid 6-silo fragmentation falsified).

---

## 13. Pre-Registered Optical-Flea DiT/ViT/VAE/TE Molt & Decomposed Ephemeral Learning

Locked in [`evidence/PREREG_OPTICAL_FLEA_DIT_SUBPIXEL_POLARIZER_01.json`](evidence/PREREG_OPTICAL_FLEA_DIT_SUBPIXEL_POLARIZER_01.json) (`status: PRE_REGISTERED_UNRUN`, `S=0` until measured on silicon):

- **Arbitrary Molt/Bolt Sparse-to-Coarse Ratchet:** Bolts onto entry/exit or molts at arbitrary DiT/ViT/VAE/TE layers combining `AREX-C` (`arXiv:2610.03483`) + `PHASE` Helmholtz (`arXiv:2609.37609`) smooth bulk, `4x` factorized inverted-foveation subpixel micro-LED projections (`vec4`), 3-regime Interferometric Monkey Fleas (`Sonar Array [M20 calibrated ROC] -> Free-Bounce constructive +0 / destructive +pi null steering -> Sparse Jumpers`), per-step `4x4` Mueller polarizer/gamut sink, and `O(sqrt(N))` harmonic seam inpainting (`Burt & Adelson 1983`; `Masnou & Morel 1998`).
- **Dynamic Dictionary Randomness Bound (`arXiv:2612.15100`):** Per Yingchareonthawornchai & Zuzic (Dec 2026, Lean-verified), deterministic `O(1)` dynamic dictionaries in `O(N)` space are impossible for intermediate key lengths. Waking static tables stay deterministic `O(1)` (`FKS 1984` / `<=16`-bit short keys); dynamic online Flea/VL inserts use logged-seed salted randomized hashing (replay-deterministic given the PRNG seed) with deterministic static rebuilds deferred offline to Dreamtime.
- **Decomposed Ephemeral Learning (`REINFORCE-K`: POPPED NOGOOD, `0/3 FLOP`, `evidence/pvft_reinforce_k_flea_01_results.json`):** Tested live on `Qwen3.5-4B` (`28 KB` 4-bit Flea, V100-32GB, `PREREG_REINFORCE_K_FLEA_01.json`). KL-tethered `REINFORCE-K` collapsed to `0/8` unseen exact (`KL = 0.9114`, degenerate Unicode token loop), losing to both same-budget SFT Flea (`5/8` unseen exact, `KL = 0.3265`) and untethered REINFORCE (`3/8`, `KL = 0.1199`). Locked as popped nogood: do not use KL-tethered `REINFORCE-K` on tiny 28 KB Fleas.
- **Survivor-Gated Phase 0 / Phase 0.5:** Only primitives surviving silicon kill-gates (`K1` to `K6`) promote into `atlas-ingine` adapters, non-monolithic manifold-aware quants across served LLMs/TEs/DiTs/ViTs/VAEs/Audio, end-to-end benchmarks, and first-class Omni UX/docs.

---

## Quickstart & Verification

```bash
python3 -B monkey_fleas.py --run-smoke --out smoke_receipt.json
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
sha256sum -c SHA256SUMS.txt
```

</details>
