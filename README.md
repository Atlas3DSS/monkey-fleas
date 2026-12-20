# Monkey Fleas (`monkey-fleas`)

SPDX-License-Identifier: LicenseRef-MITNC-1.0

Plank-scale (`~250K`–`400K` parameter, `~220 KB` INT4+zlib, `~4`–`10 µs/step` on a single AVX2 CPU core) deterministic micromachines built for **"knowing when"** — detecting where routine low-entropy rules hold, where local context is missing, where to wake expensive global compute, and where to project noisy continuous seams back onto a discrete non-noisy grid.

- **Sister Thesis Archive:** [`Atlas3DSS/unlv-masters-thesis`](https://github.com/Atlas3DSS/unlv-masters-thesis) (`01_`–`06_`)
- **Full-Stack Evaluation Harness:** [`Atlas3DSS/atlas-stack-bench`](https://github.com/Atlas3DSS/atlas-stack-bench)
- **Anthropology Kaggle Benchmark:** [`Atlas3DSS/atlas-anthro-bench`](https://github.com/Atlas3DSS/atlas-anthro-bench)

> **License Note for Compression Contests:** This research repository is licensed under `MITNC-1.0` (`LICENSE`). Any standalone executable submitted to an OSI-only benchmark (such as the Hutter Prize) must be published separately under an OSI-approved license (e.g., MIT or Apache-2.0) per contest rules.

---

## Measured Empirical Results & Honest Falsifications (`enwik8`, `100,000,000` Real Wikipedia XML Bytes)

All numbers below come from pre-registered live-CPU (`g++ -O3 -march=native -mrecip=none`, 1 core) and live-GPU (RTX 3090, matched `3,600`-step budget) measurements bundled in `evidence/`.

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

*(Naive lag-1 surprise gating failed on `enwik8` — `wake_frac = 94.3%` at `+0.093 bpb` loss — proving the gate must use instantaneous predictive entropy $H(P_{\text{flea}})$, not lagged error.)*

### 3. Single-Core AVX2 Hardware Wall & Zero-False-Positive Hard Nogoods (`100M` `enwik8` Bytes)

- **AVX2 INT8 Single-Core Wall (`<= 180 µs/byte` for `50h` on `10^9` bytes):**
  - `250K`: **`4.56 µs`** | `500K`: **`10.45 µs`** | `1M`: **`16.86 µs`** | `2M`: **`40.50 µs`** | `4M`: **`80.75 µs`** | **`6M`: `123.12 µs`** (under wall) | **`12M`: `511.51 µs`** (L3 cache spill cliff).
- **Online Bit-Level Logistic Mixing vs Linear Mixing (`8` identical base context models on `100M` bytes):**
  - Hard-switch `3.620 bpb` | Equal linear `4.625` | Adaptive linear Bayes `3.456` -> **Online logistic `2.625 bpb` (`-0.830 bpb` gain)** -> 6-regime logistic + UTF-8 hard nogood **`2.615 bpb`** (`2.97 µs/byte`).
- **Hard Nogood Audit Across All `100,000,000` Real Bytes:**
  - **UTF-8 Legal-Byte DFA:** **`0` violations** across `100M` bytes; still saved **`523.6 KB` projected on `enwik9`** *on top of* the 8-model online logistic mixer at `0` weight rent.
  - **XML `<` / `>` State Machine (`267,136` tags):** **`0` nested `<` and `0` unmatched `>` anomalies** across all `100M` bytes (because Wikipedia XML escapes prose `<`/`>` as `&lt;`/`&gt;`).
  - **False-Positive Catastrophe Contrast:** A naive ASCII nogood crashed at byte `#9,611` (`85,584` fatal $-\log_2(0) = \infty$ crashes in `10 MB`).

---

## Cross-Disciplinary Meaning: "Knowing When" Across ML, Anthropology, IR, Political Science & Economics

*Epistemic boundary: analogies across disciplines are stated strictly as structural decision-theoretic implications, never biological or social determinism.*

1. **Machine Learning & Lossless Compression (`enwik8` / `enwik9` MDL):**
   - **High-info / low-entropy regions ($H(P_{\text{flea}}) \le \tau$):** Deterministic hard-nogood DFAs (`UTF-8`, escaped XML) + a `223 KB` Flea cruise solo with near-zero loss (`+0.0004`–`+0.015 bpb`), avoiding both the `180 µs/byte` single-core wall and low-env mixing drag.
   - **Low-info / sparse-tangent seams ($H(P_{\text{flea}}) > \tau$):** Dual opposite of hard nogoods — pinpoints *exactly where* to wake the shared trunk, fetch local article context (`PVS` / local flat map), or deploy a cheap local greedy scout to discover new constraints and project back onto a clean discrete grid.
2. **Anthropology & Cross-Cultural Linguistics (`01_anthropology_linguistics/`):**
   - Under bounded attention (Simon 1955; Cowan 2001) and historical particularism (Boas; Geertz 1973), no global smooth prior covers local cultural flat maps. An entropy spike marks **where global extrapolation must stop**, forcing abstention and retrieval of verbatim local primary sources under community custody.
3. **International Relations & Political Science / Policy (`03_international_relations/`, `04_political_science_policy/`):**
   - **Knowing where to make policy (and where not to):** Blanket global rules applied to low-entropy, self-consistent local equilibria add administrative drag (analogous to the `-0.178 bpb` low-env dilution measured on `enwik7`). Lightweight local diagnostic monitors identify the exact **high-entropy jurisdictional or treaty seams** where rules collide and break — showing policymakers *where* targeted statutory or diplomatic intervention is needed and *why* existing boundaries are fracturing.
4. **Microeconomics (`05_business_microeconomics/`):**
   - **MDL Carrying Cost (`rent_roi_x`):** Every unit of model or institutional overhead pays continuous rent inside total description length and survives only when its uncertainty reduction exceeds its carrying cost (`16.2×` ROI for the `223 KB` Flea log-pool; rigid 6-silo fragmentation falsified).

---

## Quickstart & Verification

```bash
python3 -B monkey_fleas.py --run-smoke --out smoke_receipt.json
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
sha256sum -c SHA256SUMS.txt
```
