# E1b pre-registration — Part A (protocol), EXTRACT

**This is an extract, not the locked document.** The full locked pre-registration also contains a private section (and a change history), so this extract cannot be checked against the lock hash.
- Lock: the SHA-256 of `locks/E1b-MANIFEST.sha256` is `c00b52bfb9788d90e1703d31bd5076b135fe35fbf56632917d7975b71a22cc89`; `locks/E1b-MANIFEST.sha256.ots` is its OpenTimestamps proof.
- The manifest lists the harness files, which can be checked byte for byte (see README). Its other lines (the full pre-registration, and for E1b the SLP paper) cannot be checked from this release; the SLP PDF can be downloaded from arXiv and checked.
- Passages are redacted only where marked `[redacted in this extract: …]`; the text is otherwise verbatim.

---

## Part A — Protocol

### A1. Question

E1 found that a static, shift-only integer recipe with function-preserving rotations (R4) reaches 0.931 teacher-forced top-1 agreement with the float model. The same recipe without rotations (R3) reaches 0.188. E1b asks five questions:
1. **Ablation:** which of R4's three components produces the rescue?
2. **Mechanism:** is R3's failure caused by the reciprocal-RMS statistic being computed from a residual truncated with one per-tensor shift (E1 report, explanation E-d)?
3. **Per-token scales:** does R4 with per-token power-of-two activation exponents, at the same bit widths, reach ≥ 0.97?
4. **Width:** does R4 with every width raised by 2 or by 6 bits reach ≥ 0.97?
5. **Residual width:** does R4 with only the residual stream widened, to 24 or 28 bits, gain fidelity? A10 explains the motivation.

E1b also adds a language-modelling quality metric on held-out natural text, and closes two diagnostic gaps left by E1: the residual-add sum before saturation, and per-layer bounds.

### A2. Model, reference, gate

**Model:** the same as E1, TinyLlama-1.1B-Chat-v1.0.
- Commit `fe8a4ea1ffedaf415f4da2f062534de366a451e6`.
- `model.safetensors` SHA-256 `6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933`.
- Same file list and the same git blob-id checks. `tokenizer.json` is `a6e931b92caff4c79c5c56282f1e89569a0ae558`, re-checked on 2026-11-26.

**Software:** the same pinned versions as E1 (Python 3.13 via `uv`, `numpy==2.5.5`, `tokenizers==0.23.3`; gate only: `torch==2.15.0+cpu`, `transformers==5.24.1`).

**Gate:** E1's A2 gate is re-run unchanged, with the same three verdicts, the same log and the same `--require-gate` rule.

**Reference:** regenerated on the run machine by the same code (free-running greedy decoding, then the teacher-forced pass). Then:
- **The runner checks it against E1's reference** (`--expect-reference-sha256`). These are SHA-256 hashes of the arrays as int64 (token ids) or float64 (log-probabilities):

  | Array | SHA-256 |
  |---|---|
  | `gen_ref` | `750ff13042eebc4ae6d14fa535c9fe8842905cf72c8271cf9200efb6fc3f2598` |
  | `tf_ref` | `750ff13042eebc4ae6d14fa535c9fe8842905cf72c8271cf9200efb6fc3f2598` (equal to `gen_ref`; E1's C0b = 1.000) |
  | `tf_top5_ref` | `45aaa85ab1ca672ca25843960533ac412680cc2f6908c5bb4a7d2c012b7e2ad7` |
  | `tf_logp_ref_token` | `ecce4d0bd2599052994c0c90d89cbe0c563cf40e1d70f157438016be7302f75a` |

- **A mismatch is recorded as a deviation, and the run continues against its own reference.** Every decision in E1b is internal, comparing each arm with the controls run in E1b, so nothing depends on matching E1.
- **New:** the reference also scores the held-out set (A3b).

### A3. Inputs

**a. Prompt set:** E1's `prompts_e1.json`, SHA-256 `2fbb448a1be1d20b9702e716b300f34aa776a49ba795f8fb7b4712b43f82f98c`. That means the same 128 prompts (48 prose, 40 chat, 40 code), the same natural calibration set (16 × 256 tokens), and the same 128-token reference continuations.

**b. Held-out quality set (new; fixed and hashed before the lock).**
- **File:** `heldout_e1b.json`, SHA-256 **`94ed6f7f8cb27947b48747c8e2e4ed2b72b9d7855c74a946c82a865063e4bd4f`**. Enforced with `--expect-heldout-sha256`.
- **Builder:** `qfid/heldout.py`, seed 20261126. It stores texts only and was built twice with identical hashes.
- **Size:** 32 windows, each scored as BOS + 255 tokens, giving 8,160 scored next-token predictions, all of natural text.
- **Prose (16 windows):** 2 from each of the 8 Gutenberg books the prompt set does not use for calibration (`chesterton-thursday`, `edgeworth-parents`, `melville-moby_dick`, `milton-paradise`, `shakespeare-caesar`, `shakespeare-hamlet`, `shakespeare-macbeth`, `whitman-leaves`). They come from fractions 0.91–0.97 of each book, at least 3,000 characters apart.
- **Code (16 windows):** one each from 16 CPython standard-library modules not used by the prompts or calibration: `_osx_support`, `_pyio`, `argparse`, `base64`, `compileall`, `configparser`, `difflib`, `heapq`, `inspect`, `mailbox`, `pdb`, `pickletools`, `platform`, `shutil`, `tarfile`, `threading`.
  - Each window starts at a top-level `def` or `class`.
  - The source is CPython 3.13.6; the SHA-256 of each source file is in the JSON.
- **No chat domain.** The held-out set has no chat-template text. Quality on chat-formatted input is measured only through the prompt set's 40 chat prompts, by agreement, not NLL.
- **Disjointness:** an independent check (`verify()`) locates every prompt, calibration and held-out passage in its source and raises on any overlap. Result: 0 overlaps. The test plants an overlap and checks that it is caught.
- **Token counts:** with the pinned tokenizer, every window has 764–1,120 tokens, so all 255 are available.
- **Licences:** public domain (Gutenberg); PSF License (CPython).

### A4. Metrics

**Primary: teacher-forced top-1 agreement.** Exactly E1's A4 definition: 128 prompts × 128 positions against the reference's continuation. Reported as the mean, a 95 % bootstrap CI over prompts (10,000 resamples, seed 12345), the spread and the per-domain means.

**Quality: held-out NLL difference.**
- **Per window:** NLL_config − NLL_reference, in nats per token, where NLL is the mean of −log p(true next token) over the 255 scored positions.
- **Log-probabilities:** from the real-valued logits, using the recipe's logit scale, which is per token when the final norm has per-token exponents; computed in float64.
- **Reported:** mean and paired 95 % bootstrap CI over the 32 windows (as above); per domain; the perplexity ratio exp(mean difference); the reference's own NLL.
- **Why natural text:** a log-prob delta on the reference's own greedy tokens (E1's descriptive metric) is measured on tokens the reference ranked first, so it largely re-measures agreement.

**On the held-out set, descriptive only (for comparison with A10):**
- argmax agreement with the reference at the same 8,160 positions (mean per window, CI as above);
- top-5 overlap;
- true-token top-1 accuracy, for both models.

**On the prompts, descriptive only** (as E1): top-5 overlap and the reference-token log-prob delta.

**Not measured:** E1b runs teacher-forced only (`--tf-only`), so it has no free-running decoding, exact match or first-divergence position.

### A5. Configurations

**Base recipe.** Every integer arm is E1's family S (`qfid/static_int.py`, `StaticRecipe`) with the E1 defaults unless stated:
- weights per-output-channel, 10 bits (down projection 9);
- activations 10 bits, per-tensor, static;
- residual 20 bits;
- q/k after RoPE 12 bits; RoPE tables 12 bits;
- probabilities 12 bits; exp table 4,096 entries at 2^-8;
- RMS statistic on the residual truncated to 10 bits; reciprocal RMS with a 9-bit mantissa;
- natural calibration.

**R4's three components** (E1 A5):
- **F:** RMSNorm gains folded into the following projections.
- **H:** a randomised 2,048-point Hadamard rotation of the residual stream, seed 0, fused into the weights.
- **B:** a 512-point block-Hadamard on the down-projection input. It runs online on activations, with its 1/512 normalisation fused into the down weights.

| # | Runner name | Definition | Tests |
|---|---|---|---|
| 1 | `R4_safe_rot` (`R4c`) | R4 exactly as E1 (F+H+B) | control; must reproduce E1 per prompt |
| 2 | `R3_safe` (`R3c`) | R3 exactly as E1 | control; must reproduce E1 per prompt |
| 3 | `A_F` | R3 + F | component F |
| 4 | `A_FH` | R3 + F + H | F+H; B by difference with R4c |
| 5 | `A_FB` | R3 + F + B | B without H |
| 6 | `B_rms` | R3 + per-token RMS truncation shift | the RMS-starvation explanation |
| 7 | `C_pt` | R4 + per-token activation exponents | per-token scales at the same widths |
| 8 | `C_pt_rms` | `C_pt` + per-token RMS truncation shift | best candidate at E1's widths |
| 9 | `D_w2` | R4, every width +2 bits | width, modest |
| 10 | `D_w6` | R4, every width +6 bits | width, ceiling |
| 11 | `E_res24` | R4, residual 24 bits, norm-product input truncated to 20 bits | residual width |
| 12 | `E_res28` | R4, residual 28 bits, norm-product input truncated to 20 bits | residual width |
| 13 | `C1` | E1's bf16 control (float, every activation rounded to bfloat16) | scale for an acceptable NLL penalty; must reproduce E1 |

**Arm details**
- **No "R3 + H" arm:** H without F is not function-preserving, because an RMSNorm with a non-uniform gain does not commute with a rotation. The harness refuses that combination.
- **Per-token RMS truncation shift (arms 6, 8).**
  - E1 truncates the residual by a fixed `resid_bits − 10` bits before squaring.
  - Here, the shift for each token is the smallest s_t ≥ 0 at which every element of round_shift(x_t, s_t) fits in 10 signed bits (rounding is round-half-up, as everywhere). The RMS is then computed from Σ round_shift(x_t, s_t)², scaled by 2^{s_t}.
  - The element width, 10 bits, is unchanged.
- **Per-token activation exponents (arms 7, 8).**
  - **Which tensors:** every activation that enters a weight matmul: `norm1`, `norm2`, `final_norm`, the attention output `av`, and the down-projection input `glu`.
  - **How the scale is chosen:** each such tensor is requantised with a power-of-two exponent chosen per token at run time, from the integer value before requantisation. It is the smallest shift s ≥ 0 at which the token's elements fit the activation width after rounding.
  - **Consequences:** these tensors never saturate, by construction. Exponents propagate as per-row shifts. The final norm's per-token exponent gives each position its own logit scale; argmax and top-5 are unaffected.
  - **What stays static:** q/k/v, RoPE outputs, gate/up and SiLU.
- **Width arms (9 and 10):**

  | Setting | R4 | `D_w2` | `D_w6` |
  |---|---|---|---|
  | Weights (down projection) | 10 (9) | 12 (11) | 16 (15) |
  | Activations | 10 | 12 | 16 |
  | Residual | 20 | 22 | 26 |
  | q/k after RoPE; RoPE tables; probabilities | 12 | 14 | 18 |
  | Exp table: input resolution, entries | 2^-8, 2^12 | 2^-9, 2^13 | 2^-10, 2^14 |
  | RMS truncation; reciprocal-RMS mantissa | 10; 9 | 12; 11 | 16; 15 |

  - The exp tables cover [−16, 0] in all three.
- **Residual-width arms (11 and 12).**
  - Only `resid_bits` changes, to 24 or 28; every other width is as R4. The residual's scale is still set from its calibrated abs-max, so the extra bits refine the residual's step and add **no** headroom: values above the calibrated maximum still saturate.
  - The residual enters three operations:
    - the RMS sum of squares, through a truncation to 10 bits, which is unchanged;
    - the residual adds;
    - the product x · (reciprocal-RMS mantissa).
  - For that product, the residual is first truncated to 20 bits, R4's width, so the product keeps R4's bound. Without this truncation the arm would not meet the 2^29.9 limit [redacted in this extract: reference to the private section].
- **Exactness:** every simulated intermediate stays below 2^52, so the float64-backed integer matmuls remain exact; the runner checks this and fails otherwise (E1 A7).

**Run order** (one configuration per process; strictly in this order as slots free; ordered by decision value): `R4_safe_rot, C1, C_pt, C_pt_rms, D_w2, D_w6, E_res24, E_res28, B_rms, R3_safe, A_FH, A_F, A_FB`.

**Runner flags** (all fixed):
```
--tf-only --heldout heldout_e1b.json --expect-heldout-sha256 <A3b> --expect-reference-sha256 <A2, comma-separated, in the table's order> --chunk-tf 8 --chunk-gen 16 --expect-model-sha256 <A2> --expect-prompts-sha256 <A3a> --require-gate <gate_pass.json>
```

### A6. Predictions (written before any run on the real model; locked with this file)

**Format:** point estimate with an 80 % interval in brackets. **P(≥ 0.97)** is my probability that the point estimate of teacher-forced agreement is at least 0.970.

**Teacher-forced agreement and quality**

| # | Config | Teacher-forced agreement | P(≥ 0.97) | Held-out NLL difference (nats/token) | Held-out argmax agreement |
|---|---|---|---|---|---|
| 1 | `R4c` | 0.9306 (identical to E1) | 0 (known) | +0.05 [+0.02, +0.12] | 0.88 [0.84, 0.92] |
| 2 | `R3c` | 0.1878 (identical to E1) | 0 (known) | +3.0 [+1.2, +5.5] | 0.20 [0.10, 0.35] |
| 3 | `A_F` | 0.30 [0.12, 0.85] | 0.01 | +2.5 [+0.3, +5.5] | 0.28 [0.12, 0.80] |
| 4 | `A_FH` | 0.90 [0.60, 0.94] | 0.03 | +0.08 [+0.03, +0.8] | 0.86 [0.55, 0.91] |
| 5 | `A_FB` | 0.30 [0.12, 0.85] | 0.01 | +2.5 [+0.3, +5.5] | 0.28 [0.12, 0.80] |
| 6 | `B_rms` | 0.60 [0.20, 0.92] | 0.02 | +0.8 [+0.05, +4.0] | 0.55 [0.20, 0.88] |
| 7 | `C_pt` | 0.955 [0.935, 0.980] | 0.25 | +0.02 [+0.008, +0.05] | 0.915 [0.89, 0.95] |
| 8 | `C_pt_rms` | 0.960 [0.935, 0.985] | 0.30 | +0.018 [+0.006, +0.05] | 0.92 [0.89, 0.955] |
| 9 | `D_w2` | 0.970 [0.950, 0.985] | 0.50 | +0.015 [+0.005, +0.04] | 0.93 [0.90, 0.96] |
| 10 | `D_w6` | 0.993 [0.985, 0.997] | 0.95 | +0.002 [+0.0005, +0.008] | 0.985 [0.97, 0.995] |
| 11 | `E_res24` | 0.932 [0.920, 0.945] | 0.01 | +0.05 [+0.02, +0.12] | 0.88 [0.84, 0.92] |
| 12 | `E_res28` | 0.932 [0.920, 0.945] | 0.01 | +0.05 [+0.02, +0.12] | 0.88 [0.84, 0.92] |
| 13 | `C1` | 0.9963 (identical to E1; probability 0.9) | — | +0.0003 [−0.001, +0.002] | 0.99 [0.98, 0.997] |

**Combined statements:**
- At least one arm at E1's widths (1–8) reaches ≥ 0.97: probability 0.40.
- No arm reaches ≥ 0.97, `D_w6` included: probability 0.04.

**Reference NLL on the held-out set:** 2.2 [1.6, 2.9] nats/token; prose higher than code (probability 0.9).

**Directional predictions:**
- `A_FH` − `A_F` ≥ 0.30 (probability 0.7).
- `A_F` and `A_FB` within 0.10 of each other (probability 0.6).
- `C_pt` > `R4c` (probability 0.9).
- `D_w2` > `C_pt` (probability 0.55).
- |`E_res24` − `R4c`| ≤ 0.01 and |`E_res28` − `E_res24`| ≤ 0.005 (probability 0.75 each). Reason: R4's residual is already 20 bits wide, and its error is dominated by the 10-bit activations.
- For every integer arm, held-out argmax agreement is below its prompt teacher-forced agreement (probability 0.85). Natural text has more positions where the reference is uncertain.

**Descriptive metrics on the prompts** (point predictions, low confidence):

| Config | Top-5 overlap | Reference-token log-prob delta (nats) |
|---|---|---|
| `R4c` / `R3c` | 0.891 / 0.196 (identical to E1) | −0.035 / −4.96 (identical to E1) |
| `A_F`, `A_FB` | 0.30 | −3.5 |
| `A_FH` | 0.87 | −0.06 |
| `B_rms` | 0.55 | −0.8 |
| `C_pt` / `C_pt_rms` | 0.93 / 0.935 | −0.015 / −0.013 |
| `D_w2` / `D_w6` | 0.935 / 0.98 | −0.010 / −0.001 |
| `E_res24` / `E_res28` | 0.89 / 0.89 | −0.035 / −0.035 |
| `C1` | 0.9925 (identical to E1) | −0.00002 (identical to E1) |

**Diagnostics:**
- **Residual-add sum before saturation, largest observed log₂ over all layers:**
  - `R4c` 20.3 [19.5, 22]; `R3c` 21 [19.5, 24];
  - `E_res24` 24.3 [23.5, 26]; `E_res28` 28.3 [27.5, 29.7].
  - Every arm at 20-bit residual stays below 2^29.9 (probability 0.97). `E_res28` stays below 2^29.9 (probability 0.85).
- **Saturations at the residual adds:** in `E_res24` and `E_res28`, within ±20 % of `R4c`'s count (probability 0.75), because the extra bits add no headroom.
- **Static worst case of the add sum** (from design bounds and the calibrated shifts): ≤ 2^29.9 for `R4c` (probability 0.6); > 2^29.9 for `E_res28` (probability 0.8).
- **Reciprocal-RMS relative error** (median |integer/exact − 1| at positions ≥ 1 in layers 3–4, first 8 prompts):
  - `R3c` ≥ 10 % (probability 0.7);
  - `B_rms` ≤ 1 % (probability 0.8);
  - `R4c` ≤ 2 % (probability 0.7).
- **Position 0:** at least 80 % of `R4c`'s saturations on the prompts are at position 0 (probability 0.75).
- **Aligned LM-head logits:** largest log₂ ≤ 27 for every arm at E1's widths (probability 0.8).
- **Technical failures:** none (probability 0.85).

**Cost** (3 threads per configuration, two at once, the E1 machine type):

| Quantity | Prediction |
|---|---|
| Reference (free-running + teacher-forced + held-out) | 35 min [28, 50] |
| One integer arm (prompts + held-out + build) | 36 min [28, 50] |
| `C1` | 14 min [10, 25] |
| All 13 configurations on two slots | 3.7 h [3.0, 5.2] |
| Peak RSS per process | 9.9 GiB [9.3, 11] |

### A7. Analysis rules

E1's A7 applies unchanged: every configuration is reported, technical failures are reported and not re-run, and deviations are listed. In addition:
- **Integer controls must reproduce.** If the reference reproduced E1 (A2), `R4c` and `R3c` must reproduce E1's per-prompt teacher-forced agreement, top-5 overlap and log-prob delta exactly.
  - If they do not, the harness changes altered the recipe, and **E1b is void**.
  - The same equivalence was tested through the runner on a tiny model (A9).
- **`C1` is a float configuration.** Not reproducing E1 is a reported deviation, not a void.
- **No smoke run.**
- The diagnostics come from the same passes as the metrics. Saturation counts are reported for the prompt pass and for all passes. Saturations at position 0 are reported separately.

### A8. Run environment

E1's A8 applies unchanged:
- threads 3 in every process, including the gate and the reference;
- `--chunk-tf 8`, and `--chunk-gen 16` for the reference;
- one process per configuration;
- the reference first and alone, then two slots;
- an unprivileged user under systemd with MemoryMax, no swap, a CPU quota, nice 19 and idle IO.

### A9. Harness changes (done, tested; all in the publishable `e1b-harness/qfid/`)

`e1b-harness/` is a copy of E1's harness without `private/`, which E1b does not use. E1's locked harness is untouched.

**Code changes:**
- **`qfid/static_int.py`:**
  - new recipe fields `fold`, `res_rot`, `block_had` (`rotate=True` sets all three); `rms_shift`; `act_scale`; `norm_in_bits`;
  - per-layer bounds;
  - the residual-add sum before saturation (`add_pre`), with its static worst case from the design bounds and the calibrated shifts;
  - saturations at position 0;
  - reciprocal-RMS relative error on the first forward call;
  - the aligned-logit bound;
  - per-token logit scales.
- **`qfid/llama.py`:**
  - the float model applies the block-Hadamard only when B is selected;
  - log-probabilities accept a per-token logit scale.
- **`qfid/heldout.py`** (new): the builder, `verify()` and the tokeniser.
- **`qfid/run.py`:**
  - the E1b recipe names;
  - `--tf-only`, `--heldout`, `--expect-heldout-sha256` and `--expect-reference-sha256`;
  - the held-out reference and metrics;
  - the new diagnostics in each configuration's JSON.

**Tests** (`tests/test_e1b.py`; Python 3.13.6, numpy 2.5.5, tokenizers 0.23.3): **PASS** on 2026-11-26.
1. **Through the runner on a tiny model** (with a BOS outlier), the E1b harness reproduces the E1 harness exactly for `R3_safe` and `R4_safe_rot`: reference arrays, per-prompt agreement, first divergence, generated-token hash, top-5, log-prob, saturations, and every E1 bound.
2. **All 13 configurations** run end to end with `--tf-only --heldout`.
   - Per-token tensors never saturate.
   - The held-out metrics are present.
   - The teacher-forced-only controls equal their full-mode values.
   - `E_res24`'s norm product stays ≤ 2^28.
   - The reference check records a match, and with a wrong hash, a deviation.
3. **Tracking the float model:** on a wide recipe, the per-token paths and the 20-bit norm-input truncation stay within 0.01 nats of the float model's log-probabilities.
4. **Unit checks:**
   - per-token shifts are minimal and never saturate;
   - F, FH, FB and FHB are function-preserving in float (max |Δlogit| < 2 × 10⁻³);
   - H without F is refused.
5. **Held-out builder:** deterministic; planted overlaps and a duplicated window are caught.

### A10. Relation to SLP (Lim and Yong, "Seal, Then Sample", arXiv:2609.27367, 2026)

**What they measured.** SLP proves a fixed-point canonical model of the same model, TinyLlama-1.1B-Chat-v1.0. They report "84.8–84.9 % argmax agreement with the floating-point reference over 334,705 WikiText-2 test positions" (abstract; Table 8). In the same comparison:
- perplexity 11.94 → 12.95;
- top-5 overlap 82.5 %;
- mean KL 0.118 nats per position.

**Their residual-width finding** (§7.1, Table 7):
- A generic quantisation observer that held the residual stream at the nominal 12-bit linear-input width gave teacher-forced agreement of 16 % (16 prompts × 8 tokens).
- An observer that "keeps the residual stream at about 24 bits" gave 87–91 %, "with the nominal linear-input bit width unchanged".
- Raising every width to 16 bits instead "exceeded an intermediate arithmetic budget and failed".

E1b's arms 11 and 12 test whether residual width still matters at R4's 20 bits.

**How the settings differ:**

| | SLP | E1 / E1b |
|---|---|---|
| Field | BN254 (254-bit) | Every intermediate held below 2^29.9 by design (the arms at E1's widths) |
| Widths | Nominal 12-bit linear inputs, residual about 24 bits; weight width and rescaling not stated | 10-bit activations, 9–10-bit per-channel weights, 20-bit residual, power-of-two shifts only |
| Rotations | None | Function-preserving rotations (R4) |
| Calibration | MinMax on 32 WikiText-2 training sequences of 512 tokens, or one random sequence | 16 natural sequences of 256 tokens |
| Normalisation | Verifier admits a bounded approximation range | Exact integer recipe |
| Inference | On a GPU, not bit-reproducible: 4 of 20 repeated inferences differed (§7.4) | CPU simulator, bit-identical across two different CPUs (E1) |

**How the metrics differ:**
- **SLP's 84.8 %** is argmax agreement, teacher-forced on natural text: 512-token WikiText-2 windows, every position scored.
- **E1's primary metric** is teacher-forced agreement on the float reference's own greedy continuation. There the reference is usually confident, so the same model scores higher than on natural text.
- **The comparable E1b number** is the held-out argmax agreement (A4): natural text, 32 windows × 255 positions, Gutenberg prose and CPython code rather than WikiText-2, with 256-token windows.
- A fair comparison is therefore SLP's 84.8 % against the held-out argmax agreement, **not** against E1's 0.931. Differences in text and window length remain, and are stated wherever the numbers are set side by side.
