# E1c pre-registration — Part A (protocol), EXTRACT

**This is an extract, not the locked document.** The full locked pre-registration also contains a private section (and a change history), so this extract cannot be checked against the lock hash.
- Lock: the SHA-256 of `locks/E1c-MANIFEST.sha256` is `16823e76f9f1900a0aade1e69cf58672f9461e2505b3c9e25b2c4baeaa73a46f`; `locks/E1c-MANIFEST.sha256.ots` is its OpenTimestamps proof.
- The manifest lists the harness files, which can be checked byte for byte (see README). Its other lines (the full pre-registration, and for E1b the SLP paper) cannot be checked from this release; the SLP PDF can be downloaded from arXiv and checked.
- Passages are redacted only where marked `[redacted in this extract: …]`; the text is otherwise verbatim.

---

## Part A — Protocol

### A1. Question

E1b's best recipe that keeps every intermediate below 2^29.9 (`C_pt_rms`: R4 with per-token activation exponents and a per-token RMS truncation shift) reaches 0.9612 teacher-forced top-1 agreement. That is 0.009 short of 0.97. Its held-out NLL penalty, +0.018 nats per token, is well within the quality bar.

In E1b, static recipes plateau at 0.97–0.98 even at 16-bit activations. Their saturations concentrate at the first position, which is always the start-of-sequence token, BOS. Every later token attends to that position.

**E1c asks:** if BOS's keys and values are made exact, by computing them offline in float64 and fixing them as model constants, does `C_pt_rms` reach 0.97 with every intermediate still below 2^29.9?

### A2. Model, reference, gate

As E1b A2, unchanged:
- the same model and revision;
- the same pinned software;
- the gate re-run;
- the reference regenerated and checked against the same four E1 hashes (`gen_ref` / `tf_ref` `750ff130…`, `tf_top5_ref` `45aaa85a…`, `tf_logp_ref_token` `ecce4d0b…`), plus the held-out reference.

### A3. Inputs and the BOS condition

**Inputs:** the same as E1b:
- `prompts_e1.json` (SHA-256 `2fbb448a…f82f98c`; token ids `45c6e054…`);
- `heldout_e1b.json` (SHA-256 `94ed6f7f…bd4f`; token ids `aecc8f9d…`).

**The BOS condition (VERIFIED 2026-11-26 with the pinned tokenizer):**
- Position 0 is BOS (id 1) in all 128 prompts, all 16 calibration sequences and all 32 held-out windows.
- BOS occurs nowhere else in them, nor in the 128 reference continuations.
- **The runner re-checks this at start and refuses to run if position 0 is not BOS in any sequence.**

The method is valid only for inputs that begin with BOS. That is the case for every input in this protocol, and for the model's chat template.

**Future work, not run:** extending the same treatment to other fixed prefixes, such as the chat template's opening tokens. Their keys and values could also be precomputed and fixed. E1c tests only position 0.

### A4. Metrics

As E1b A4, unchanged:
- primary: teacher-forced top-1 agreement on 128 × 128 positions;
- the held-out NLL difference;
- held-out argmax agreement and top-5;
- prompt top-5 and log-prob delta.

Teacher-forced passes plus the held-out set only, with no free-running decoding.

**Held-out position 0:** in the BOS arm, position 0's own residual stream is still computed by the integer recipe. Its logits score 1 of the 255 held-out positions per window, and none of the prompt positions.

### A5. Configurations

**Base:** E1b's `C_pt_rms`, exactly as locked in E1b.

| # | Name | Definition | Purpose |
|---|---|---|---|
| 1 | `G_diag` | `C_pt_rms` unchanged, plus diagnostics only | Control. It must reproduce E1b's `C_pt_rms` exactly, prompt by prompt, and it measures the BOS key/value error. |
| 2 | `F_bos` | `C_pt_rms` with BOS's keys and values replaced by float64 constants | Main arm |

**The BOS constants (arm 2):**
1. **Float64 BOS forward.** One forward pass of the single token BOS at position 0, in float64, through the checkpoint's own weights, with:
   - the bf16 values converted exactly;
   - RMSNorm with the checkpoint's gains and ε = 10⁻⁵;
   - RoPE at position 0, which is the identity;
   - attention over itself only, so the attention output equals v;
   - SwiGLU;
   - all 22 layers.
2. **What is kept:** for every layer l, the key K₀ˡ (4 KV heads × 64) and the value V₀ˡ (4 × 64).
   - These do not depend on the function-preserving transforms F, H or B, which act on the residual basis and the down-projection input. So they are the same for every rotated recipe, up to float rounding. A test checks this.
3. **Conversion to integers.** Each constant is rounded on the arm's own grid: k = clip(round(K₀ˡ / 2^{e_k}), 12 bits) and v = clip(round(V₀ˡ / 2^{e_v}), 10 bits). Here e_k and e_v are the calibrated exponents of the arm's `rope_k` and `v` tensors for layer l. Any clipping is counted and reported.
4. **Use.** In every forward pass starting at position 0, after each layer's key/value projection, the position-0 key and value entries are replaced by the constants before attention. Every position, including position 0 itself, therefore attends to the exact BOS key and value.
5. **Size:** 22 × 2 × 4 × 64 = 11,264 integers.

**Not included** [redacted in this extract: a note on who decides]: an arm that computes BOS per request at a wider integer width (for example `D_w6` widths for row 0 only) instead of a constant.
- It would show whether the gap is BOS precision or BOS overshoot.
- Holding every intermediate below 2^29.9 would then need multi-word arithmetic for that row, so a constant is the cheaper route either way.
- Adding it costs about +0.75 h [redacted in this extract: the same cost in money], because it needs a second round of slots.

**Run order:** `G_diag, F_bos`, run in parallel after the reference.

**Runner flags:** exactly E1b's (A5 there), with `--configs G_diag,F_bos`.

### A6. Predictions (before any run)

**Format:** point estimate, 80 % interval in brackets.

| Config | Teacher-forced agreement | P(≥ 0.97) | P(CI lower end ≥ 0.97) | Held-out NLL difference | Held-out argmax agreement |
|---|---|---|---|---|---|
| `G_diag` | 0.9612, identical to E1b (probability 0.97) | 0 | 0 | +0.0177 (identical) | 0.9311 (identical) |
| `F_bos` | 0.970 [0.962, 0.982] | 0.50 | 0.20 | +0.012 [+0.006, +0.018] | 0.942 [0.932, 0.955] |

**Paired difference** `F_bos` − `G_diag`: +0.009 [+0.002, +0.020].

**Diagnostics:**
- **BOS key/value error:** the relative error of the integer-computed BOS key/value against the float64 constants (`G_diag`, first 8 prompts). Median over layers 2 % [0.5 %, 8 %]; maximum over layers 10 % [3 %, 40 %].
- **BOS against later positions:** BOS's key/value error is at least 3 times the median error at positions ≥ 1 in at least half of the layers (probability 0.6).
- **Clipping:** no BOS constant is clipped on the arm's grid (probability 0.8). Calibration includes BOS, so its float values fit the calibrated ranges.
- **Safety:** every observed bound of `F_bos` stays below 2^29.9, and the static worst case of the residual-add sum stays at 2^29.46 (probability 0.95). The substitution adds no new arithmetic.
- **Saturations:** `F_bos`'s total saturations on the prompts are within ±10 % of `G_diag`'s (probability 0.7). Position 0 is still computed, so its saturations remain.

**Cost** (same machine type, two slots):

| Quantity | Prediction |
|---|---|
| Reference | 35 min [28, 50] |
| Each arm | 46 min [35, 55] |
| Both arms in parallel | 0.8 h [0.6, 0.95] |

### A7. Analysis rules

E1b A7 applies.
- `G_diag` must reproduce E1b's `C_pt_rms` exactly, prompt by prompt (agreement, top-5, log-prob), provided the reference reproduced. **Otherwise E1c is void.**
- If position 0 is not BOS in any input, the runner refuses to run, so no result exists.
- No smoke run.

### A8. Run environment

E1b A8, unchanged: threads 3, `--chunk-tf 8`, one process per configuration, the reference alone first, then two slots, under the same unit limits and rules.

### A9. Harness changes (written and tested 2026-11-26; `e1c-harness/` = `e1b-harness/` + these)

**Code:**
- **`qfid/static_int.py`:**
  - a recipe field `bos_kv_const`;
  - `bos_kv_float64(weights, cfg)`, the single-token float64 forward above;
  - substitution of the position-0 key and value when a pass starts at 0;
  - BOS key/value error logging in both arms;
  - per-position key/value error against a float pass on the first 8 prompts;
  - a clip count for the constants.
- **`qfid/run.py`:**
  - the arm names `G_diag` and `F_bos`;
  - the BOS check on every prompt, calibration sequence and held-out window;
  - constants computed from the unrotated checkpoint before any rotation frees it.

**Tests:** `tests/test_e1c.py`, on Python 3.13.6 with numpy 2.5.5 and tokenizers 0.23.3. **PASS.**
1. **Equivalence:** through the runner on a tiny model, `G_diag` equals the E1b harness's `C_pt_rms` exactly: per-prompt agreement, top-5, log-prob, held-out per-window NLL, saturations, bounds.
2. **Float64 BOS keys and values:**
   - against the float32 reference forward at position 0, within 10⁻⁵ relative (measured 8.8 × 10⁻⁷);
   - identical across F, FH, FB and FHB within 10⁻⁵ (measured 8.9 × 10⁻⁸; the bound is set by the float32 storage of the rotated weights).
3. **Float tracking:** on a wide recipe, `F_bos` stays within 0.05 nats of the float model's log-probabilities (measured 0.0076).
4. **BOS checks:** `check_bos()` flags a non-BOS first token, and an `F_bos` model refuses one.
5. **Substitution only at position 0:** decoding with a cache gives logits identical to the full pass, for both arms.

The E1b test suite (`tests/test_e1b.py`) also passes against `e1c-harness`. Among other checks, it re-confirms that R3 and R4 are identical to the E1 harness.
