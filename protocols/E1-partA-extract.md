# E1 pre-registration — Part A (protocol), EXTRACT

**This is an extract, not the locked document.** The full locked pre-registration also contains a private section (and a change history), so this extract cannot be checked against the lock hash.
- E1's lock manifest is not published, because it names private files.
- Passages are redacted only where marked `[redacted in this extract: …]`; the text is otherwise verbatim.

---

## Part A — Protocol

### A1. Question

When a Llama-architecture model is converted to an integer pipeline under a given quantisation recipe, how often does the integer model choose the same greedy token as the unquantised model?

**What a disagreement rate means for a proof.** A proof of inference certifies the computation that was proven: the *integer* model.
- If its top-1 agreement with the named model is x, then at a fraction 1 − x of positions the token the proof certifies is **not** the token the named model would have produced from the same context.
- If its exact-match continuation rate is y, then for a fraction 1 − y of requests the proven 128-token output differs somewhere from the named model's output.
- In those cases the proof is a valid statement about the quantised model, and **not** about the model it is named after.

### A2. Model and reference

**Model:** TinyLlama-1.1B-Chat-v1.0 (Hugging Face repository `TinyLlama/TinyLlama-1.1B-Chat-v1.0`), commit **`fe8a4ea1ffedaf415f4da2f062534de366a451e6`** (head of `main`, last modified 2024-03-17, checked 2026-11-25).
- Every file is downloaded from that exact revision (`…/resolve/fe8a4ea1ffedaf415f4da2f062534de366a451e6/<file>`), never from `main`.
- Files used: `model.safetensors`, `config.json`, `tokenizer.json`, `generation_config.json` (the last for the gate's `transformers` load only).
- `model.safetensors` SHA-256 must be `6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933` (published LFS hash, 2,200,119,864 bytes). The runner enforces it with `--expect-model-sha256 6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933`.
- The git blob ids of the small files at that revision are `config.json` 4ea05f1bc289d48ba9b92eea2f58ad8acd3dce5d, `tokenizer.json` a6e931b92caff4c79c5c56282f1e89569a0ae558, `generation_config.json` 768e95e5b4dada726d7631277a4a87ecbb236f70. They are checked after download (`git hash-object`), and their SHA-256 is recorded at run time.

**Reference:** the bf16 checkpoint evaluated in float32 by the harness (`qfid/llama.py`).
- **Validation gate, run before anything else** (`tests/validate_real.py`): on 4 prompts from the set, compare with Hugging Face `transformers` at fp32.
- Required:
  - argmax agreement ≥ 0.999 over all positions;
  - max |Δlogit| < 0.05;
  - identical 32-token greedy continuations on 2 prompts.
- **If the gate fails, the experiment is void.**
- **How the gate is run and judged.** Every attempt goes through `tests/run_gate.sh`, which appends the attempt's full output, exit code and verdict to `gate_attempts.log`. There are three verdicts:
  - **PASS:** the gate printed its result with `"pass": true`. `gate_pass.json` is written. The smoke run and the main run start only with `--require-gate gate_pass.json`, and the runner refuses to start without a recorded pass.
  - **FAIL:** the gate printed its result with `"pass": false`. The experiment is **void**; `gate_void.json` is written and the wrapper refuses further attempts.
  - **NOT EVALUATED:** anything else (exit code 2, the model not loaded in float32, `generate` returning fewer than 32 new tokens, a crash, an out-of-memory kill, no result line). This is **not a pass**. The environment is fixed and the gate is run again. Every attempt, and what was changed between attempts, is reported. No main run happens until an attempt gives PASS.
- **Gate software, pinned:** Python 3.13 (installed per-user with `uv`), `numpy==2.5.5`, `tokenizers==0.23.3`, CPU-only `torch==2.15.0+cpu` (PyTorch CPU index), `transformers==5.24.1`. The gate prints the versions it actually imported, and its torch thread count, into its JSON output, which is stored with the results. The experiment runner uses the same Python, numpy and tokenizers.

### A3. Prompt set (fixed before any run)

**File:** `prompts_e1.json`, SHA-256 `2fbb448a1be1d20b9702e716b300f34aa776a49ba795f8fb7b4712b43f82f98c`. It was built by `qfid/prompts.py` with seed 20261104. The runner enforces it with `--expect-prompts-sha256 2fbb448a1be1d20b9702e716b300f34aa776a49ba795f8fb7b4712b43f82f98c`.

| Domain | Count | Source and construction |
|---|---|---|
| Prose | 48 | 3 passages from each of 16 NLTK Gutenberg books (public domain). Prompt = BOS + the first 127 tokens of the passage. |
| Chat | 40 | The model's chat template: a fixed system message and one of 8 fixed instructions, followed by a Gutenberg passage. The passage is cut so the whole prompt is exactly 128 tokens. |
| Code | 40 | 40 distinct CPython 3.13 standard-library modules (PSF License). Prompt = BOS + the first 127 tokens of a passage that starts at a top-level `def` or `class`. |

**Disjointness:**
- Passages from the same book start ≥ 3,000 characters apart.
- The calibration texts (A5) come from regions and files disjoint from the prompts.
- Checked: 0 overlaps.

### A4. Decoding and metrics

**Decoding:**
- Greedy, with 128 new tokens per prompt.
- **No stopping at end-of-sequence**: every model generates exactly 128 tokens.
- Ties go to the lowest token id.

**Primary metric: teacher-forced top-1 agreement.**
- The prefix is the reference's own continuation, so both models see identical context.
- At each of the 128 generated positions, the metric records whether the model's argmax equals the reference's.
- It is reported as the mean over the 128 prompts, with:
  - a 95 % bootstrap CI over prompts (10,000 resamples, seed 12345);
  - the SD, minimum, quartiles and maximum;
  - the mean per domain.

**Secondary metrics:**
- **Exact-match continuation rate:** the share of prompts whose own free-running continuation equals the reference's in all 128 tokens, with a Wilson 95 % interval.
- **First-divergence position:** median and quartiles.
- **Free-running per-position agreement.**
- **Per-domain exact-match counts.**

**Descriptive only:** each recipe's disagreement rate divided by C1's.

**Descriptive only, for comparison with published work** (added in revision 3; outside [redacted in this extract: two labels of decision rules in the private section] and every decision rule). Both are teacher-forced, at the same 128 positions as the primary metric. The "reference token" at a position is the next token of the reference's own continuation, the token in the shared context.
- **Top-5 overlap:** |top5(config) ∩ top5(reference)| / 5 per position, mean per prompt; reported like the primary metric (mean over prompts, CI, spread, per domain). Top-5 is by value, ties to the lowest token id, on the model's raw output.
- **Reference-token log-probability delta:** log p_config(reference token) − log p_reference(reference token) per position, mean per prompt; reported the same way. Log-probabilities are of the real-valued logits: integer recipes convert their output logits with their output scale (`logit_scale()`); computed in float64.
- The reference's top-5 ids and reference-token log-probabilities are stored in `reference.json` (≈ 1 MB). These metrics do not change the argmax or any primary or secondary metric (history, entry m).

### A5. Configurations

**Controls:**

| Control | What it compares | Expected result |
|---|---|---|
| C0 | Reference against an identical recomputation | Must be exactly 1.000 and 128/128; otherwise the run is **void** (non-determinism) |
| C0b | The reference's full-pass argmax against its own incremental greedy tokens | Recorded with the reference |
| C1 | The reference with every activation rounded to bfloat16 (round to nearest even) after each operation; weights unchanged | A yardstick for ordinary serving precision |

**Calibration inputs for the integer recipes:**
- [redacted in this extract: a calibration input used only by configurations of a private baseline family]
- **"Natural":** 16 sequences of 256 tokens (8 prose, 8 code), BOS-prefixed, disjoint from the prompts.

[redacted in this extract: configurations of a private baseline family]

**Recipe family "S"** (`qfid/static_int.py`): every rescale is a power-of-two shift with round-half-up and saturation, and scales are static.

| Setting | Value |
|---|---|
| Weights | per-output-channel; q/k/v/o/gate/up/LM head 10 bits, down 9 bits |
| Activations entering matmuls | 10 bits, per-tensor, natural calibration |
| Residual stream | 20 bits |
| q, k after RoPE | 12 bits |
| RoPE tables | 12 bits |
| Softmax | max-subtracted 4,096-entry exp table at 2^-8 input resolution; probabilities rounded to 12 bits |
| SiLU | 1,024-entry table |
| RMSNorm | sum of squares on the residual truncated to 10 bits; 9-bit-mantissa reciprocal RMS; 8-bit gain when not folded |
| Accumulator bound | every intermediate stays below 2^29.9 in magnitude; the harness reports the largest observed |

| Recipe | Variation |
|---|---|
| R3 | as above, no rotation |
| R4 | R3 plus function-preserving rotations: RMSNorm gains folded into the next projections; a randomised 2,048-point Hadamard rotation of the residual stream (seed 0); an online 512-point block-Hadamard transform before the down projection |
| R5 | R4 with 4-bit per-channel weights everywhere |

**Run order:** C0, C1, [redacted in this extract: configurations of a private baseline family], R3, R4, R5.

The runner's configuration names, in that order: `C0,C1,` [redacted in this extract: configurations of a private baseline family and the plug-in that defines them] `R3_safe,R4_safe_rot,R5_safe_rot_w4`.

### A6. Predictions (locked with this file)

Point estimates, with 80 % intervals in brackets.

| Config | Teacher-forced agreement | Exact-match continuation rate |
|---|---|---|
| C0 | 1.000 (exact) | 128/128 |
| C0b | ≥ 0.999 | — |
| C1 (bf16) | 0.990 [0.975, 0.998] | 0.45 [0.20, 0.75] |
| [redacted in this extract: four rows for configurations of a private baseline family] | | |
| R3 | 0.90 [0.75, 0.97] | 0.10 [0.01, 0.35] |
| R4 | 0.98 [0.93, 0.995] | 0.35 [0.10, 0.65] |
| R5 | 0.75 [0.50, 0.90] | 0.02 [0.00, 0.15] |

**Directional predictions:**
- R4 > R3 > [redacted in this extract: configurations of a private baseline family].
- Code prompts show higher agreement than prose for every recipe, because code is more predictable.
- [redacted in this extract: a note on configurations of a private baseline family]

#### A6b. Predictions for the remaining measured quantities (added in revision 2)

Same format: point estimate, 80 % interval.

**Gate (A2):**

| Quantity | Prediction |
|---|---|
| argmax agreement, 4 prompts × 128 positions | 1.000 [0.998, 1.000] |
| max \|Δlogit\| | 2 × 10⁻³ [3 × 10⁻⁴, 2 × 10⁻²] |
| 32-token greedy continuations identical | yes (probability 0.9) |
| gate passes | yes (probability 0.9) |

**Reference:** C0b = 1.000 [0.9995, 1.000]. Number of reference continuations that contain EOS: 30 [10, 60] of 128 (most from the chat domain).

**First-divergence position** (0-based index of the first differing token; 128 = identical). Median over the 128 prompts:

| Config | Median first divergence |
|---|---|
| C1 | 110 [30, 128] |
| [redacted in this extract: two rows for configurations of a private baseline family] | |
| R3 | 20 [4, 60] |
| R4 | 70 [20, 128] |
| R5 | 3 [0, 12] |

**Per-domain:** for every recipe, teacher-forced agreement on chat lies between code and prose (probability 0.6). Code > prose is the locked directional prediction above.

**Seeds:** [redacted in this extract: a prediction for configurations of a private baseline family]

**Integer diagnostics:**
- R3–R5: the largest observed accumulator magnitude stays below 2^29.9 in every tensor (probability 0.95); the largest log₂ is 27.5 [25, 29.5].
- R3: at least one tensor reports saturations (probability 0.6). R4 has fewer total saturations than R3 (probability 0.7).
- [redacted in this extract: a diagnostic prediction for configurations of a private baseline family]
- No configuration fails for a technical reason (probability 0.85).

**Descriptive-only metrics** (A4; point predictions, no intervals, low confidence):

| Config | Top-5 overlap | Reference-token log-prob delta (nats) |
|---|---|---|
| C0 | 1.000 (exact) | 0.0 (exact) |
| C1 | 0.95 | −0.01 |
| [redacted in this extract: two rows for configurations of a private baseline family] | | |
| R3 | 0.85 | −0.25 |
| R4 | 0.94 | −0.06 |
| R5 | 0.72 | −0.6 |

**Cost on the VPS** (measured as in A8; these figures assume 4–5 granted cores; at 2 cores multiply times by ≈ 2):

| Quantity | Prediction |
|---|---|
| Peak RSS of the run (process) | 10.5 GiB [9, 12.5] |
| Peak RSS of the gate | 11.5 GiB [10, 13] |
| Reference (free-running + teacher-forced) wall time | 40 min [15, 90] |
| One full integer configuration (TF + free-running), wall time | 50 min [25, 100] |
| One teacher-forced-only configuration, wall time | 12 min [5, 25] |
| Whole run (13 configurations + reference), wall time | 9 h [5, 16] |
| R4 build (rotation) | 4 min [1, 12] |
| Extra time from the descriptive-only metrics, per configuration | ≤ 5 % of its time (measured on the Mac probe: +1 s teacher-forced on 32 prompts, +2–3 % total) |

### A7. Analysis rules

- Every configuration is reported, with no exclusions.
- A configuration that fails for technical reasons (overflow, crash) is reported as failed, with the error, and is not re-run with changed settings. The runner writes such a configuration's JSON with `"failed": true` and the error, and continues with the next one. A failure that kills the process (for example the memory limit) is recorded from the job log.
- Deviations from this protocol are listed in the report with their reason.
- The run environment, checksums, token-id hash, timings and diagnostics are stored with the results. Diagnostics include saturation counts, observed accumulator bounds [redacted in this extract: and a diagnostic of configurations of a private baseline family].
- **Smoke run.** After the lock and after the gate has passed, and before the full run, exactly one smoke run is made with `--limit 2` (the first two prompts), into a separate output folder, with the full configuration list and the same flags as the full run (including `--require-gate`). It is used only for timing and peak memory. Its agreement figures are discarded and never reported as results. Its timings are reported as smoke-run timings, labelled as such. (Note: with 2 prompts the batch is 2, so its peak memory understates the activation term; the full-run memory limit is set from it plus the analytic activation term of A8.)

### A8. Run environment (added in revision 2)

- **Threads are part of the protocol.** `OPENBLAS_NUM_THREADS = OMP_NUM_THREADS = MKL_NUM_THREADS = n`, where n is the number of cores granted to the job (`CPUQuota / 100 %`, rounded down). n is fixed for the whole run, including any resume, and for the gate.
- The runner records these variables, `np.show_config()` (as a dictionary), the CPU model, the CPU affinity count, and the cgroup `memory.max` and `cpu.max` in `env-<timestamp>.json` at every start and in `reference.json`; each configuration's JSON repeats the thread variables.
- **A resume with a different thread count is a deviation** and must be reported. The runner detects it by comparing with `reference.json`, and marks every configuration written in that session with a `"deviation"` entry.
- **Batch sizes are part of the protocol:** `--chunk-tf 8 --chunk-gen 16` for the reference and every configuration, including any resume. Integer recipes are exact, so their results do not depend on batching (checked on a 2-layer random model: identical generated-token hashes at batch 8, 16 and 32). Float configurations (reference, C0, C1) can depend on BLAS blocking, which is why the sizes are fixed.
  - Contingency, decided before the full run starts and never during it: if the granted MemoryMax is below 13 GiB, use `--chunk-tf 2` instead (about 1 GiB less peak memory). The choice is recorded in the report.
- **Measured per configuration:** build, teacher-forced, free-running and total wall seconds; the process's peak RSS so far (`ru_maxrss`, monotone over the process); the systemd unit's peak memory at the end of the job.
- The job runs as an unprivileged user through systemd with `MemoryMax`, `MemorySwapMax=0`, `CPUQuota`, `Nice=19` and idle IO priority. The machine label (CPU model, cores and memory granted) is reported with every figure.
