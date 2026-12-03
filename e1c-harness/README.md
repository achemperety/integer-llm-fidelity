# qfid — fidelity of integer-quantised LLM inference

`qfid` measures how often an integer-quantised version of a Llama-architecture model chooses the same greedy token as
the unquantised model it was made from. It is written for proof systems and other settings where inference must run
in exact integer arithmetic: there, the computation that is certified is the quantised model's. Where the two models
disagree, the certified output is not the named model's output.

## What it measures

The fixed prompt set has 128 prompts of exactly 128 tokens. Each is followed by 128 greedily generated tokens.

**Primary metric: teacher-forced top-1 agreement.** At each of the 128 generation positions, the quantised model gets
the reference model's own context and the harness records whether it picks the same next token. The metric is the
mean over prompts, with:
- a 95 % bootstrap confidence interval over prompts;
- the spread (standard deviation, minimum, quartiles, maximum);
- a breakdown by domain (prose, chat, code).

**Secondary metrics:**
- **Exact-match continuation rate:** the share of prompts whose own free-running 128-token greedy continuation is
  identical to the reference's, with a Wilson 95 % interval.
- **First-divergence position.**
- **Per-position agreement in free-running mode.**

**Controls:**
- **C0:** the reference against an identical recomputation. It must give exactly 1.000; anything else means the
  harness is non-deterministic.
- **C0b:** the reference's full-pass predictions against its own incremental decoding.
- **C1:** the reference with every activation rounded to bfloat16, as a yardstick for ordinary serving precision.

## Contents

| Path | What it is |
|---|---|
| `qfid/llama.py` | Float32 reference forward pass (numpy only). Validated against Hugging Face `transformers` by `tests/test_float_vs_hf.py`. |
| `qfid/static_int.py` | A configurable integer recipe in which every rescale is a power-of-two shift. Static per-tensor activation scales, per-channel or per-tensor weight scales, lookup-style softmax and SiLU, a mantissa–exponent reciprocal RMS, and optional function-preserving rotations. It reports the largest magnitude seen at every accumulation, so a recipe can be checked against an accumulator limit. |
| `qfid/intops.py` | Exact integer primitives. Matmuls run in float64, which is exact below 2^53 and checked. |
| `qfid/metrics.py` | Agreement, exact match, bootstrap and Wilson intervals. |
| `qfid/prompts.py` | Deterministic construction of the prompt and calibration texts. Prose comes from the public-domain NLTK Gutenberg corpus; code comes from the CPython standard library (PSF License). Token ids are produced with the model's own tokenizer at run time. |
| `qfid/run.py` | Runner. Each configuration is checkpointed to its own JSON file. Further recipes can be added through `--plugin`. |

## Running

```
python -m qfid.run --model <dir with model.safetensors, config.json, tokenizer.json> --prompts prompts_e1.json \
    --out results/ --configs C0,C1,R3_safe,R4_safe_rot,R5_safe_rot_w4 [--plugin my_recipes.py]
```

Requirements: Python ≥ 3.10, numpy ≥ 2.0 and `tokenizers`. Validation additionally needs `torch` and `transformers`.

## E1b additions

This copy of the harness adds the following.

**Recipe options** (`StaticRecipe`):
- The three function-preserving transforms can be selected separately: `fold` (RMSNorm gains folded into the next projections), `res_rot` (Hadamard rotation of the residual stream; requires `fold`) and `block_had` (block Hadamard before the down projection).
- `rms_shift="per_token"`: a per-token truncation shift for the RMS statistic.
- `act_scale="per_token"`: per-token power-of-two exponents for every activation that enters a weight matmul.
- `norm_in_bits`: truncates the residual before the normalisation product.

**Held-out quality set:** `qfid/heldout.py` builds and checks `heldout_e1b.json`, 32 windows of natural prose and code with no chat domain. On this set the runner reports:
- the per-token NLL difference against the reference;
- argmax agreement;
- top-5 overlap;
- true-token accuracy.

**New runner flags:** `--tf-only`, `--heldout`, `--expect-heldout-sha256` and `--expect-reference-sha256`.

**New diagnostics:**
- bounds per layer;
- the residual-add sum before saturation, with its static worst case;
- saturations at position 0;
- the reciprocal-RMS error;
- the aligned-logit bound.

**Tests:** `tests/test_e1b.py`. Among other things, it checks through the runner that the E1 recipes give results identical to the earlier harness.

## E1c additions

**BOS key/value constants** (`StaticRecipe.bos_kv_const`):
- Every input starts with the BOS token, so the keys and values that BOS contributes at position 0 can be fixed in advance.
- `bos_kv_float64()` computes them for every layer in float64, from the checkpoint.
- The recipe rounds them onto its own integer grid and uses them in place of the integer-computed position-0 key and value.
- The runner refuses to run if any input does not start with BOS.

**Diagnostics** (`kv_diag`):
- the error of the integer-computed BOS key/value against the float64 constants;
- per-position key/value errors against a float pass.

**Tests:** `tests/test_e1c.py`.
