# integer-llm-fidelity: pre-registered measurements on TinyLlama-1.1B-Chat

This release holds the code, protocols, timestamped locks and results behind the write-up "How faithful is an integer LLM?" (https://ethresear.ch/t/how-faithful-is-an-integer-llm-pre-registered-measurements-on-tinyllama-1-1b-with-shift-only-integer-arithmetic/26328).

**What was measured:** how often an integer-quantised TinyLlama-1.1B-Chat-v1.0 chooses the same token as the float model, and what the integer arithmetic costs in held-out language-modelling loss. The integer recipe uses power-of-two shifts only, and every intermediate stays below 2^29.9 in magnitude. There were three experiments:

| Experiment | Question |
|---|---|
| **E1** | Baseline recipes, with and without function-preserving rotations |
| **E1b** | Ablation of the rotations, per-token exponents, wider integers, residual width, held-out NLL |
| **E1c** | Start-of-sequence (BOS) keys and values as precomputed constants |

Each experiment was pre-registered: protocol, predictions and harness. Its manifest was hashed and timestamped with OpenTimestamps before any run on the real model.

## Contents

| Path | What it is |
|---|---|
| `e1-harness/` | E1's harness: numpy-only float reference, integer simulator (`qfid/static_int.py`), runner, tests. See "What is not included". |
| `e1b-harness/` | E1b's harness, byte-identical to the locked copy. |
| `e1c-harness/` | E1c's harness, byte-identical to the locked copy. It also runs every E1b configuration. |
| `locks/E1b-MANIFEST.sha256`, `locks/E1c-MANIFEST.sha256` | The lock manifests: the SHA-256 of every locked file. |
| `locks/*.ots` | OpenTimestamps proofs of the two manifests. |
| `protocols/E1-partA-extract.md`, `E1b-…`, `E1c-…` | Part A (the protocol) of each pre-registration, as an **extract**: see below. |
| `results/e1b/`, `results/e1c/` | Every configuration's result JSON, the reference's JSON (including the reference hashes), the per-start environment records `env-*.json`, and the validation gate's `gate_pass.json`. |
| `results/e1/` | E1's family-S results: C0, C1, R3 (`R3_safe`), R4 (`R4_safe_rot`), R5 (`R5_safe_rot_w4`), the reference, their `env-*.json` and `gate_pass.json`. See "Changes to the result files". |
| `LICENSE`, `LICENSES/`, `NOTICE` | Licences: MIT for code; CC BY 4.0 for text and results; PSF licence and public domain for the input texts. |
| `SHA256SUMS` | SHA-256 of every file in this release. |

## Checking the locks

| Lock | SHA-256 of the manifest | Timestamp |
|---|---|---|
| E1b | `c00b52bfb9788d90e1703d31bd5076b135fe35fbf56632917d7975b71a22cc89` | Bitcoin block 977653 |
| E1c | `16823e76f9f1900a0aade1e69cf58672f9461e2505b3c9e25b2c4baeaa73a46f` | Bitcoin block 977690 |

```
shasum -a 256 locks/E1b-MANIFEST.sha256 locks/E1c-MANIFEST.sha256
ots verify locks/E1b-MANIFEST.sha256.ots
ots verify locks/E1c-MANIFEST.sha256.ots
grep ' e1b-harness/' locks/E1b-MANIFEST.sha256 | shasum -a 256 -c
grep ' e1c-harness/' locks/E1c-MANIFEST.sha256 | shasum -a 256 -c
```

**What the manifests let you check:**
- **The harness:** the last two commands check every harness file against the timestamped manifest (17 files for E1b, 18 for E1c).
- **The full locked pre-registration:** the manifests also list it (`prereg/E1b-preregistration-LOCKED.md`, `prereg/E1c-preregistration-LOCKED.md`). That document contains a private section, which is not released, so it cannot be checked from this release.
- **The extracts:** the files in `protocols/` are Part A only, with marked redactions, so they do not match the lock hash either.
- **The SLP paper:** the E1b manifest also lists a copy of arXiv:2609.27367v1 and a text excerpt of it, which were read before the predictions. Neither is redistributed here. The PDF can be downloaded from arXiv and checked against the listed hash.
- **E1:** E1's manifest is not published, because it names private files.

## What is not included

- **A private baseline family.** E1 also ran configurations from a private baseline recipe family. They are omitted from this release and from the write-up, and reported privately.
  - E1's harness is released without its `private/` directory, which holds that family's plug-in.
  - Two E1 tests that need the plug-in (`test_int_tiny.py`, `test_descriptive_resume.py`) are also removed.
  - Everything else in `e1-harness/` is as locked.
- **E1's results for the private family** are not included. `results/e1/` holds only the family-S configurations, the controls and the reference.
- **Job-control scripts, logs and the machine set-up** are not included. They are operational and do not affect results.

## Changes to the result files

The result files are the runs' outputs. In every result value, hash and per-prompt array, they are unchanged. The edits below remove machine-identifying details only. They affect `env-*.json` and the `env` block of `reference.json`.

**1. Machine details (all three experiments):**

| Edit class | Before | After |
|---|---|---|
| Job paths in `argv` | `/home/<user>/job/<experiment>/...` | `<job>/...` |
| cgroup of each job | `/user.slice/user-<uid>.slice/user@<uid>.service/app.slice/<unit>` | `<user-cgroup>/<unit>`. The unit name, e.g. `job-e1c-c-F_bos.service`, is kept. |
| numpy's build-configuration paths in `numpy_config` | the numpy wheel's build directories under `/opt`, `/project` and `/tmp` | `<numpy-wheel-build-path>` |
| `started` timestamps | the machine's local time with its UTC offset | the same instant in UTC (`...Z`) |
| `env-*.json` file names | local time | UTC (`env-YYYYMMDDTHHMMSSZ.json`), matching `started` |

- The numpy build paths come from the numpy wheel, not from our machines. They are replaced anyway, so that no absolute path remains in the results.
- **Kept, because they matter for reproduction:** CPU model, CPU and affinity counts, kernel and glibc versions (`platform`), thread settings, cgroup memory and CPU limits, numpy and BLAS versions.

**2. The private family (E1 only), in `results/e1/`:**
- **Configuration files:** only those of C0, C1, R3, R4 and R5 are included. They are unchanged, and contain no reference to the private family.
- **Environment records:** only the six for the reference start and for C0, C1, R3, R4 and R5 are included.
  - Each listed the private family's plug-in in its `argv` as `--plugin <path>`. That argument pair is removed.
  - The files were re-serialised as single-line JSON; key order is unchanged.
  - Edit 1 also applies to them.
  - Each record's `--configs` value names only its own configuration (empty for the reference start), so no configuration list needed editing.
- **Other files:** `reference.json` and `gate_pass.json` contain no reference to the private family. `reference.json` is unchanged apart from edit 1, and `gate_pass.json` is unchanged.
- **Removed:** the E1 run order and the full configuration list appear only in the protocol, where they are redacted (`protocols/E1-partA-extract.md`).
- **Not affected:** the float reference, C0 and C1 do not depend on the plug-in. E1's family-S results also do not, which E1b confirms: its R3 and R4 controls, run without any plug-in, reproduce E1 exactly per prompt (`results/e1b/R3_safe.json`, `R4_safe_rot.json`).

**3. Input files (not edited):** the input files inside the locked harness directories are left byte-identical, so that they still match the lock manifests. Their metadata records the generic Python install path whose standard library was excerpted: `/usr/local/lib/python3.13` for the prompts, `/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13` for the held-out set. Neither path contains a user name.

## Reproducing

**Requirements:**
- Python 3.13, `numpy==2.5.5` and `tokenizers==0.23.3`, CPU only.
- For the validation gate only: `torch==2.15.0+cpu` and `transformers==5.24.1`.

**Model:** TinyLlama/TinyLlama-1.1B-Chat-v1.0 at revision `fe8a4ea1ffedaf415f4da2f062534de366a451e6`. Download `model.safetensors`, `config.json` and `tokenizer.json` from that revision. `model.safetensors` must have SHA-256 `6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933`.

**Inputs** (in each harness directory):
- `prompts_e1.json`, SHA-256 `2fbb448a1be1d20b9702e716b300f34aa776a49ba795f8fb7b4712b43f82f98c`;
- `heldout_e1b.json`, SHA-256 `94ed6f7f8cb27947b48747c8e2e4ed2b72b9d7855c74a946c82a865063e4bd4f`.

**Gate, then the E1c arms** (the E1b arms work the same way, with their names from `protocols/E1b-partA-extract.md` §A5):
```
cd e1c-harness
sh tests/run_gate.sh . <model_dir> prompts_e1.json <gate_dir>
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 \
python -m qfid.run --model <model_dir> --prompts prompts_e1.json --out <out_dir> \
  --configs G_diag,F_bos --tf-only --heldout heldout_e1b.json \
  --expect-heldout-sha256 94ed6f7f8cb27947b48747c8e2e4ed2b72b9d7855c74a946c82a865063e4bd4f \
  --expect-reference-sha256 750ff13042eebc4ae6d14fa535c9fe8842905cf72c8271cf9200efb6fc3f2598,750ff13042eebc4ae6d14fa535c9fe8842905cf72c8271cf9200efb6fc3f2598,45aaa85ab1ca672ca25843960533ac412680cc2f6908c5bb4a7d2c012b7e2ad7,ecce4d0bd2599052994c0c90d89cbe0c563cf40e1d70f157438016be7302f75a \
  --chunk-tf 8 --chunk-gen 16 \
  --expect-model-sha256 6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933 \
  --expect-prompts-sha256 2fbb448a1be1d20b9702e716b300f34aa776a49ba795f8fb7b4712b43f82f98c \
  --require-gate <gate_dir>/gate_pass.json
```

**Notes on running:**
- **Threads:** the protocol fixes 3 threads and the chunk sizes above. Integer results do not depend on them; float results (the reference, C1) can.
- **Run time:** one integer configuration took 35–47 min on 3 threads of a Xeon Silver 4416+, with a peak of about 10 GiB of memory.
- **Tests on tiny random models, no download needed:** `tests/test_e1b.py` and `tests/test_e1c.py`. Their usage lines are in each file's docstring.

**Reproduction record:**
- The reference hashes above were reproduced bit for bit on four machines.
- Each experiment reproduced the previous experiment's integer controls exactly.

## Licences

See `NOTICE`.

| What | Licence |
|---|---|
| Code | MIT (`LICENSE`) |
| Text and results | CC BY 4.0 (`LICENSES/CC-BY-4.0.txt`) |
| Code excerpts in the input files | PSF License (`LICENSES/CPython-LICENSE.txt`) |
| Prose excerpts (Project Gutenberg, via NLTK) | public domain |
| The model | not redistributed |
