"""Tests for the E1b harness changes. Needs numpy and tokenizers only; uses tiny random-weight models (no real weights).

Usage: python -I test_e1b.py <e1b_harness_dir> <e1_harness_dir> <empty_work_dir> <gutenberg.zip> <stdlib_dir>
  1. Equivalence: through the runner, the E1b harness reproduces the E1 harness exactly for R3_safe and R4_safe_rot
     (reference, per-prompt agreement, first divergence, generated-token hash, top-5, log-prob, saturations, bounds).
  2. Every E1b arm, C1 and the controls run end to end with --tf-only --heldout; per-token tensors never saturate;
     held-out fields are present; the reference-hash check records a match and, with a wrong hash, a deviation.
  3. Per-token paths and the residual truncation before the norm product track the float model on a wide recipe.
  4. Unit checks: per-token shifts are minimal; partial transforms are function-preserving in float.
  5. The held-out builder is deterministic, and its disjointness check fails on a planted overlap.
"""
import copy
import json
import os
import struct
import subprocess
import sys

import numpy as np

H, H1, W, GZ, STD = (os.path.abspath(x) for x in sys.argv[1:6])
sys.path.insert(0, H)
from qfid.heldout import build as build_heldout, verify as verify_heldout  # noqa: E402
from qfid.intops import round_shift  # noqa: E402
from qfid.io import SafeTensors, load_config  # noqa: E402
from qfid.llama import FloatLlama, FloatWeights, teacher_forced_detail  # noqa: E402
from qfid.metrics import AbsMax  # noqa: E402
from qfid.static_int import PER_TOKEN_TENSORS, RotatedWeights, StaticIntModel, StaticRecipe  # noqa: E402

os.makedirs(W, exist_ok=False)
model_dir = os.path.join(W, "tiny")
os.makedirs(model_dir)
rng = np.random.default_rng(7)
V, D, I, L, NH, KV = 300, 256, 704, 2, 4, 2
hd = D // NH
shapes = {"model.embed_tokens.weight": (V, D), "model.norm.weight": (D,), "lm_head.weight": (V, D)}
for l in range(L):
    p = f"model.layers.{l}."
    shapes.update({p + "self_attn.q_proj.weight": (D, D), p + "self_attn.k_proj.weight": (KV * hd, D),
                   p + "self_attn.v_proj.weight": (KV * hd, D), p + "self_attn.o_proj.weight": (D, D),
                   p + "mlp.gate_proj.weight": (I, D), p + "mlp.up_proj.weight": (I, D), p + "mlp.down_proj.weight": (D, I),
                   p + "input_layernorm.weight": (D,), p + "post_attention_layernorm.weight": (D,)})
hdr, blobs, off = {}, [], 0
for k, s in shapes.items():
    a = (1.0 + 0.3 * rng.standard_normal(s)) if len(s) == 1 else 0.08 * rng.standard_normal(s)
    if k == "model.embed_tokens.weight":
        a[1, :4] *= 40.0        # a BOS outlier, as in real models (drives per-tensor scales)
    b = a.astype(np.float32).tobytes()
    hdr[k] = {"dtype": "F32", "shape": list(s), "data_offsets": [off, off + len(b)]}
    blobs.append(b)
    off += len(b)
h = json.dumps(hdr).encode()
h += b" " * (-len(h) % 8)
with open(os.path.join(model_dir, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))
json.dump({"hidden_size": D, "intermediate_size": I, "num_hidden_layers": L, "num_attention_heads": NH,
           "num_key_value_heads": KV, "vocab_size": V, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
           "bos_token_id": 1, "eos_token_id": 2}, open(os.path.join(model_dir, "config.json"), "w"))
prompts_json = os.path.join(H, "prompts_e1.json")
subprocess.run([sys.executable, "-I", os.path.join(H, "tests", "make_tiny_tokenizer.py"), prompts_json, model_dir],
               check=True, stdout=subprocess.DEVNULL)
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

# ---- 5 first (the held-out file is needed below)
hj1, hj2 = os.path.join(W, "heldout1.json"), os.path.join(W, "heldout2.json")
s1 = build_heldout(GZ, STD, prompts_json, hj1)
s2 = build_heldout(GZ, STD, prompts_json, hj2)
assert s1 == s2, "held-out builder is not deterministic"
hdoc, pdoc = json.load(open(hj1)), json.load(open(prompts_json))
assert len(hdoc["windows"]) == 32 and sum(w["domain"] == "prose" for w in hdoc["windows"]) == 16
assert verify_heldout(hdoc, pdoc, GZ) == 0
bad = copy.deepcopy(hdoc)
pr = next(p for p in pdoc["prompts"] if p["source"] == bad["windows"][0]["source"]) if any(
    p["source"] == bad["windows"][0]["source"] for p in pdoc["prompts"]) else None
planted = copy.deepcopy(pdoc)
planted["prompts"].append({"domain": "prose", "source": bad["windows"][0]["source"], "text": bad["windows"][0]["text"][100:900]})
try:
    verify_heldout(hdoc, planted, GZ)
    raise AssertionError("planted overlap not detected")
except ValueError:
    pass
bad["windows"].append(copy.deepcopy(bad["windows"][1]))
try:
    verify_heldout(bad, pdoc, GZ)
    raise AssertionError("duplicate held-out window not detected")
except ValueError:
    pass
print(f"5 OK: held-out builder deterministic ({s1[:12]}...), planted overlaps detected")


def run(harness, out, configs, extra=()):
    cmd = [sys.executable, "-m", "qfid.run", "--model", model_dir, "--prompts", prompts_json, "--out", out, "--limit", "6",
           "--chunk-tf", "4", "--chunk-gen", "4", "--configs", configs, *extra]
    r = subprocess.run(cmd, cwd=harness, env=env, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit("runner failed")
    return r.stdout


# ---- 1. equivalence with the E1 harness through the runner
o1, o2 = os.path.join(W, "e1"), os.path.join(W, "e1b")
run(H1, o1, "R3_safe,R4_safe_rot", ["--keep-float"])
run(H, o2, "R3_safe,R4_safe_rot", ["--keep-float"])
R1, R2 = json.load(open(os.path.join(o1, "reference.json"))), json.load(open(os.path.join(o2, "reference.json")))
for k in ("gen_ref", "tf_ref", "tf_top5_ref", "tf_logp_ref_token", "token_ids_sha256"):
    assert R1[k] == R2[k], f"reference field {k} differs"
for name in ("R3_safe", "R4_safe_rot"):
    a, b = (json.load(open(os.path.join(o, name + ".json"))) for o in (o1, o2))
    for k in ("per_prompt_agreement", "per_prompt_first_divergence", "generated_sha256", "teacher_forced_agreement",
              "exact_match", "sat"):
        assert a[k] == b[k], f"{name}: {k} differs"
    for k in ("per_prompt_top5_overlap", "per_prompt_ref_token_logprob_delta"):
        assert a["descriptive_only"][k] == b["descriptive_only"][k], f"{name}: {k} differs"
    for k, v in a["bounds_log2"].items():
        assert b["bounds_log2"][k] == v, f"{name}: bound {k} differs"
    print(f"{name:12s} identical to E1 harness: tf {a['teacher_forced_agreement']['mean']:.4f}, "
          f"sat {sum(a['sat'].values())}, gen {a['generated_sha256'][:12]}")
print("1 OK: E1b harness reproduces E1 exactly for R3_safe and R4_safe_rot")

# ---- 2. every arm end to end, teacher-forced only, with the held-out set
from qfid.run import reference_hashes  # noqa: E402
hx = reference_hashes(R2["gen_ref"], R2["tf_ref"], R2["tf_top5_ref"], R2["tf_logp_ref_token"])
good = ",".join(hx[k] for k in ("gen_ref", "tf_ref", "tf_top5_ref", "tf_logp_ref_token"))
arms = "C1,R4_safe_rot,R3_safe,A_F,A_FH,A_FB,B_rms,C_pt,C_pt_rms,D_w2,D_w6,E_res24,E_res28"
o3 = os.path.join(W, "arms")
hsha = s1
run(H, o3, arms, ["--keep-float", "--tf-only", "--heldout", hj1, "--expect-heldout-sha256", hsha,
                  "--expect-reference-sha256", good])
R3j = json.load(open(os.path.join(o3, "reference.json")))
assert R3j["reference_check"]["match"] is True
assert np.array(R3j["heldout_logp_ref"]).shape == (32, 255)
for name in arms.split(","):
    r = json.load(open(os.path.join(o3, name + ".json")))
    assert not r.get("failed"), f"{name} failed: {r.get('error')}"
    assert "exact_match" not in r and "deviation" not in r
    hr = r["heldout"]
    assert np.isfinite(hr["nll_delta"]["mean"]) and len(hr["per_window_nll_delta"]) == 32
    if name in ("C_pt", "C_pt_rms"):
        for t, n in r["sat"].items():
            assert t.split(".")[0] not in PER_TOKEN_TENSORS, f"{name}: per-token tensor {t} saturated {n}"
    if name.startswith(("A_", "B_", "C_p", "D_", "E_", "R")):
        assert "add_pre" in r["bounds_log2"] and r["add_static_worst_case_log2"] and r["rms_error_first_chunk"]
    print(f"{name:12s} tf {r['teacher_forced_agreement']['mean']:.4f}  held-out dNLL {hr['nll_delta']['mean']:+.4f}  "
          f"agree {hr['argmax_agreement']['mean']:.3f}  add_pre {r.get('bounds_log2', {}).get('add_pre', '-')}  "
          f"norm_prod {r.get('bounds_log2', {}).get('norm_prod', '-')}")
# controls in TF-only mode equal the full-mode values of part 1
for name in ("R3_safe", "R4_safe_rot"):
    a, b = (json.load(open(os.path.join(o, name + ".json"))) for o in (o2, o3))
    assert a["per_prompt_agreement"] == b["per_prompt_agreement"]
    assert a["descriptive_only"]["per_prompt_top5_overlap"] == b["descriptive_only"]["per_prompt_top5_overlap"]
# E_res: the residual is wider but the norm product stays at R4's width
e24 = json.load(open(os.path.join(o3, "E_res24.json")))
assert e24["bounds_log2"]["norm_prod"] <= 28.0
# wrong expected hash -> deviation, not an error
o4 = os.path.join(W, "dev")
run(H, o4, "R3_safe", ["--tf-only", "--expect-reference-sha256", "0,0,0,0"])
r = json.load(open(os.path.join(o4, "R3_safe.json")))
assert r["deviation"]["check"]["match"] is False
print("2 OK: all arms run; per-token tensors never saturate; held-out metrics present; reference check works")

# ---- 3. per-token paths and norm-input truncation track the float model on a wide recipe
cfg = load_config(os.path.join(model_dir, "config.json"))
w = FloatWeights(SafeTensors(os.path.join(model_dir, "model.safetensors")), cfg)
N = 48
seqs = np.concatenate([np.ones((6, 1), dtype=np.int64), rng.integers(3, V, size=(6, N - 1))], axis=1)
lo, hi = 20, N - 1
_, _, lp_f = teacher_forced_detail(FloatLlama(w, max_pos=N), seqs, 4, lo, hi)
wide = dict(act_bits=16, resid_bits=24, w_bits={k: 16 for k in ("wq", "wk", "wv", "wo", "wg", "wu", "wd", "lm")}, rope_bits=16,
            qk_bits=16, prob_bits=16, exp_frac_bits=12, exp_index_bits=16, norm_trunc_bits=12, rsqrt_bits=16)
for label, kw in (("wide static", {}), ("wide per-token act", {"act_scale": "per_token"}),
                  ("wide per-token act+rms", {"act_scale": "per_token", "rms_shift": "per_token"}),
                  ("wide norm_in 20", {"norm_in_bits": 20})):
    rec = StaticRecipe("t", rotate=True, **wide, **kw)
    rw = RotatedWeights(w, fold=True, res_rot=True, block_had=True)
    cal = AbsMax()
    FloatLlama(rw, max_pos=N, taps=cal).forward(np.concatenate([np.ones((4, 1), dtype=np.int64), rng.integers(3, V, size=(4, N - 1))], axis=1))
    m = StaticIntModel(rw, rec, cal.d, N)
    _, _, lp = teacher_forced_detail(m, seqs, 4, lo, hi)
    d = float(np.abs(lp - lp_f).max())
    print(f"{label:24s} max |logp - logp_float| = {d:.4g}")
    assert d < 0.05, f"{label}: does not track the float model"
print("3 OK")

# ---- 4. unit checks
m = StaticIntModel(RotatedWeights(w), StaticRecipe("u", rotate=True, act_scale="per_token"), cal.d, N)
v = rng.integers(-2 ** 30, 2 ** 30, size=(5, 7, 300)) >> rng.integers(0, 28, size=(5, 7, 1))
q, e = m._rq_token(v, 0, 10, "unit")
assert q.min() >= -512 and q.max() <= 511 and "unit" not in m.sat
sm = e[..., 0]
prev = np.maximum(sm - 1, 0)
over = (round_shift(v, prev[..., None]) > 511) | (round_shift(v, prev[..., None]) < -512)
assert np.all((sm == 0) | over.any(axis=-1)), "per-token shift not minimal"
# partial transforms are function-preserving in float
f_ref = FloatLlama(w, max_pos=N).forward(seqs[:2])
for fl in ((True, False, False), (True, True, False), (True, False, True), (True, True, True)):
    rw = RotatedWeights(w, fold=fl[0], res_rot=fl[1], block_had=fl[2])
    f2 = FloatLlama(rw, max_pos=N).forward(seqs[:2])
    dd = float(np.abs(f2 - f_ref).max())
    assert dd < 2e-3, f"transform {fl} not function-preserving: {dd}"
try:
    StaticRecipe("x", fold=False, res_rot=True)
    raise AssertionError("H without F accepted")
except ValueError:
    pass
print("4 OK: per-token shift minimal and saturation-free; F, FH, FB, FHB function-preserving; H without F refused")
print("PASS")
