"""Tests for the E1c harness changes (BOS key/value constants and diagnostics). numpy and tokenizers only; tiny
random-weight models with a planted BOS outlier (no real weights).

Usage: python -I test_e1c.py <e1c_harness_dir> <e1b_harness_dir> <empty_work_dir>
  1. Through the runner, G_diag (E1c harness) equals C_pt_rms (E1b harness) exactly: per-prompt agreement, top-5,
     log-prob, held-out per-window NLL, saturations, bounds.
  2. F_bos runs end to end; its BOS fields and per-position key/value errors are present; its position-0 key/value
     error is only the constants' rounding.
  3. The float64 BOS keys/values match the float32 reference forward at position 0, and are the same for F, FH, FB, FHB.
  4. On a wide recipe, F_bos tracks the float model.
  5. check_bos() flags a non-BOS first token; an F_bos model refuses one.
  6. The substitution happens only in a pass that starts at position 0: incremental decoding (cache) gives the same
     logits as the full pass, for G_diag and F_bos.
"""
import json
import os
import struct
import subprocess
import sys

import numpy as np

H, HB, W = (os.path.abspath(x) for x in sys.argv[1:4])
sys.path.insert(0, H)
from qfid.io import SafeTensors, load_config  # noqa: E402
from qfid.llama import FloatLlama, FloatWeights, teacher_forced_detail  # noqa: E402
from qfid.metrics import AbsMax  # noqa: E402
from qfid.run import check_bos  # noqa: E402
from qfid.static_int import RotatedWeights, StaticIntModel, StaticRecipe, bos_kv_float64  # noqa: E402

os.makedirs(W, exist_ok=False)
model_dir = os.path.join(W, "tiny")
os.makedirs(model_dir)
rng = np.random.default_rng(11)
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
        a[1, :4] *= 40.0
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
heldout_json = os.path.join(H, "heldout_e1b.json")
subprocess.run([sys.executable, "-I", os.path.join(H, "tests", "make_tiny_tokenizer.py"), prompts_json, model_dir],
               check=True, stdout=subprocess.DEVNULL)
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")


def run(harness, out, configs, extra=()):
    cmd = [sys.executable, "-m", "qfid.run", "--model", model_dir, "--prompts", prompts_json, "--out", out, "--limit", "6",
           "--chunk-tf", "4", "--chunk-gen", "4", "--configs", configs, "--tf-only", "--heldout", heldout_json, *extra]
    r = subprocess.run(cmd, cwd=harness, env=env, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit("runner failed")


# ---- 1. G_diag (E1c) == C_pt_rms (E1b), through the runner
ob, oc = os.path.join(W, "e1b"), os.path.join(W, "e1c")
run(HB, ob, "C_pt_rms")
run(H, oc, "G_diag")
run(H, oc, "F_bos")
a, b = json.load(open(os.path.join(ob, "C_pt_rms.json"))), json.load(open(os.path.join(oc, "G_diag.json")))
for k in ("per_prompt_agreement", "teacher_forced_agreement", "sat", "sat_prompts_tf", "sat_pos0_prompts_tf"):
    assert a[k] == b[k], f"G_diag {k} differs from C_pt_rms"
for k in ("per_prompt_top5_overlap", "per_prompt_ref_token_logprob_delta"):
    assert a["descriptive_only"][k] == b["descriptive_only"][k], k
assert a["heldout"]["per_window_nll_delta"] == b["heldout"]["per_window_nll_delta"]
assert a["heldout"]["argmax_agreement"] == b["heldout"]["argmax_agreement"]
for k, v in a["bounds_log2"].items():
    assert b["bounds_log2"][k] == v, k
assert not b["bos"]["constants_substituted"] and b["kv_position_error_first_chunk"]
print(f"1 OK: G_diag == C_pt_rms exactly (tf {b['teacher_forced_agreement']['mean']:.4f})")

# ---- 2. F_bos end to end
fb = json.load(open(os.path.join(oc, "F_bos.json")))
assert fb["bos"]["constants_substituted"] and not fb.get("failed")
eg = b["kv_position_error_first_chunk"]; ef = fb["kv_position_error_first_chunk"]
for l in eg:
    print(f"   layer {l}: BOS k/v error  G_diag {eg[l]['k_pos0']:.4f}/{eg[l]['v_pos0']:.4f}   F_bos {ef[l]['k_pos0']:.4f}/{ef[l]['v_pos0']:.4f}"
          f"   rest median G {eg[l]['k_rest_median']:.4f}/{eg[l]['v_rest_median']:.4f}")
    assert ef[l]["k_pos0"] <= eg[l]["k_pos0"] + 1e-9 and ef[l]["v_pos0"] <= eg[l]["v_pos0"] + 1e-9
    assert ef[l]["k_pos0"] < 0.02 and ef[l]["v_pos0"] < 0.02, "F_bos position-0 error should be rounding only"
print(f"   integer BOS error (G_diag): {b['bos']['integer_bos_kv_rel_error']}; constants clipped {fb['bos']['constants_clipped']}")
print(f"2 OK: F_bos tf {fb['teacher_forced_agreement']['mean']:.4f} (G_diag {b['teacher_forced_agreement']['mean']:.4f}); "
      f"held-out dNLL {fb['heldout']['nll_delta']['mean']:+.4f} (G_diag {b['heldout']['nll_delta']['mean']:+.4f})")

# ---- 3. float64 BOS keys/values
cfg = load_config(os.path.join(model_dir, "config.json"))
w = FloatWeights(SafeTensors(os.path.join(model_dir, "model.safetensors")), cfg)
K, Vv = bos_kv_float64(w, cfg, 1)
taps = {}
FloatLlama(w, max_pos=8, taps=lambda n, l, x: taps.__setitem__((n, l), np.asarray(x, dtype=np.float64))).forward(np.array([[1, 5, 7]]))
worst = 0.0
for l in range(L):
    for x64, nm in ((K[l], "rope_k"), (Vv[l], "v")):
        x32 = taps[(nm, l)][0, :, 0, :]
        worst = max(worst, float(np.linalg.norm(x64 - x32) / np.linalg.norm(x64)))
print(f"   float64 vs float32 reference at position 0: max relative difference {worst:.2e}")
assert worst < 1e-5
worst_r = 0.0
for fl in ((True, False, False), (True, True, False), (True, False, True), (True, True, True)):
    K2, V2 = bos_kv_float64(RotatedWeights(w, fold=fl[0], res_rot=fl[1], block_had=fl[2]), cfg, 1)
    for l in range(L):
        worst_r = max(worst_r, float(np.linalg.norm(K2[l] - K[l]) / np.linalg.norm(K[l])),
                      float(np.linalg.norm(V2[l] - Vv[l]) / np.linalg.norm(Vv[l])))
print(f"   across F, FH, FB, FHB: max relative difference {worst_r:.2e}")
assert worst_r < 1e-5
print("3 OK")

# ---- 4. wide recipe tracks the float model; 5. BOS checks; 6. incremental == full
N = 48
seqs = np.concatenate([np.ones((6, 1), dtype=np.int64), rng.integers(3, V, size=(6, N - 1))], axis=1)
_, _, lp_f = teacher_forced_detail(FloatLlama(w, max_pos=N), seqs, 4, 20, N - 1)
wide = dict(act_bits=16, resid_bits=24, w_bits={k: 16 for k in ("wq", "wk", "wv", "wo", "wg", "wu", "wd", "lm")}, rope_bits=16,
            qk_bits=16, prob_bits=16, exp_frac_bits=12, exp_index_bits=16, norm_trunc_bits=12, rsqrt_bits=16)
rw = RotatedWeights(w)
cal = AbsMax()
FloatLlama(rw, max_pos=N, taps=cal).forward(np.concatenate([np.ones((4, 1), dtype=np.int64), rng.integers(3, V, size=(4, N - 1))], axis=1))
m = StaticIntModel(rw, StaticRecipe("wf", rotate=True, act_scale="per_token", rms_shift="per_token", bos_kv_const=True, **wide), cal.d, N)
m.set_bos_constants(K, Vv, 1)
_, _, lp = teacher_forced_detail(m, seqs, 4, 20, N - 1)
d = float(np.abs(lp - lp_f).max())
print(f"4: wide F_bos max |logp - logp_float| = {d:.4g}")
assert d < 0.05
assert check_bos({"x": seqs}, 1) == []
bad = seqs.copy(); bad[2, 0] = 7
assert check_bos({"x": bad}, 1) == [("x", 2)]
try:
    m.forward(bad[:, :10])
    raise AssertionError("F_bos accepted a non-BOS first token")
except ValueError:
    pass
print("5 OK: non-BOS first token flagged and refused")
for label, rec in (("G_diag", StaticRecipe("g", rotate=True, act_scale="per_token", rms_shift="per_token", kv_diag=True)),
                   ("F_bos", StaticRecipe("f", rotate=True, act_scale="per_token", rms_shift="per_token", bos_kv_const=True))):
    mm = StaticIntModel(rw, rec, cal.d, N)
    mm.set_bos_constants(K, Vv, 1)
    full = mm.forward(seqs[:2])
    c = mm.new_cache(2)
    p1 = mm.forward(seqs[:2, :17], c)
    p2 = mm.forward(seqs[:2, 17:], c)
    assert np.array_equal(full[:, :17], p1) and np.array_equal(full[:, 17:], p2), f"{label}: incremental != full"
print("6 OK: substitution only at position 0; incremental decoding equals the full pass")
print("PASS")
