"""Validate qfid's numpy float reference against Hugging Face transformers on a tiny random Llama.

Usage: python test_float_vs_hf.py <qfid_parent_dir> <work_dir>
Checks: (1) full-pass logits match HF fp32 (max abs diff), (2) incremental KV-cache decoding matches the full pass,
(3) greedy continuations match HF's greedy generate.
"""
import os
import sys

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, sys.argv[1])
from qfid.io import SafeTensors, load_config  # noqa: E402
from qfid.llama import FloatLlama, FloatWeights, greedy_generate, teacher_forced_argmax  # noqa: E402

work = sys.argv[2]
os.makedirs(work, exist_ok=True)
torch.manual_seed(0)
cfg = LlamaConfig(vocab_size=300, hidden_size=256, intermediate_size=704, num_hidden_layers=3, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=512, rms_norm_eps=1e-5, rope_theta=10000.0,
                  tie_word_embeddings=False, bos_token_id=1, eos_token_id=2)
hf = LlamaForCausalLM(cfg).eval()
with torch.no_grad():  # make weights larger than the tiny default init so differences would show
    for p in hf.parameters():
        p.mul_(3.0)
hf.save_pretrained(work, safe_serialization=True)

st = SafeTensors(os.path.join(work, "model.safetensors"))
c = load_config(os.path.join(work, "config.json"))
m = FloatLlama(FloatWeights(st, c), max_pos=512)

rng = np.random.default_rng(0)
toks = rng.integers(3, 300, size=(4, 40))
with torch.no_grad():
    ref = hf(torch.tensor(toks)).logits.float().numpy()
mine = m.forward(toks)
d1 = float(np.abs(ref - mine).max())
print("full-pass max |dlogit| vs HF:", d1, " argmax agree:", float((ref.argmax(-1) == mine.argmax(-1)).mean()))

cache = m.new_cache(4)
inc = [m.forward(toks[:, :25], cache)]
for t in range(25, 40):
    inc.append(m.forward(toks[:, t:t + 1], cache))
inc = np.concatenate(inc, axis=1)
d2 = float(np.abs(inc - mine).max())
print("incremental vs full max |dlogit|:", d2)

prompts = toks[:, :20]
gen_mine = greedy_generate(m, prompts, 16, chunk=2)
with torch.no_grad():
    g = hf.generate(torch.tensor(prompts), max_new_tokens=16, do_sample=False, eos_token_id=None, pad_token_id=0, attention_mask=torch.ones_like(torch.tensor(prompts)))
gen_hf = g[:, 20:].numpy()
print("greedy continuation exact match vs HF:", bool((gen_mine == gen_hf).all()), (gen_mine != gen_hf).sum(), gen_hf.shape)
tf = teacher_forced_argmax(m, np.concatenate([prompts, gen_mine], axis=1), chunk=2)
print("self-consistency (teacher-forced argmax == own greedy tokens):", float((tf[:, 19:35] == gen_mine).mean()))
ok = d1 < 1e-3 and d2 < 1e-3 and (gen_mine == gen_hf).all()
print("PASS" if ok else "FAIL")
