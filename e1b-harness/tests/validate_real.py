"""Gate before Experiment 1: the numpy reference must reproduce Hugging Face transformers (fp32) on the real model.

Usage: python validate_real.py <e3_dir> <model_dir> <prompts_json>
Pass: argmax agreement >= 0.999 over all positions of 4 prompts, max |dlogit| < 0.05, and identical 32-token greedy
continuations for 2 prompts.
"""
import json
import os
import sys

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

sys.path.insert(0, sys.argv[1])
from qfid.io import SafeTensors, load_config  # noqa: E402
from qfid.llama import FloatLlama, FloatWeights, greedy_generate  # noqa: E402
from qfid.prompts import tokenise  # noqa: E402

md = sys.argv[2]
cfg = load_config(os.path.join(md, "config.json"))
tok = Tokenizer.from_file(os.path.join(md, "tokenizer.json"))
ids, dom, _ = tokenise(json.load(open(sys.argv[3])), tok, cfg["bos"])
sel = ids[[0, 48, 88, 100]]
hf = AutoModelForCausalLM.from_pretrained(md, torch_dtype=torch.float32).eval()
if any(p.dtype != torch.float32 for p in hf.parameters()):  # harness error, not a gate result
    print("GATE NOT EVALUATED: model not loaded in float32"); sys.exit(2)
with torch.no_grad():
    ref = hf(torch.tensor(sel)).logits.float().numpy()
m = FloatLlama(FloatWeights(SafeTensors(os.path.join(md, "model.safetensors")), cfg), max_pos=512)
mine = np.concatenate([m.forward(sel[i:i + 1]) for i in range(len(sel))], axis=0)
agree = float((ref.argmax(-1) == mine.argmax(-1)).mean())
dmax = float(np.abs(ref - mine).max())
p2 = sel[:2]
g_mine = greedy_generate(m, p2, 32, chunk=2)
with torch.no_grad():
    g = hf.generate(torch.tensor(p2), attention_mask=torch.ones_like(torch.tensor(p2)), max_new_tokens=32,
                    do_sample=False, eos_token_id=None, pad_token_id=0)
if tuple(g.shape) != (2, 128 + 32):  # e.g. stopped at EOS: harness error, not a gate result
    print("GATE NOT EVALUATED: HF generate returned shape", tuple(g.shape)); sys.exit(2)
same = bool((g[:, 128:].numpy() == g_mine).all())
ok = agree >= 0.999 and dmax < 0.05 and same
import tokenizers, transformers  # noqa: E401,E402
versions = {"torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
            "tokenizers": tokenizers.__version__, "python": sys.version.split()[0],
            "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "torch_num_threads": torch.get_num_threads()}
print(json.dumps({"argmax_agreement": agree, "max_abs_dlogit": dmax, "greedy_32_identical": same, "pass": ok,
                  "versions": versions}))
sys.exit(0 if ok else 1)
