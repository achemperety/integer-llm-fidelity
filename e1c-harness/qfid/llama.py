"""Float32 reference implementation of a Llama-architecture decoder (numpy only).

Matches the Hugging Face `LlamaForCausalLM` forward pass (RMSNorm with eps, rotate-half RoPE, grouped-query attention,
SwiGLU MLP, untied or tied LM head). Supports a KV cache for incremental greedy decoding, optional activation rounding
(used for the bfloat16 control) and optional taps that report intermediate tensors (used for calibration).
"""
import numpy as np

from .io import bf16_round

NAMES = {
    "embed": "model.embed_tokens.weight",
    "norm": "model.norm.weight",
    "lm_head": "lm_head.weight",
    "wq": "model.layers.{}.self_attn.q_proj.weight",
    "wk": "model.layers.{}.self_attn.k_proj.weight",
    "wv": "model.layers.{}.self_attn.v_proj.weight",
    "wo": "model.layers.{}.self_attn.o_proj.weight",
    "wg": "model.layers.{}.mlp.gate_proj.weight",
    "wu": "model.layers.{}.mlp.up_proj.weight",
    "wd": "model.layers.{}.mlp.down_proj.weight",
    "n1": "model.layers.{}.input_layernorm.weight",
    "n2": "model.layers.{}.post_attention_layernorm.weight",
}
LAYER_KEYS = ("wq", "wk", "wv", "wo", "wg", "wu", "wd", "n1", "n2")


class FloatWeights:
    """All weights as float32 arrays, loaded once. `st` is a qfid.io.SafeTensors."""

    def __init__(self, st, cfg):
        self.cfg = cfg
        self.embed = st.f32(NAMES["embed"])
        self.norm = st.f32(NAMES["norm"])
        self.lm_head = self.embed if cfg["tied"] or NAMES["lm_head"] not in st.names() else st.f32(NAMES["lm_head"])
        self.layers = []
        for l in range(cfg["layers"]):
            self.layers.append({k: st.f32(NAMES[k].format(l)) for k in LAYER_KEYS})


def rope_tables(head_dim, max_pos, theta):
    inv = (1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.int64).astype(np.float32) / head_dim))).astype(np.float32)
    t = np.arange(max_pos, dtype=np.float32)
    freqs = np.outer(t, inv).astype(np.float32)
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def silu(x):
    return x / (1.0 + np.exp(-x))


class FloatLlama:
    def __init__(self, w, max_pos=2048, act_round=None, taps=None):
        self.w = w
        self.c = w.cfg
        self.cos, self.sin = rope_tables(self.c["head_dim"], max_pos, self.c["theta"])
        self.r = act_round if act_round is not None else (lambda a: a)
        self.taps = taps

    def _tap(self, name, layer, a):
        if self.taps is not None:
            self.taps(name, layer, a)

    def rmsnorm(self, x, g):
        x = x.astype(np.float32)
        var = np.mean(x * x, axis=-1, keepdims=True)
        y = x * (1.0 / np.sqrt(var + np.float32(self.c["eps"]))).astype(np.float32)
        return (y * g).astype(np.float32)

    def new_cache(self, batch):
        return {"k": [None] * self.c["layers"], "v": [None] * self.c["layers"], "pos": 0, "batch": batch}

    def forward(self, tokens, cache=None):
        """tokens: int array [B, T]. Returns float32 logits [B, T, V]. If cache is given, appends to it."""
        c, w, r = self.c, self.w, self.r
        B, T = tokens.shape
        H, KV, hd = c["heads"], c["kv_heads"], c["head_dim"]
        start = cache["pos"] if cache is not None else 0
        pos = np.arange(start, start + T)
        cos, sin = self.cos[pos][None, None], self.sin[pos][None, None]
        x = r(w.embed[tokens])
        self._tap("embed", -1, x)
        for l, L in enumerate(w.layers):
            h = r(self.rmsnorm(x, L["n1"]))
            self._tap("norm1", l, h)
            q = r(h @ L["wq"].T).reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            k = r(h @ L["wk"].T).reshape(B, T, KV, hd).transpose(0, 2, 1, 3)
            v = r(h @ L["wv"].T).reshape(B, T, KV, hd).transpose(0, 2, 1, 3)
            self._tap("q", l, q); self._tap("k", l, k); self._tap("v", l, v)
            q = r(q * cos + rotate_half(q) * sin)
            k = r(k * cos + rotate_half(k) * sin)
            self._tap("rope_q", l, q); self._tap("rope_k", l, k)
            if cache is not None:
                if cache["k"][l] is not None:
                    k = np.concatenate([cache["k"][l], k], axis=2)
                    v = np.concatenate([cache["v"][l], v], axis=2)
                cache["k"][l], cache["v"][l] = k, v
            S = k.shape[2]
            g = H // KV
            qg = q.reshape(B, KV, g, T, hd)
            att = np.einsum("bkgtd,bksd->bkgts", qg, k, optimize=True) / np.float32(np.sqrt(hd))
            # causal mask: query at absolute position start+i may see keys 0..start+i
            mask = np.arange(S)[None, :] > (start + np.arange(T))[:, None]
            att = np.where(mask[None, None, None], np.float32(-np.inf), att).astype(np.float32)
            att = att - att.max(axis=-1, keepdims=True)
            p = np.exp(att)
            p = r((p / p.sum(axis=-1, keepdims=True)).astype(np.float32))
            o = np.einsum("bkgts,bksd->bkgtd", p, v, optimize=True).reshape(B, H, T, hd)
            o = r(o.astype(np.float32))
            self._tap("av", l, o)
            o = o.transpose(0, 2, 1, 3).reshape(B, T, H * hd)
            a = r(o @ L["wo"].T)
            x = r(x + a)
            self._tap("add1", l, x)
            h2 = r(self.rmsnorm(x, L["n2"]))
            self._tap("norm2", l, h2)
            gt = r(h2 @ L["wg"].T)
            up = r(h2 @ L["wu"].T)
            self._tap("gate", l, gt); self._tap("up", l, up)
            sg = r(silu(gt).astype(np.float32))
            self._tap("silu", l, sg)
            pr = r(sg * up)
            if hasattr(w, "down_transform") and getattr(w, "block_had", True):
                pr = w.down_transform(pr).astype(np.float32)
            self._tap("glu", l, pr)
            d = r(pr @ L["wd"].T)
            x = r(x + d)
            self._tap("add2", l, x)
        if cache is not None:
            cache["pos"] = start + T
        h = r(self.rmsnorm(x, w.norm))
        self._tap("final_norm", -1, h)
        return (h @ w.lm_head.T).astype(np.float32)


def greedy_generate(model, prompts, n_new, chunk=32, eos_stop=False):
    """Batched greedy decoding with a KV cache. prompts: int array [N, T0]. Returns [N, n_new] generated tokens."""
    out = []
    for i in range(0, len(prompts), chunk):
        p = prompts[i:i + chunk]
        cache = model.new_cache(len(p))
        logits = model.forward(p, cache)
        nxt = np.argmax(logits[:, -1, :], axis=-1)
        gen = [nxt]
        for _ in range(n_new - 1):
            logits = model.forward(nxt[:, None], cache)
            nxt = np.argmax(logits[:, -1, :], axis=-1)
            gen.append(nxt)
        out.append(np.stack(gen, axis=1))
    return np.concatenate(out, axis=0)


def teacher_forced_argmax(model, seqs, chunk=8):
    """Full causal pass over complete sequences [N, T]; returns argmax predictions [N, T] (prediction for t+1)."""
    out = []
    for i in range(0, len(seqs), chunk):
        logits = model.forward(seqs[i:i + chunk])
        out.append(np.argmax(logits, axis=-1))
    return np.concatenate(out, axis=0)


def top5_lowest_id(x):
    """Top-5 token ids of each row of x [R, V] (descending value, ties to the lowest id), exact for ints and floats."""
    v5 = np.partition(x, -5, axis=-1)[:, -5]
    out = np.empty((x.shape[0], 5), dtype=np.int64)
    for i in range(x.shape[0]):
        cand = np.flatnonzero(x[i] >= v5[i])
        order = np.lexsort((cand, -x[i, cand].astype(np.float64)))
        out[i] = cand[order[:5]]
    return out


def log_softmax_at(x, scale, idx):
    """log softmax(scale * x)[idx] per row, in float64. x [R, V] (int or float logits), idx [R]."""
    z = x.astype(np.float64)
    if scale is not None:
        z *= (float(scale) if np.ndim(scale) == 0 else np.asarray(scale, dtype=np.float64).reshape(-1, 1))
    m = z.max(axis=-1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(z - m).sum(axis=-1))
    return z[np.arange(len(idx)), idx] - lse


def teacher_forced_detail(model, seqs, chunk, lo, hi):
    """Teacher-forced pass that returns, for positions lo..hi-1 (prediction of token t+1 at position t):
    argmax [N, hi-lo] (identical to teacher_forced_argmax()[:, lo:hi]), top-5 ids [N, hi-lo, 5] and the
    log-probability of the next token in `seqs` [N, hi-lo]. Integer models expose logit_scale() so that the
    log-probabilities are of their real-valued logits; argmax and top-5 use the raw output."""
    scale = model.logit_scale() if hasattr(model, "logit_scale") else None
    am, t5, lp = [], [], []
    for i in range(0, len(seqs), chunk):
        logits = model.forward(seqs[i:i + chunk])
        rows = model.row_logit_scale() if hasattr(model, "row_logit_scale") else None   # per-token logit scale, if any
        am.append(np.argmax(logits, axis=-1)[:, lo:hi])
        for b in range(logits.shape[0]):      # one prompt at a time: bounded extra memory
            x = logits[b, lo:hi]
            t5.append(top5_lowest_id(x))
            lp.append(log_softmax_at(x, scale if rows is None else rows[b, lo:hi], seqs[i + b, lo + 1:hi + 1]))
        del logits
    return np.concatenate(am, axis=0), np.stack(t5), np.stack(lp)


def bf16_activations():
    return bf16_round
