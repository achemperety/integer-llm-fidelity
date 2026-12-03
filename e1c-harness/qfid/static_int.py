"""A configurable static integer recipe for Llama-architecture models, with every rescale a power-of-two shift.

All scales are powers of two. Activation scales are fixed ahead of time from a calibration set (per-tensor abs-max), or,
optionally, chosen per token at run time for the activations that enter a weight matmul; weight scales are
per-output-channel or per-tensor abs-max. Every integer intermediate is bounded by the configured bit widths, and
`bound_report()` lists the largest magnitude actually seen at each accumulation (per kind and per layer), so a recipe
can be checked against a target accumulator limit (e.g. a field size). Optional function-preserving transforms can be
applied to the float weights before quantisation, each separately: folding the RMSNorm gains into the next projections
(F), a randomised Hadamard rotation of the residual stream (H, requires F), and a block-Hadamard transform before the
down projection (B).
"""
import math
import os
from dataclasses import dataclass, field

import numpy as np

from .intops import clip_bits, imatmul, iein, pow2_exponent, round_shift
from .llama import rotate_half

PER_TOKEN_TENSORS = ("norm1", "norm2", "final_norm", "av", "glu")   # activations that enter a weight matmul


@dataclass
class StaticRecipe:
    name: str
    act_bits: int = 10            # activations entering matmuls (norm outputs, q/k/v, attention output, MLP inputs)
    resid_bits: int = 20          # residual stream
    w_bits: dict = field(default_factory=lambda: {"wq": 10, "wk": 10, "wv": 10, "wo": 10, "wg": 10, "wu": 10, "wd": 9, "lm": 10})
    per_channel: bool = True      # per-output-channel weight scales (else per-tensor)
    rope_bits: int = 12           # cos/sin table
    qk_bits: int = 12             # q and k after RoPE
    prob_bits: int = 12           # softmax probabilities in [0, 2^prob_bits]
    exp_frac_bits: int = 8        # exp-table input resolution 2^-exp_frac_bits
    exp_index_bits: int = 12      # exp-table length 2^exp_index_bits (covers [-2^(index-frac), 0])
    norm_trunc_bits: int = 10     # residual truncated to this width before squaring (RMS statistic)
    rsqrt_bits: int = 9           # mantissa bits of the reciprocal RMS
    gamma_bits: int = 8           # RMSNorm gain (ignored when gains are folded)
    norm_u_bits: int = 18         # x/rms before the gain is applied
    rotate: bool = False          # shorthand for fold + res_rot + block_had (the E1 R4 transform)
    had_block: int = 512
    seed: int = 0
    fold: bool = None             # F: fold RMSNorm gains into the next projections (default: rotate)
    res_rot: bool = None          # H: randomised Hadamard rotation of the residual stream (default: rotate; needs fold)
    block_had: bool = None        # B: block Hadamard before the down projection (default: rotate)
    rms_shift: str = "fixed"      # "fixed": truncate by resid_bits - norm_trunc_bits; "per_token": smallest shift per token
    act_scale: str = "static"     # "static", or "per_token" for the PER_TOKEN_TENSORS (needs fold)
    norm_in_bits: int = None      # if set and < resid_bits: residual truncated to this width before the x * rsqrt product
    bos_kv_const: bool = False    # replace position 0's key/value (always BOS) by float64 constants on the recipe's grid
    kv_diag: bool = False         # log the BOS key/value error and per-position key/value of the first forward call

    def __post_init__(self):
        for k in ("fold", "res_rot", "block_had"):
            if getattr(self, k) is None:
                setattr(self, k, bool(self.rotate))
        if self.res_rot and not self.fold:
            raise ValueError("the residual rotation is function-preserving only with folded gains")
        if self.rms_shift not in ("fixed", "per_token") or self.act_scale not in ("static", "per_token"):
            raise ValueError("bad rms_shift / act_scale")
        if self.act_scale == "per_token" and not self.fold:
            raise ValueError("per-token activation exponents are implemented for folded gains only")

    @property
    def transformed(self):
        return self.fold or self.res_rot or self.block_had


def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    if H.shape[0] != n:
        raise ValueError("Hadamard size must be a power of two")
    return H


class RotatedWeights:
    """Float weights with the selected function-preserving transforms applied (exact in exact arithmetic).
    fold: RMSNorm gains into the next projections; res_rot: residual rotation Q; block_had: W_d H_b / b."""

    def __init__(self, w, had_block=512, seed=0, fold=True, res_rot=True, block_had=True):
        if res_rot and not fold:
            raise ValueError("res_rot needs fold")
        c = w.cfg
        d, f = c["hidden"], c["inter"]
        rng = np.random.default_rng(seed)
        Q = (hadamard(d) * rng.choice([-1.0, 1.0], size=d)[None, :]) / math.sqrt(d)   # orthogonal, Q^T Q = I
        Q = Q.astype(np.float64)
        while f % had_block:            # largest power-of-two block (<= requested) that divides the MLP width
            had_block //= 2
        self.had_block = had_block
        self.fold, self.res_rot, self.block_had = fold, res_rot, block_had
        Hb = hadamard(had_block)
        self.cfg = c
        rq = (lambda a: a @ Q) if res_rot else (lambda a: a)          # read side: W -> W Q
        wq_ = (lambda a: Q.T @ a) if res_rot else (lambda a: a)      # write side: W -> Q^T W
        self.embed = rq(w.embed.astype(np.float64)).astype(np.float32)
        if fold:
            self.norm = np.ones_like(w.norm)
            self.lm_head = rq(w.lm_head.astype(np.float64) * w.norm.astype(np.float64)[None, :]).astype(np.float32)
        else:
            self.norm = w.norm
            self.lm_head = w.lm_head
        self.layers = []
        for L in w.layers:
            g1, g2 = L["n1"].astype(np.float64), L["n2"].astype(np.float64)
            R = {}
            for k in ("wq", "wk", "wv"):
                R[k] = rq(L[k].astype(np.float64) * (g1[None, :] if fold else 1.0)).astype(np.float32)
            for k in ("wg", "wu"):
                R[k] = rq(L[k].astype(np.float64) * (g2[None, :] if fold else 1.0)).astype(np.float32)
            R["wo"] = wq_(L["wo"].astype(np.float64)).astype(np.float32)
            wd = wq_(L["wd"].astype(np.float64))                                   # [d, f]
            if block_had:
                wd = wd.reshape(d, f // had_block, had_block) @ Hb / had_block     # W_d H_b / b (block-diagonal H_b)
            R["wd"] = wd.reshape(d, f).astype(np.float32)
            if fold:
                R["n1"] = np.ones_like(L["n1"]); R["n2"] = np.ones_like(L["n2"])
            else:
                R["n1"] = L["n1"]; R["n2"] = L["n2"]
            self.layers.append(R)

    def down_transform(self, pr):
        """Block Hadamard (unnormalised) applied before the down projection."""
        b = self.had_block
        sh = pr.shape
        Hb = hadamard(b)
        return (pr.reshape(*sh[:-1], sh[-1] // b, b) @ Hb).reshape(sh)


def bos_kv_float64(w, cfg, bos_id):
    """Keys and values of the single token `bos_id` at position 0, per layer, in float64, from float weights `w`
    (FloatWeights or RotatedWeights: function-preserving transforms do not change keys or values). At position 0 RoPE
    is the identity and attention sees only the token itself, so the attention output equals its value.
    Returns (K, V): lists over layers of arrays [kv_heads, head_dim]."""
    H, KV, hd, eps = cfg["heads"], cfg["kv_heads"], cfg["head_dim"], float(cfg["eps"])
    g = H // KV
    f = lambda a: np.asarray(a, dtype=np.float64)  # noqa: E731

    def norm(x, gain):
        return x / np.sqrt(np.mean(x * x) + eps) * f(gain)

    x = f(w.embed[bos_id])
    Ks, Vs = [], []
    for L in w.layers:
        h = norm(x, L["n1"])
        k = (f(L["wk"]) @ h).reshape(KV, hd)
        v = (f(L["wv"]) @ h).reshape(KV, hd)
        Ks.append(k); Vs.append(v)
        o = np.repeat(v, g, axis=0).reshape(H * hd)            # each query head reads its KV group's value
        x = x + f(L["wo"]) @ o
        h2 = norm(x, L["n2"])
        gt, up = f(L["wg"]) @ h2, f(L["wu"]) @ h2
        pr = gt / (1.0 + np.exp(-gt)) * up
        if hasattr(w, "down_transform") and getattr(w, "block_had", True):
            pr = w.down_transform(pr[None])[0]
        x = x + f(L["wd"]) @ pr
    return Ks, Vs


def _signed_max_log2(bits):
    return bits - 1   # |v| <= 2^(bits-1) for a bits-wide signed integer


class StaticIntModel:
    def __init__(self, w, recipe, calib, N):
        """w: FloatWeights (or RotatedWeights when recipe.transformed); calib: (name, layer) -> abs-max from a float pass."""
        self.w, self.c, self.r, self.cal, self.N = w, w.cfg, recipe, calib, N
        self.bounds = {}          # per kind, max over layers (as E1)
        self.bounds_layer = {}    # per kind and layer
        self.sat = {}
        self.sat_pos0 = {}        # saturations at sequence position 0 (only counted in passes that start at 0)
        self.add_static = {}      # static worst-case log2 of the residual-add sum before saturation, per layer
        self.rms_err = {}         # reciprocal-RMS relative error, first forward call only: tag -> list of arrays
        self._calls = 0
        self._start = 0
        self.row_logit_exp = None # per-token logit exponent of the last forward (per-token final norm), else None
        self.bos_id = None
        self.bos_k = self.bos_v = None    # integer constants per layer [KV, hd] (on the rope_k / v grids)
        self.bos_kf = self.bos_vf = None  # float64 constants
        self.bos_clipped = 0
        self.bos_err = {}                 # layer -> relative error of the integer-computed BOS key / value vs float64
        self.kv_store = {}                # layer -> (k, v) dequantised, as used, first forward call (kv_diag)
        r, c = recipe, self.c
        if r.transformed and not isinstance(w, RotatedWeights):
            raise ValueError("recipe with F/H/B needs RotatedWeights")
        self.e = {}  # power-of-two exponents of activation scales
        for (nm, l), a in calib.items():
            bits = self._bits_of(nm)
            if bits:
                self.e[(nm, l)] = pow2_exponent(a, bits)
        self.e_emb = pow2_exponent(float(np.abs(w.embed).max()), r.resid_bits)
        self.E = clip_bits(np.rint(w.embed / 2.0 ** self.e_emb).astype(np.int64), r.resid_bits).astype(np.int32 if r.resid_bits <= 32 else np.int64)
        self.L = []
        for Lw in w.layers:
            q = {}
            for k in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
                q[k], q["e_" + k] = self._quant_w(Lw[k], r.w_bits[k])
            if not r.fold:
                for k in ("n1", "n2"):
                    eg = pow2_exponent(float(np.abs(Lw[k]).max()), r.gamma_bits)
                    q[k], q["e_" + k] = clip_bits(np.rint(Lw[k] / 2.0 ** eg).astype(np.int64), r.gamma_bits), eg
            self.L.append(q)
        self.lm, self.e_lm = self._quant_w(w.lm_head, r.w_bits["lm"])
        if not r.fold:
            eg = pow2_exponent(float(np.abs(w.norm).max()), r.gamma_bits)
            self.fn, self.e_fn = clip_bits(np.rint(w.norm / 2.0 ** eg).astype(np.int64), r.gamma_bits), eg
        hd = c["head_dim"]
        inv = (1.0 / (c["theta"] ** (np.arange(0, hd, 2) / hd))).astype(np.float64)
        ang = np.arange(N)[:, None] * inv[None, :]
        cos, sin = np.cos(ang), np.sin(ang)
        cos, sin = np.concatenate([cos, cos], -1), np.concatenate([sin, sin], -1)
        self.e_cs = -(r.rope_bits - 1)
        self.cos_q = clip_bits(np.rint(cos / 2.0 ** self.e_cs).astype(np.int64), r.rope_bits)
        self.sin_q = clip_bits(np.rint(sin / 2.0 ** self.e_cs).astype(np.int64), r.rope_bits)
        n_idx = 1 << r.exp_index_bits
        idx = np.arange(-(n_idx - 1), 1)
        self.exp_tab = np.rint(np.exp(idx / 2.0 ** r.exp_frac_bits) * 2.0 ** r.prob_bits).astype(np.int64)
        # design (worst-case) accumulator magnitudes, log2, from the widths alone (used by the static add bound)
        a1 = _signed_max_log2(r.act_bits)
        self.acc_design = {"acc_o": a1 + _signed_max_log2(r.w_bits["wo"]) + math.log2(c["heads"] * hd),
                           "acc_down": a1 + _signed_max_log2(r.w_bits["wd"]) + math.log2(c["inter"])}

    def set_bos_constants(self, Kf, Vf, bos_id):
        """Float64 BOS keys/values per layer -> integers on this recipe's calibrated rope_k / v grids (clip counted)."""
        r = self.r
        self.bos_id, self.bos_kf, self.bos_vf = int(bos_id), Kf, Vf
        self.bos_k, self.bos_v = [], []
        for l, (k, v) in enumerate(zip(Kf, Vf)):
            kq = np.rint(k / 2.0 ** self.e[("rope_k", l)]).astype(np.int64)
            vq = np.rint(v / 2.0 ** self.e[("v", l)]).astype(np.int64)
            kc, vc = clip_bits(kq, r.qk_bits), clip_bits(vq, r.act_bits)
            self.bos_clipped += int(np.count_nonzero(kc != kq) + np.count_nonzero(vc != vq))
            self.bos_k.append(kc); self.bos_v.append(vc)

    # ---- helpers
    def _bits_of(self, nm):
        r = self.r
        return {"norm1": r.act_bits, "norm2": r.act_bits, "final_norm": r.act_bits, "q": r.act_bits, "k": r.act_bits,
                "v": r.act_bits, "rope_q": r.qk_bits, "rope_k": r.qk_bits, "av": r.act_bits, "add1": r.resid_bits,
                "add2": r.resid_bits, "gate": r.act_bits, "up": r.act_bits, "silu": r.act_bits, "glu": r.act_bits,
                "embed": None}.get(nm)

    def _quant_w(self, W, bits):
        if self.r.per_channel:
            a = np.abs(W).max(axis=1)
            e = np.array([pow2_exponent(x, bits) for x in a], dtype=np.int64)
            Wq = clip_bits(np.rint(W / (2.0 ** e)[:, None]).astype(np.int64), bits)
        else:
            e0 = pow2_exponent(float(np.abs(W).max()), bits)
            e = np.full(W.shape[0], e0, dtype=np.int64)
            Wq = clip_bits(np.rint(W / 2.0 ** e0).astype(np.int64), bits)
        return Wq.astype(np.float64 if os.environ.get("QFID_F64_CACHE") == "1" else np.int16), e

    def _note(self, tag, v, layer=None):
        m = int(np.abs(v).max(initial=0))
        self.bounds[tag] = max(self.bounds.get(tag, 0), m)
        if layer is not None:
            k = f"{tag}.{layer}"
            self.bounds_layer[k] = max(self.bounds_layer.get(k, 0), m)

    def _sat(self, v, bits, tag, t_axis=1):
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        bad = (v < lo) | (v > hi)
        n = int(np.count_nonzero(bad))
        if n:
            self.sat[tag] = self.sat.get(tag, 0) + n
            if self._start == 0:
                n0 = int(np.count_nonzero(np.take(bad, 0, axis=t_axis)))
                if n0:
                    self.sat_pos0[tag] = self.sat_pos0.get(tag, 0) + n0
        return np.clip(v, lo, hi)

    def _rq(self, acc, e_in, e_out, bits, tag, t_axis=1):
        """acc at scale 2^e_in (scalar or broadcastable array) -> bits-wide integer at 2^e_out (shift + clamp)."""
        return self._sat(round_shift(acc, np.asarray(e_out) - np.asarray(e_in)), bits, tag, t_axis)

    def _rq_token(self, v, e_in, bits, tag):
        """Per-token power-of-two requantisation of v [..., X] (scale 2^e_in, scalar or [..., 1]): for each token the
        smallest shift s >= 0 at which every element fits in `bits` signed bits after round-half-up. Returns
        (integer [..., X], exponent [..., 1])."""
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        vmax = v.max(axis=-1, keepdims=True)
        vmin = v.min(axis=-1, keepdims=True)
        s = np.zeros(vmax.shape, dtype=np.int64)
        for _ in range(64):
            bad = (round_shift(vmax, s) > hi) | (round_shift(vmin, s) < lo)
            if not bad.any():
                break
            s = s + bad
        else:
            raise OverflowError("per-token shift search did not converge")
        out = self._sat(round_shift(v, s), bits, tag)   # never saturates; counted for the record
        return out, np.asarray(e_in) + s

    def _linear(self, a, e_a, Wq, e_w, tag, layer=None):
        acc = imatmul(a, Wq)
        self._note(tag, acc, layer)
        return acc, e_a + e_w  # per-output-channel exponent array ([..., 1] per-token exponents broadcast to [..., N])

    def rmsnorm(self, x, e_x, gq, e_g, e_out, tag, layer=None):
        """Returns (normalised activation, its exponent). The exponent is e_out (static) or a per-token array."""
        r = self.r
        d = x.shape[-1]
        if r.rms_shift == "fixed":
            sh = r.resid_bits - r.norm_trunc_bits
            xt = round_shift(x, sh)
        else:
            L = (1 << (r.norm_trunc_bits - 1)) - 1
            xmax = x.max(axis=-1, keepdims=True)
            xmin = x.min(axis=-1, keepdims=True)
            sh = np.zeros(xmax.shape, dtype=np.int64)
            for _ in range(64):
                bad = (round_shift(xmax, sh) > L) | (round_shift(xmin, sh) < -L - 1)
                if not bad.any():
                    break
                sh = sh + bad
            xt = round_shift(x, sh)
            sh = sh[..., 0]
        S = np.sum(xt * xt, axis=-1)
        self._note("norm_sumsq", S, layer)
        rms = np.sqrt(np.maximum(S, 1) / d) * 2.0 ** sh   # in units of x
        inv = 1.0 / rms
        k = np.floor(np.log2(inv)) - (r.rsqrt_bits - 1)
        mant = np.rint(inv / 2.0 ** k)                                                     # rsqrt_bits-bit mantissa
        if self._calls == 0:     # diagnostic: reciprocal-RMS relative error against the exact RMS of the same integer x
            xf = x.astype(np.float64)
            exact = 1.0 / np.sqrt(np.maximum(np.mean(xf * xf, axis=-1), 1e-300))
            self.rms_err.setdefault(tag, []).append(mant * 2.0 ** k / exact - 1.0)
        D = 0
        xs = x
        if r.norm_in_bits is not None and r.resid_bits > r.norm_in_bits:
            D = r.resid_bits - r.norm_in_bits
            xs = round_shift(x, D)
        t = xs * mant.astype(np.int64)[..., None]
        self._note("norm_prod", t, layer)
        kk = k[..., None].astype(np.int64) + D       # t represents x/rms at scale 2^kk
        # With a gain, first requantise x/rms to norm_u_bits at a fixed scale that covers sqrt(d), multiply by the gain,
        # then requantise to act_bits.
        if gq is not None:
            e_u = pow2_exponent(math.sqrt(d), r.norm_u_bits)
            u = self._sat(round_shift(t, e_u - kk), r.norm_u_bits, tag + ".pre")
            v = u * gq
            self._note("norm_gain_prod", v, layer)
            return self._rq(v, e_u + e_g, e_out, r.act_bits, tag), e_out
        if r.act_scale == "per_token":
            return self._rq_token(t, kk, r.act_bits, tag)
        return self._rq(t, kk, e_out, r.act_bits, tag), e_out

    def softmax(self, A, mask, e_qk):
        r = self.r
        Mx = np.max(np.where(mask, np.iinfo(np.int64).min, A), axis=-1, keepdims=True)
        t = A - Mx
        lhd = math.log2(self.c["head_dim"]) / 2
        if lhd != int(lhd):
            raise ValueError("power-of-two-only recipe needs sqrt(head_dim) to be a power of two")
        idx = round_shift(t, -(e_qk - int(lhd) + r.exp_frac_bits))  # t*2^e_qk/sqrt(hd) in units of 2^-exp_frac_bits
        n_idx = 1 << r.exp_index_bits
        idx = np.clip(idx, -(n_idx - 1), 0)
        ex = np.where(mask, 0, self.exp_tab[idx + (n_idx - 1)])
        tot = ex.sum(axis=-1, keepdims=True)
        p = (2 * ex * (1 << r.prob_bits) + tot) // (2 * tot)   # round(ex * 2^prob_bits / tot)
        return p

    def _residual_add(self, x, e_x, acc, e_acc, e_new, tag, layer, acc_kind):
        a = round_shift(x, e_new - e_x)
        b = round_shift(acc, np.asarray(e_new) - np.asarray(e_acc))
        s = a + b
        self._note("add_pre", s, layer)
        # static worst case of the same sum from the design bounds and the shifts actually used (log2)
        kx = int(np.min(np.asarray(e_new) - np.asarray(e_x)))
        ka = int(np.min(np.asarray(e_new) - np.asarray(e_acc)))
        wc = 2.0 ** (_signed_max_log2(self.r.resid_bits) - kx) + 2.0 ** (self.acc_design[acc_kind] - ka)
        key = f"{tag}"
        self.add_static[key] = max(self.add_static.get(key, 0.0), math.log2(wc))
        return self._sat(s, self.r.resid_bits, tag)

    # ---- model
    def new_cache(self, batch):
        return {"k": [None] * self.c["layers"], "v": [None] * self.c["layers"], "pos": 0}

    def forward(self, tokens, cache=None):
        c, r = self.c, self.r
        nb, T = tokens.shape
        H, KV, hd = c["heads"], c["kv_heads"], c["head_dim"]
        g = H // KV
        start = cache["pos"] if cache is not None else 0
        self._start = start
        pos = np.arange(start, start + T)
        if start + T > self.N:
            raise ValueError("sequence longer than the RoPE table")
        cosq, sinq = self.cos_q[pos][None, None], self.sin_q[pos][None, None]
        x, e_x = self.E[tokens].astype(np.int64), self.e_emb
        pt = r.act_scale == "per_token"
        if r.bos_kv_const:
            if self.bos_k is None:
                raise RuntimeError("bos_kv_const recipe without constants (set_bos_constants)")
            if start == 0 and not np.all(tokens[:, 0] == self.bos_id):
                raise ValueError("position 0 is not BOS: the BOS key/value constants do not apply")
        first = self._calls == 0 and start == 0
        for l, q in enumerate(self.L):
            E = lambda nm: self.e[(nm, l)]  # noqa: E731
            h, e_h = self.rmsnorm(x, e_x, None if r.fold else q["n1"], None if r.fold else q["e_n1"], E("norm1"), f"norm1.{l}", l)
            proj = {}
            for nm, k, heads in (("q", "wq", H), ("k", "wk", KV), ("v", "wv", KV)):
                acc, e_acc = self._linear(h, e_h, q[k], q["e_" + k], f"acc_{nm}", l)
                proj[nm] = self._rq(acc, e_acc, E(nm), r.act_bits, f"{nm}.{l}").reshape(nb, T, heads, hd).transpose(0, 2, 1, 3)
            t_q = proj["q"] * cosq + rotate_half(proj["q"]) * sinq
            t_k = proj["k"] * cosq + rotate_half(proj["k"]) * sinq
            self._note("rope_acc", t_q, l); self._note("rope_acc", t_k, l)
            rq = self._rq(t_q, E("q") + self.e_cs, E("rope_q"), r.qk_bits, f"rope_q.{l}", t_axis=2)
            rk = self._rq(t_k, E("k") + self.e_cs, E("rope_k"), r.qk_bits, f"rope_k.{l}", t_axis=2)
            vv = proj["v"]
            if first and self.bos_kf is not None and np.all(tokens[:, 0] == self.bos_id):
                # integer-computed BOS key/value (before any substitution) against the float64 constants
                kd = rk[0, :, 0, :] * 2.0 ** E("rope_k"); vd = vv[0, :, 0, :] * 2.0 ** E("v")
                self.bos_err[l] = {"k": float(np.linalg.norm(kd - self.bos_kf[l]) / np.linalg.norm(self.bos_kf[l])),
                                   "v": float(np.linalg.norm(vd - self.bos_vf[l]) / np.linalg.norm(self.bos_vf[l]))}
            if r.bos_kv_const and start == 0:
                rk = rk.copy(); vv = vv.copy()
                rk[:, :, 0, :] = self.bos_k[l][None]
                vv[:, :, 0, :] = self.bos_v[l][None]
            if first and r.kv_diag:
                self.kv_store[l] = ((rk * 2.0 ** E("rope_k")).astype(np.float32), (vv * 2.0 ** E("v")).astype(np.float32))
            if cache is not None:
                if cache["k"][l] is not None:
                    rk = np.concatenate([cache["k"][l], rk], axis=2)
                    vv = np.concatenate([cache["v"][l], vv], axis=2)
                cache["k"][l], cache["v"][l] = rk, vv
            S = rk.shape[2]
            A = iein("bkgtd,bksd->bkgts", rq.reshape(nb, KV, g, T, hd), rk)
            self._note("qk_acc", A, l)
            mask = np.arange(S)[None, :] > (start + np.arange(T))[:, None]
            P = self.softmax(A, mask, E("rope_q") + E("rope_k"))
            av = iein("bkgts,bksd->bkgtd", P, vv).reshape(nb, H, T, hd)
            self._note("pv_acc", av, l)
            if pt:
                o, e_o = self._rq_token(av.transpose(0, 2, 1, 3).reshape(nb, T, H * hd), E("v") - r.prob_bits, r.act_bits, f"av.{l}")
            else:
                av = self._rq(av, E("v") - r.prob_bits, E("av"), r.act_bits, f"av.{l}", t_axis=2)
                o, e_o = av.transpose(0, 2, 1, 3).reshape(nb, T, H * hd), E("av")
            acc, e_acc = self._linear(o, e_o, q["wo"], q["e_wo"], "acc_o", l)
            e_new = E("add1")
            x = self._residual_add(x, e_x, acc, e_acc, e_new, f"add1.{l}", l, "acc_o")
            e_x = e_new
            h2, e_h2 = self.rmsnorm(x, e_x, None if r.fold else q["n2"], None if r.fold else q["e_n2"], E("norm2"), f"norm2.{l}", l)
            ga, e_ga = self._linear(h2, e_h2, q["wg"], q["e_wg"], "acc_gate", l)
            ua, e_ua = self._linear(h2, e_h2, q["wu"], q["e_wu"], "acc_up", l)
            gq = self._rq(ga, e_ga, E("gate"), r.act_bits, f"gate.{l}")
            uq = self._rq(ua, e_ua, E("up"), r.act_bits, f"up.{l}")
            gv = gq * 2.0 ** E("gate")
            sil = self._sat(np.rint((gv / (1.0 + np.exp(-gv))) / 2.0 ** E("silu")).astype(np.int64), r.act_bits, f"silu.{l}")
            pr = sil * uq
            self._note("glu_prod", pr, l)
            e_pr = E("silu") + E("up")
            if r.block_had:
                pr = self.w.down_transform(pr).astype(np.int64)
                self._note("glu_had", pr, l)
            if pt:
                pq, e_pq = self._rq_token(pr, e_pr, r.act_bits, f"glu.{l}")
            else:
                pq, e_pq = self._rq(pr, e_pr, E("glu"), r.act_bits, f"glu.{l}"), E("glu")
            acc, e_acc = self._linear(pq, e_pq, q["wd"], q["e_wd"], "acc_down", l)
            e_new = E("add2")
            x = self._residual_add(x, e_x, acc, e_acc, e_new, f"add2.{l}", l, "acc_down")
            e_x = e_new
        if cache is not None:
            cache["pos"] = start + T
        h, e_h = self.rmsnorm(x, e_x, None if r.fold else self.fn, None if r.fold else self.e_fn, self.e[("final_norm", -1)], "final_norm")
        acc = imatmul(h, self.lm)
        self._note("acc_lm", acc)
        sh = self.e_lm - self.e_lm.min()
        out = np.left_shift(acc, sh[None, None, :])   # common scale across output channels; argmax-ready
        self._note("logits_aligned", out)
        self.row_logit_exp = (np.asarray(e_h)[..., 0] + int(self.e_lm.min())) if np.ndim(e_h) else None
        self._calls += 1
        return out

    def logit_scale(self):
        """Real value of one unit of the returned (common-scale) logits (static final norm only; see row_logit_scale)."""
        return 2.0 ** (int(self.e[("final_norm", -1)]) + int(self.e_lm.min()))

    def row_logit_scale(self):
        """Per-position real value of one logit unit for the last forward call ([nb, T]), or None if it is uniform."""
        return None if self.row_logit_exp is None else 2.0 ** self.row_logit_exp.astype(np.float64)

    def bound_report(self):
        return {k: (v, round(math.log2(v), 2) if v > 0 else None) for k, v in sorted(self.bounds.items())}

    def layer_bound_report(self):
        return {k: (round(math.log2(v), 2) if v > 0 else None) for k, v in sorted(self.bounds_layer.items())}

    def rms_error_report(self):
        """Per norm tag: median and 99th percentile of |relative error| at position 0 and at positions >= 1."""
        out = {}
        for tag, arrs in sorted(self.rms_err.items()):
            a = np.abs(np.concatenate([x.reshape(x.shape[0], -1) for x in arrs], axis=0))
            p0, rest = a[:, 0], a[:, 1:].ravel()
            out[tag] = {"pos0_median": float(np.median(p0)), "rest_median": float(np.median(rest)),
                        "rest_p99": float(np.quantile(rest, 0.99)), "rest_max": float(rest.max())}
        return out
