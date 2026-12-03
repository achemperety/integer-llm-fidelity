"""A configurable static integer recipe for Llama-architecture models, with every rescale a power-of-two shift.

All scales are powers of two and are fixed ahead of time from a calibration set (per-tensor abs-max for activations;
per-output-channel or per-tensor abs-max for weights). Every integer intermediate is bounded by the configured bit
widths, and `bound_report()` lists the largest magnitude actually seen at each accumulation, so a recipe can be checked
against a target accumulator limit (e.g. a field size). Optional function-preserving rotations (folding the RMSNorm
gains into the next projections, a randomised Hadamard rotation of the residual stream, and a block-Hadamard transform
before the down projection) can be applied to the float weights before quantisation.
"""
import math
import os
from dataclasses import dataclass, field

import numpy as np

from .intops import clip_bits, imatmul, iein, pow2_exponent, round_shift
from .llama import rotate_half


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
    rotate: bool = False          # fold gains + residual Hadamard rotation + block Hadamard before down projection
    had_block: int = 512
    seed: int = 0


def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    if H.shape[0] != n:
        raise ValueError("Hadamard size must be a power of two")
    return H


class RotatedWeights:
    """Float weights with gains folded and rotations applied; function-preserving in exact arithmetic."""

    def __init__(self, w, had_block=512, seed=0):
        c = w.cfg
        d, f = c["hidden"], c["inter"]
        rng = np.random.default_rng(seed)
        Q = (hadamard(d) * rng.choice([-1.0, 1.0], size=d)[None, :]) / math.sqrt(d)   # orthogonal, Q^T Q = I
        Q = Q.astype(np.float64)
        while f % had_block:            # largest power-of-two block (<= requested) that divides the MLP width
            had_block //= 2
        self.had_block = had_block
        Hb = hadamard(had_block)
        self.cfg = c
        self.embed = (w.embed.astype(np.float64) @ Q).astype(np.float32)
        self.norm = np.ones_like(w.norm)
        self.lm_head = ((w.lm_head.astype(np.float64) * w.norm.astype(np.float64)[None, :]) @ Q).astype(np.float32)
        self.layers = []
        for L in w.layers:
            g1, g2 = L["n1"].astype(np.float64), L["n2"].astype(np.float64)
            R = {}
            for k in ("wq", "wk", "wv"):
                R[k] = ((L[k].astype(np.float64) * g1[None, :]) @ Q).astype(np.float32)
            for k in ("wg", "wu"):
                R[k] = ((L[k].astype(np.float64) * g2[None, :]) @ Q).astype(np.float32)
            R["wo"] = (Q.T @ L["wo"].astype(np.float64)).astype(np.float32)
            wd = Q.T @ L["wd"].astype(np.float64)                                # [d, f]
            wd = wd.reshape(d, f // had_block, had_block) @ Hb / had_block       # W_d H_b / b (block-diagonal H_b)
            R["wd"] = wd.reshape(d, f).astype(np.float32)
            R["n1"] = np.ones_like(L["n1"]); R["n2"] = np.ones_like(L["n2"])
            self.layers.append(R)

    def down_transform(self, pr):
        """Block Hadamard (unnormalised) applied before the down projection."""
        b = self.had_block
        sh = pr.shape
        Hb = hadamard(b)
        return (pr.reshape(*sh[:-1], sh[-1] // b, b) @ Hb).reshape(sh)


class StaticIntModel:
    def __init__(self, w, recipe, calib, N):
        """w: FloatWeights (or RotatedWeights when recipe.rotate); calib: (name, layer) -> abs-max from a float pass."""
        self.w, self.c, self.r, self.cal, self.N = w, w.cfg, recipe, calib, N
        self.bounds = {}
        self.sat = {}
        r, c = recipe, self.c
        self.e = {}  # power-of-two exponents of activation scales
        for (nm, l), a in calib.items():
            bits = self._bits_of(nm)
            if bits:
                self.e[(nm, l)] = pow2_exponent(a, bits)
        self.e_emb = pow2_exponent(float(np.abs(w.embed).max()), r.resid_bits)
        self.E = clip_bits(np.rint(w.embed / 2.0 ** self.e_emb).astype(np.int64), r.resid_bits).astype(np.int32)
        self.L = []
        for Lw in w.layers:
            q = {}
            for k in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
                q[k], q["e_" + k] = self._quant_w(Lw[k], r.w_bits[k])
            if not r.rotate:
                for k in ("n1", "n2"):
                    eg = pow2_exponent(float(np.abs(Lw[k]).max()), r.gamma_bits)
                    q[k], q["e_" + k] = clip_bits(np.rint(Lw[k] / 2.0 ** eg).astype(np.int64), r.gamma_bits), eg
            self.L.append(q)
        self.lm, self.e_lm = self._quant_w(w.lm_head, r.w_bits["lm"])
        if not r.rotate:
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

    def _note(self, tag, v):
        m = int(np.abs(v).max(initial=0))
        self.bounds[tag] = max(self.bounds.get(tag, 0), m)

    def _sat(self, v, bits, tag):
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        n = int(np.count_nonzero((v < lo) | (v > hi)))
        if n:
            self.sat[tag] = self.sat.get(tag, 0) + n
        return np.clip(v, lo, hi)

    def _rq(self, acc, e_in, e_out, bits, tag):
        """acc at scale 2^e_in (scalar or per-last-axis array) -> bits-wide integer at 2^e_out (shift + clamp)."""
        return self._sat(round_shift(acc, e_out - np.asarray(e_in)), bits, tag)

    def _linear(self, a, e_a, Wq, e_w, tag):
        acc = imatmul(a, Wq)
        self._note(tag, acc)
        return acc, e_a + e_w  # per-output-channel exponent array

    def rmsnorm(self, x, e_x, gq, e_g, e_out, tag):
        r = self.r
        xt = round_shift(x, r.resid_bits - r.norm_trunc_bits)
        S = np.sum(xt * xt, axis=-1)
        self._note("norm_sumsq", S)
        d = x.shape[-1]
        rms = np.sqrt(np.maximum(S, 1) / d) * 2.0 ** (r.resid_bits - r.norm_trunc_bits)   # in units of x
        inv = 1.0 / rms
        k = np.floor(np.log2(inv)) - (r.rsqrt_bits - 1)
        mant = np.rint(inv / 2.0 ** k)                                                     # rsqrt_bits-bit mantissa
        t = x * mant.astype(np.int64)[..., None]
        self._note("norm_prod", t)
        # t represents x/rms at scale 2^k (|x/rms| <= sqrt(d)). With a gain, first requantise x/rms to norm_u_bits at a
        # fixed scale that covers sqrt(d), multiply by the gain, then requantise to act_bits.
        if gq is not None:
            e_u = pow2_exponent(math.sqrt(d), r.norm_u_bits)
            u = self._sat(round_shift(t, e_u - k[..., None].astype(np.int64)), r.norm_u_bits, tag + ".pre")
            v = u * gq
            self._note("norm_gain_prod", v)
            return self._rq(v, e_u + e_g, e_out, r.act_bits, tag)
        return self._rq(t, k[..., None].astype(np.int64), e_out, r.act_bits, tag)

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

    # ---- model
    def new_cache(self, batch):
        return {"k": [None] * self.c["layers"], "v": [None] * self.c["layers"], "pos": 0}

    def forward(self, tokens, cache=None):
        c, r = self.c, self.r
        nb, T = tokens.shape
        H, KV, hd = c["heads"], c["kv_heads"], c["head_dim"]
        g = H // KV
        start = cache["pos"] if cache is not None else 0
        pos = np.arange(start, start + T)
        if start + T > self.N:
            raise ValueError("sequence longer than the RoPE table")
        cosq, sinq = self.cos_q[pos][None, None], self.sin_q[pos][None, None]
        x, e_x = self.E[tokens].astype(np.int64), self.e_emb
        for l, q in enumerate(self.L):
            E = lambda nm: self.e[(nm, l)]  # noqa: E731
            h = self.rmsnorm(x, e_x, None if r.rotate else q["n1"], None if r.rotate else q["e_n1"], E("norm1"), f"norm1.{l}")
            proj = {}
            for nm, k, heads in (("q", "wq", H), ("k", "wk", KV), ("v", "wv", KV)):
                acc, e_acc = self._linear(h, E("norm1"), q[k], q["e_" + k], f"acc_{nm}")
                proj[nm] = self._rq(acc, e_acc, E(nm), r.act_bits, f"{nm}.{l}").reshape(nb, T, heads, hd).transpose(0, 2, 1, 3)
            t_q = proj["q"] * cosq + rotate_half(proj["q"]) * sinq
            t_k = proj["k"] * cosq + rotate_half(proj["k"]) * sinq
            self._note("rope_acc", t_q); self._note("rope_acc", t_k)
            rq = self._rq(t_q, E("q") + self.e_cs, E("rope_q"), r.qk_bits, f"rope_q.{l}")
            rk = self._rq(t_k, E("k") + self.e_cs, E("rope_k"), r.qk_bits, f"rope_k.{l}")
            vv = proj["v"]
            if cache is not None:
                if cache["k"][l] is not None:
                    rk = np.concatenate([cache["k"][l], rk], axis=2)
                    vv = np.concatenate([cache["v"][l], vv], axis=2)
                cache["k"][l], cache["v"][l] = rk, vv
            S = rk.shape[2]
            A = iein("bkgtd,bksd->bkgts", rq.reshape(nb, KV, g, T, hd), rk)
            self._note("qk_acc", A)
            mask = np.arange(S)[None, :] > (start + np.arange(T))[:, None]
            P = self.softmax(A, mask, E("rope_q") + E("rope_k"))
            av = iein("bkgts,bksd->bkgtd", P, vv).reshape(nb, H, T, hd)
            self._note("pv_acc", av)
            av = self._rq(av, E("v") - r.prob_bits, E("av"), r.act_bits, f"av.{l}")
            o = av.transpose(0, 2, 1, 3).reshape(nb, T, H * hd)
            acc, e_acc = self._linear(o, E("av"), q["wo"], q["e_wo"], "acc_o")
            e_new = E("add1")
            x = self._sat(round_shift(x, e_new - e_x) + round_shift(acc, e_new - e_acc), r.resid_bits, f"add1.{l}")
            e_x = e_new
            h2 = self.rmsnorm(x, e_x, None if r.rotate else q["n2"], None if r.rotate else q["e_n2"], E("norm2"), f"norm2.{l}")
            ga, e_ga = self._linear(h2, E("norm2"), q["wg"], q["e_wg"], "acc_gate")
            ua, e_ua = self._linear(h2, E("norm2"), q["wu"], q["e_wu"], "acc_up")
            gq = self._rq(ga, e_ga, E("gate"), r.act_bits, f"gate.{l}")
            uq = self._rq(ua, e_ua, E("up"), r.act_bits, f"up.{l}")
            gv = gq * 2.0 ** E("gate")
            sil = self._sat(np.rint((gv / (1.0 + np.exp(-gv))) / 2.0 ** E("silu")).astype(np.int64), r.act_bits, f"silu.{l}")
            pr = sil * uq
            self._note("glu_prod", pr)
            e_pr = E("silu") + E("up")
            if r.rotate:
                pr = self.w.down_transform(pr).astype(np.int64)
                self._note("glu_had", pr)
            pq = self._rq(pr, e_pr, E("glu"), r.act_bits, f"glu.{l}")
            acc, e_acc = self._linear(pq, E("glu"), q["wd"], q["e_wd"], "acc_down")
            e_new = E("add2")
            x = self._sat(round_shift(x, e_new - e_x) + round_shift(acc, e_new - e_acc), r.resid_bits, f"add2.{l}")
            e_x = e_new
        if cache is not None:
            cache["pos"] = start + T
        h = self.rmsnorm(x, e_x, None if r.rotate else self.fn, None if r.rotate else self.e_fn, self.e[("final_norm", -1)], "final_norm")
        acc = imatmul(h, self.lm)
        self._note("acc_lm", acc)
        sh = self.e_lm - self.e_lm.min()
        return np.left_shift(acc, sh[None, None, :])   # common scale across output channels; argmax-ready

    def logit_scale(self):
        """Real value of one unit of the returned (common-scale) logits."""
        return 2.0 ** (int(self.e[("final_norm", -1)]) + int(self.e_lm.min()))

    def bound_report(self):
        return {k: (v, round(math.log2(v), 2) if v > 0 else None) for k, v in sorted(self.bounds.items())}
