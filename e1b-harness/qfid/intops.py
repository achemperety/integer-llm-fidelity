"""Exact integer primitives shared by the integer recipes (numpy int64; matmuls via float64, exact below 2^53)."""
import numpy as np

EXACT_LIMIT = 2.0 ** 52


_ABSMAX = {}


def absmax_cached(b):
    """abs-max of a long-lived array (weights), computed once per array object."""
    k = id(b)
    v = _ABSMAX.get(k)
    if v is None or v[0] is not b:
        v = (b, float(np.abs(b).max(initial=0)))
        _ABSMAX[k] = v
    return v[1]


def imatmul(a, b_t):
    """Exact integer a @ b_t.T for integer-valued arrays (int or float64 storage; last axis contracted).
    Raises if the float64 accumulation could be inexact."""
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b_t, dtype=np.float64)
    bound = float(np.abs(af).max(initial=0)) * absmax_cached(b_t) * a.shape[-1]
    if bound >= EXACT_LIMIT:
        raise OverflowError(f"matmul bound {bound:.3e} exceeds exact float64 range")
    return (af @ bf.T).astype(np.int64)


def iein(spec, a, b):
    af, bf = a.astype(np.float64), b.astype(np.float64)
    out = np.einsum(spec, af, bf, optimize=True)
    if float(np.abs(out).max(initial=0)) >= EXACT_LIMIT:
        raise OverflowError("einsum result exceeds exact float64 range")
    return np.rint(out).astype(np.int64)


def round_shift(v, k):
    """Round-half-up arithmetic shift: k>0 divides by 2^k (floor((v + 2^(k-1)) / 2^k)); k<=0 multiplies by 2^-k.
    k may be a scalar or an array broadcastable to v."""
    v = np.asarray(v, dtype=np.int64)
    k = np.asarray(k, dtype=np.int64)
    pos = np.maximum(k, 0)
    neg = np.maximum(-k, 0)
    half = np.where(pos > 0, np.left_shift(np.int64(1), np.maximum(pos - 1, 0)), 0)
    down = np.right_shift(v + half, pos)
    return np.left_shift(down, neg)


def clip_bits(v, bits):
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return np.clip(v, lo, hi)


def fixed_mul(x, fpm, rs):
    """floor((x*fpm + 2^(rs-1)) / 2^rs), computed exactly without int64 overflow (requires rs < 47)."""
    x = np.asarray(x, dtype=np.int64)
    fpm = np.asarray(fpm, dtype=np.int64)
    rs = np.asarray(rs, dtype=np.int64)
    mask = np.left_shift(np.int64(1), rs) - 1
    hi = np.right_shift(x, rs)
    lo = np.bitwise_and(x, mask)
    if float(np.abs(hi).max(initial=0)) * float(np.max(fpm)) >= 2.0 ** 62 or int(np.max(rs)) >= 47:
        raise OverflowError("fixed_mul operands out of range")
    half = np.left_shift(np.int64(1), np.maximum(rs - 1, 0))
    return hi * fpm + np.right_shift(lo * fpm + half, rs)


def pow2_exponent(absmax, bits):
    """Smallest e with absmax / 2^e <= 2^(bits-1) - 1 (scale = 2^e)."""
    absmax = max(float(absmax), 1e-30)
    return int(np.ceil(np.log2(absmax / ((1 << (bits - 1)) - 1))))
