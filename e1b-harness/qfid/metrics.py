"""Fidelity metrics for greedy decoding: per-position top-1 agreement and exact-match continuation, with spread."""
import math

import numpy as np


class AbsMax:
    """Calibration recorder: running abs-max per (tap name, layer)."""

    def __init__(self):
        self.d = {}

    def __call__(self, name, layer, a):
        v = float(np.abs(a).max())
        k = (name, layer)
        self.d[k] = max(self.d.get(k, 0.0), v)


def per_prompt_agreement(pred, ref):
    """pred, ref: int arrays [N, P] of top-1 predictions at the same positions. Returns per-prompt agreement [N]."""
    return (pred == ref).mean(axis=1)


def first_divergence(gen, ref):
    """gen, ref: [N, n] free-running greedy continuations. Returns index of first differing token (n if identical)."""
    diff = gen != ref
    n = gen.shape[1]
    return np.where(diff.any(axis=1), diff.argmax(axis=1), n)


def bootstrap_mean_ci(x, n_boot=10000, seed=12345, alpha=0.05):
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def summarise(per_prompt, groups=None):
    x = np.asarray(per_prompt, dtype=np.float64)
    out = {"n": int(len(x)), "mean": float(x.mean()), "ci95": bootstrap_mean_ci(x), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
           "min": float(x.min()), "q25": float(np.quantile(x, 0.25)), "median": float(np.median(x)),
           "q75": float(np.quantile(x, 0.75)), "max": float(x.max())}
    if groups is not None:
        out["by_group"] = {}
        for g in sorted(set(groups)):
            sel = np.array([gg == g for gg in groups])
            out["by_group"][g] = {"n": int(sel.sum()), "mean": float(x[sel].mean()), "min": float(x[sel].min()),
                                  "max": float(x[sel].max())}
    return out


def fidelity_report(tf_pred, tf_ref, gen, gen_ref, groups=None):
    """tf_pred/tf_ref: teacher-forced top-1 predictions [N, P]; gen/gen_ref: free-running continuations [N, n]."""
    agree = per_prompt_agreement(tf_pred, tf_ref)
    fd = first_divergence(gen, gen_ref)
    n = gen.shape[1]
    k = int((fd == n).sum())
    rep = {"teacher_forced_agreement": summarise(agree, groups),
           "exact_match": {"k": k, "n": int(len(fd)), "rate": k / len(fd), "wilson95": wilson(k, len(fd))},
           "first_divergence": summarise(fd.astype(np.float64), groups),
           "free_running_position_agreement": summarise((gen == gen_ref).mean(axis=1), groups)}
    if groups is not None:
        rep["exact_match"]["by_group"] = {g: int(((fd == n) & np.array([gg == g for gg in groups])).sum())
                                          for g in sorted(set(groups))}
    return rep
