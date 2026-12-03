"""Run the fidelity experiment: reference, controls and integer recipes on a fixed prompt set.

Results for each configuration are written to <out>/<config>.json as soon as they finish, so an interrupted run resumes.
The recipes are registered by name in RECIPES (publishable ones) and can be extended by a plug-in module passed with
--plugin (e.g. a private recipe); a plug-in exposes `register(recipes)`.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time

import numpy as np

from .io import SafeTensors, bf16_round, load_config
from .llama import FloatLlama, FloatWeights, greedy_generate, teacher_forced_detail
from .metrics import AbsMax, fidelity_report, summarise
from .static_int import RotatedWeights, StaticIntModel, StaticRecipe, bos_kv_float64

W6 = ("wq", "wk", "wv", "wo", "wg", "wu", "lm")


def sha256_file(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def thread_env():
    return {k: os.environ.get(k) for k in THREAD_VARS}


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def run_env():
    """Everything about the machine and the numeric stack that can change floating-point results or timings."""
    try:
        np_cfg = np.show_config(mode="dicts")
    except TypeError:  # numpy < 2
        np_cfg = None
    cpu = _read("/proc/cpuinfo")
    cpu_model = next((l.split(":", 1)[1].strip() for l in (cpu or "").splitlines() if l.startswith("model name")), None)
    cg = (_read("/proc/self/cgroup") or "").split("::")[-1].strip()
    cgdir = "/sys/fs/cgroup" + cg if cg else None
    return {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(), "machine": platform.machine(),
            "threads": thread_env(), "numpy_config": np_cfg, "cpu_model": cpu_model, "cpu_count": os.cpu_count(),
            "cpu_affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "cgroup": cg or None,
            "cgroup_memory_max": _read(cgdir + "/memory.max") if cgdir else None,
            "cgroup_cpu_max": _read(cgdir + "/cpu.max") if cgdir else None}


def peak_rss_mib():
    """Peak resident set size of this process so far (MiB). Linux reports ru_maxrss in KiB, macOS in bytes."""
    import resource
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(v / (1 << 20 if sys.platform == "darwin" else 1 << 10), 1)


def calibrate(model_w, seqs, chunk=4):
    rec = AbsMax()
    m = FloatLlama(model_w, max_pos=max(512, seqs.shape[1]), taps=rec)
    for i in range(0, len(seqs), chunk):
        m.forward(seqs[i:i + chunk])
    return rec.d


# ---- publishable recipe definitions (factories take a context dict and return a model with forward/new_cache)
def _static(ctx, recipe, cal_kind):
    w = ctx["w"]
    bos = None
    if recipe.bos_kv_const or recipe.kv_diag:
        if w is None:
            raise RuntimeError("BOS constants need the unrotated float weights; run one configuration per process")
        bos = bos_kv_float64(w, ctx["cfg"], ctx["cfg"]["bos"])   # from the checkpoint, before any rotation
    if recipe.transformed:
        key = ("w_rot", recipe.fold, recipe.res_rot, recipe.block_had, recipe.had_block, recipe.seed)
        if key not in ctx:
            if w is None:
                raise RuntimeError("float weights were freed by an earlier transformed recipe; run one configuration per process")
            ctx[key] = RotatedWeights(w, had_block=recipe.had_block, seed=recipe.seed, fold=recipe.fold,
                                      res_rot=recipe.res_rot, block_had=recipe.block_had)
            if ctx.get("free_float"):
                ctx["w"] = None      # memory: unrotated float weights are not needed after this point
        w = ctx[key]
    cal = calibrate(w, ctx["cal_natural"] if cal_kind == "natural" else ctx["cal_random"][0])
    m = StaticIntModel(w, recipe, cal, ctx["N"])
    if bos is not None:
        m.set_bos_constants(bos[0], bos[1], ctx["cfg"]["bos"])
    return m


RECIPES = {
    "R3_safe": lambda ctx: _static(ctx, StaticRecipe("R3_safe"), "natural"),
    "R4_safe_rot": lambda ctx: _static(ctx, StaticRecipe("R4_safe_rot", rotate=True), "natural"),
    "R5_safe_rot_w4": lambda ctx: _static(ctx, StaticRecipe("R5_safe_rot_w4", rotate=True,
                                                            w_bits={k: 4 for k in ("wq", "wk", "wv", "wo", "wg", "wu", "wd", "lm")}), "natural"),
    # ---- E1b arms (R4 = fold F + residual rotation H + block Hadamard B)
    "A_F": lambda ctx: _static(ctx, StaticRecipe("A_F", fold=True), "natural"),
    "A_FH": lambda ctx: _static(ctx, StaticRecipe("A_FH", fold=True, res_rot=True), "natural"),
    "A_FB": lambda ctx: _static(ctx, StaticRecipe("A_FB", fold=True, block_had=True), "natural"),
    "B_rms": lambda ctx: _static(ctx, StaticRecipe("B_rms", rms_shift="per_token"), "natural"),
    "C_pt": lambda ctx: _static(ctx, StaticRecipe("C_pt", rotate=True, act_scale="per_token"), "natural"),
    "C_pt_rms": lambda ctx: _static(ctx, StaticRecipe("C_pt_rms", rotate=True, act_scale="per_token", rms_shift="per_token"), "natural"),
    "D_w2": lambda ctx: _static(ctx, StaticRecipe("D_w2", rotate=True, act_bits=12, resid_bits=22,
                                                  w_bits={**{k: 12 for k in W6}, "wd": 11}, rope_bits=14, qk_bits=14,
                                                  prob_bits=14, exp_frac_bits=9, exp_index_bits=13, norm_trunc_bits=12,
                                                  rsqrt_bits=11), "natural"),
    "D_w6": lambda ctx: _static(ctx, StaticRecipe("D_w6", rotate=True, act_bits=16, resid_bits=26,
                                                  w_bits={**{k: 16 for k in W6}, "wd": 15}, rope_bits=18, qk_bits=18,
                                                  prob_bits=18, exp_frac_bits=10, exp_index_bits=14, norm_trunc_bits=16,
                                                  rsqrt_bits=15), "natural"),
    "E_res24": lambda ctx: _static(ctx, StaticRecipe("E_res24", rotate=True, resid_bits=24, norm_in_bits=20), "natural"),
    "E_res28": lambda ctx: _static(ctx, StaticRecipe("E_res28", rotate=True, resid_bits=28, norm_in_bits=20), "natural"),
    # ---- E1c arms: C_pt_rms with diagnostics only (control), and with BOS key/value constants
    "G_diag": lambda ctx: _static(ctx, StaticRecipe("G_diag", rotate=True, act_scale="per_token", rms_shift="per_token",
                                                    kv_diag=True), "natural"),
    "F_bos": lambda ctx: _static(ctx, StaticRecipe("F_bos", rotate=True, act_scale="per_token", rms_shift="per_token",
                                                   kv_diag=True, bos_kv_const=True), "natural"),
}


def check_bos(arrays, bos_id):
    """E1c A3: position 0 must be BOS in every sequence. Returns the list of (name, row) that violate it."""
    return [(name, int(i)) for name, a in arrays.items() for i in np.flatnonzero(np.asarray(a)[:, 0] != bos_id)]


def kv_position_errors(model, seqs):
    """Per layer: relative error of the integer keys/values (as used, first forward call) against a float pass on the
    same sequences and weights, at position 0 and at positions >= 1 (median over sequences / positions)."""
    taps = {}

    def tap(name, layer, a):
        if name in ("rope_k", "v"):
            taps[(name, layer)] = np.asarray(a, dtype=np.float64)

    FloatLlama(model.w, max_pos=model.N, taps=tap).forward(seqs)
    out = {}
    for l, (ki, vi) in sorted(model.kv_store.items()):
        row = {}
        for nm, xi in (("k", ki), ("v", vi)):
            xf = taps[("rope_k" if nm == "k" else "v", l)]               # [nb, KV, T, hd]
            num = np.linalg.norm(xi.astype(np.float64) - xf, axis=(1, 3))  # [nb, T]
            den = np.maximum(np.linalg.norm(xf, axis=(1, 3)), 1e-30)
            e = num / den
            row[nm + "_pos0"] = float(np.median(e[:, 0]))
            row[nm + "_rest_median"] = float(np.median(e[:, 1:]))
        out[str(l)] = row
    return out


def descriptive(top5, logp, top5_ref, logp_ref):
    """Descriptive-only metrics (protocol A4), per prompt: mean top-5 overlap |top5 ∩ top5_ref| / 5 and mean
    log-probability delta logp_config(ref token) − logp_ref(ref token), over the teacher-forced positions."""
    inter = (top5[:, :, :, None] == top5_ref[:, :, None, :]).any(axis=-1).sum(axis=-1)   # [N, P]
    return (inter / 5.0).mean(axis=1), (logp - logp_ref).mean(axis=1)


def _snapshot(model):
    return {a: dict(getattr(model, a)) for a in ("sat", "sat_pos0") if hasattr(model, a)}


def heldout_eval(model, H, chunk_tf):
    """Held-out natural text: per-window NLL (nats/token) of the true next token and the per-position argmax / top-5."""
    am, t5, lp = teacher_forced_detail(model, H, chunk_tf, 0, H.shape[1] - 1)
    return am, t5, lp


def evaluate(model, prompts, seqs, tf_ref, gen_ref, domains, n_new, chunk_tf, chunk_gen, do_free=True, desc_ref=None,
             heldout=None):
    t0 = time.time()
    lo = prompts.shape[1] - 1
    tf, top5, logp = teacher_forced_detail(model, seqs, chunk_tf, lo, lo + n_new)
    t1 = time.time()
    t_tf = t1 - t0
    snap = _snapshot(model)
    hrep = None
    if heldout is not None:
        H, hdom, h_am_ref, h_t5_ref, h_lp_ref = heldout
        h_am, h_t5, h_lp = heldout_eval(model, H, chunk_tf)
        nll, nll_ref = -h_lp.mean(axis=1), -h_lp_ref.mean(axis=1)
        dnll = nll - nll_ref
        inter = (h_t5[:, :, :, None] == h_t5_ref[:, :, None, :]).any(axis=-1).sum(axis=-1) / 5.0
        nxt = H[:, 1:]
        hrep = {"note": "held-out natural text (A3b): NLL of the true next token; argmax agreement / top-5 overlap with "
                        "the reference at the same positions (the paired metric of SLP, arXiv:2609.27367)",
                "nll_delta": summarise(dnll, hdom), "nll": summarise(nll, hdom), "nll_reference": summarise(nll_ref, hdom),
                "perplexity_ratio": float(np.exp(dnll.mean())),
                "argmax_agreement": summarise((h_am == h_am_ref).mean(axis=1), hdom),
                "top5_overlap": summarise(inter.mean(axis=1), hdom),
                "true_token_accuracy": float((h_am == nxt).mean()),
                "true_token_accuracy_reference": float((h_am_ref == nxt).mean()),
                "per_window_nll_delta": [float(x) for x in dnll],
                "seconds": round(time.time() - t1, 1)}
    t1 = time.time()
    gen = greedy_generate(model, prompts, n_new, chunk=chunk_gen) if do_free else None
    t2 = time.time()
    rep = fidelity_report(tf, tf_ref, gen if gen is not None else gen_ref, gen_ref, domains)
    if not do_free:
        rep.pop("exact_match"); rep.pop("first_divergence"); rep.pop("free_running_position_agreement")
    rep["seconds"] = {"teacher_forced": round(t_tf, 1), "free_running": round(t2 - t1, 1)}
    if hrep is not None:
        rep["heldout"] = hrep
        rep["seconds"]["heldout"] = hrep["seconds"]
    rep["_snapshot_after_prompts_tf"] = snap
    rep["per_prompt_agreement"] = [round(float(x), 6) for x in (tf == tf_ref).mean(axis=1)]
    if desc_ref is not None:
        ov, dl = descriptive(top5, logp, *desc_ref)
        rep["descriptive_only"] = {"note": "protocol A4: descriptive only, outside K1/K2",
                                   "top5_overlap": summarise(ov, domains), "ref_token_logprob_delta": summarise(dl, domains),
                                   "per_prompt_top5_overlap": [float(x) for x in ov],
                                   "per_prompt_ref_token_logprob_delta": [float(x) for x in dl]}
    if gen is not None:
        rep["per_prompt_first_divergence"] = [int(x) for x in np.where((gen != gen_ref).any(1), (gen != gen_ref).argmax(1), n_new)]
        rep["generated_sha256"] = hashlib.sha256(gen.astype(np.int64).tobytes()).hexdigest()
    return rep


def reference_hashes(gen_ref, tf_ref, top5_ref, logp_ref):
    """SHA-256 of the reference arrays in a fixed binary form (int64 ids, float64 log-probabilities)."""
    f = lambda a, dt: hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=dt)).tobytes()).hexdigest()  # noqa: E731
    return {"gen_ref": f(gen_ref, np.int64), "tf_ref": f(tf_ref, np.int64), "tf_top5_ref": f(top5_ref, np.int64),
            "tf_logp_ref_token": f(logp_ref, np.float64)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="directory with model.safetensors, config.json, tokenizer.json")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default="C0,C1,R3_safe,R4_safe_rot,R5_safe_rot_w4")
    ap.add_argument("--plugin", default=None)
    ap.add_argument("--expect-model-sha256", default=None)
    ap.add_argument("--expect-prompts-sha256", default=None)
    ap.add_argument("--chunk-tf", type=int, default=8)
    ap.add_argument("--chunk-gen", type=int, default=128)
    ap.add_argument("--keep-float", action="store_true", help="keep unrotated float weights after the first rotated recipe")
    ap.add_argument("--limit", type=int, default=0, help="debug only: use the first K prompts")
    ap.add_argument("--tf-only", action="store_true", help="teacher-forced only for every configuration (no free-running)")
    ap.add_argument("--heldout", default=None, help="held-out text set (qfid/heldout.py) for the NLL quality metric")
    ap.add_argument("--expect-heldout-sha256", default=None)
    ap.add_argument("--expect-reference-sha256", default=None,
                    help="gen_ref,tf_ref,tf_top5_ref,tf_logp_ref_token hashes of an earlier reference; a mismatch is "
                         "recorded as a deviation, not an error")
    ap.add_argument("--require-gate", default=None,
                    help="gate_pass.json written by tests/run_gate.sh; refuse to run unless it records a pass (protocol A2)")
    a = ap.parse_args(argv)
    if a.require_gate:
        try:
            g = json.load(open(a.require_gate))
        except (OSError, ValueError) as e:
            sys.exit(f"no gate pass ({e}); run tests/run_gate.sh first")
        if g.get("pass") is not True:
            sys.exit("gate file does not record a pass; no run")
    os.makedirs(a.out, exist_ok=True)
    mpath = os.path.join(a.model, "model.safetensors")
    env = run_env()
    log(f"threads {env['threads']}, cpu {env['cpu_model']}, affinity {env['cpu_affinity']}, "
        f"cgroup memory.max {env['cgroup_memory_max']}, cpu.max {env['cgroup_cpu_max']}")
    json.dump({"env": env, "argv": sys.argv, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
              open(os.path.join(a.out, f"env-{time.strftime('%Y%m%dT%H%M%S')}.json"), "w"), indent=1, default=str)
    msha = sha256_file(mpath)
    psha = sha256_file(a.prompts)
    log(f"model sha256 {msha}\nprompts sha256 {psha}")
    if a.expect_model_sha256 and msha != a.expect_model_sha256:
        sys.exit("model checksum mismatch")
    if a.expect_prompts_sha256 and psha != a.expect_prompts_sha256:
        sys.exit("prompt-set checksum mismatch")
    from tokenizers import Tokenizer
    from .prompts import tokenise
    cfg = load_config(os.path.join(a.model, "config.json"))
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    doc = json.load(open(a.prompts))
    prompts, domains, cal_nat = tokenise(doc, tok, cfg["bos"])
    bad = check_bos({"prompts": prompts, "calibration": cal_nat}, cfg["bos"])
    if bad:
        sys.exit(f"position 0 is not BOS in {bad[:5]} (E1c A3); not running")
    if a.limit:
        prompts, domains = prompts[:a.limit], domains[:a.limit]
    n_new = doc["meta"]["new_tokens"]
    N = prompts.shape[1] + n_new
    ids_sha = hashlib.sha256(prompts.tobytes()).hexdigest()
    log(f"prompts {prompts.shape}, calibration {cal_nat.shape}, token-id sha256 {ids_sha}")
    H = hdom = None
    if a.heldout:
        hsha = sha256_file(a.heldout)
        log(f"held-out sha256 {hsha}")
        if a.expect_heldout_sha256 and hsha != a.expect_heldout_sha256:
            sys.exit("held-out checksum mismatch")
        from .heldout import tokenise as tokenise_heldout
        H, hdom = tokenise_heldout(json.load(open(a.heldout)), tok, cfg["bos"])
        bad = check_bos({"heldout": H}, cfg["bos"])
        if bad:
            sys.exit(f"position 0 is not BOS in {bad[:5]} (E1c A3); not running")
        if H.shape[1] > N:
            sys.exit("held-out windows longer than the RoPE table")
        log(f"held-out {H.shape}, token-id sha256 {hashlib.sha256(H.tobytes()).hexdigest()}")
    w = FloatWeights(SafeTensors(mpath), cfg)
    ref_path = os.path.join(a.out, "reference.json")
    ref = FloatLlama(w, max_pos=N)
    deviation = None
    if os.path.exists(ref_path):
        R = json.load(open(ref_path))
        gen_ref = np.array(R["gen_ref"], dtype=np.int64)
        tf_ref = np.array(R["tf_ref"], dtype=np.int64)
        if "tf_top5_ref" not in R:
            sys.exit("reference.json has no top-5 / log-prob fields (written by an older harness); not resuming")
        top5_ref = np.array(R["tf_top5_ref"], dtype=np.int64)
        logp_ref = np.array(R["tf_logp_ref_token"], dtype=np.float64)
        if R["env"].get("threads") != env["threads"]:
            deviation = {"kind": "thread count differs from the reference run (protocol A7: report as a deviation)",
                         "reference": R["env"].get("threads"), "now": env["threads"]}
            log(f"DEVIATION: {deviation}")
    else:
        log("reference: free-running greedy decoding")
        t0 = time.time()
        gen_ref = greedy_generate(ref, prompts, n_new, chunk=a.chunk_gen)
        seqs = np.concatenate([prompts, gen_ref], axis=1)
        log("reference: teacher-forced pass")
        tf_ref, top5_ref, logp_ref = teacher_forced_detail(ref, seqs, a.chunk_tf, prompts.shape[1] - 1, N - 1)
        R = {"gen_ref": gen_ref.tolist(), "tf_ref": tf_ref.tolist(), "model_sha256": msha, "prompts_sha256": psha,
             "token_ids_sha256": ids_sha, "env": env, "seconds": round(time.time() - t0, 1),
             "peak_rss_mib_process": peak_rss_mib(),
             "tf_top5_ref": top5_ref.tolist(), "tf_logp_ref_token": [[float(v) for v in r] for r in logp_ref],
             "C0b_full_pass_vs_incremental_agreement": float((tf_ref == gen_ref).mean()),
             "eos_in_reference_continuations": int((gen_ref == cfg["eos"]).any(axis=1).sum())}
        json.dump(R, open(ref_path, "w"))
        log(f"reference done in {R['seconds']} s; full-pass vs incremental agreement {R['C0b_full_pass_vs_incremental_agreement']:.6f}")
    if H is not None and "heldout_argmax_ref" not in R:
        log("reference: held-out pass")
        t0 = time.time()
        h_am, h_t5, h_lp = heldout_eval(ref, H, a.chunk_tf)
        R.update({"heldout_sha256": sha256_file(a.heldout), "heldout_token_ids_sha256": hashlib.sha256(H.tobytes()).hexdigest(),
                  "heldout_argmax_ref": h_am.tolist(), "heldout_top5_ref": h_t5.tolist(),
                  "heldout_logp_ref": [[float(v) for v in r] for r in h_lp], "heldout_seconds": round(time.time() - t0, 1)})
        json.dump(R, open(ref_path, "w"))
        log(f"reference held-out NLL {float(-h_lp.mean()):.4f} nats/token in {R['heldout_seconds']} s")
    heldout = None
    if H is not None:
        if R.get("heldout_token_ids_sha256") != hashlib.sha256(H.tobytes()).hexdigest():
            sys.exit("reference.json was made with a different held-out set")
        heldout = (H, hdom, np.array(R["heldout_argmax_ref"], dtype=np.int64), np.array(R["heldout_top5_ref"], dtype=np.int64),
                   np.array(R["heldout_logp_ref"], dtype=np.float64))
    if a.expect_reference_sha256:
        names = ("gen_ref", "tf_ref", "tf_top5_ref", "tf_logp_ref_token")
        want = dict(zip(names, a.expect_reference_sha256.split(",")))
        got = reference_hashes(gen_ref, tf_ref, top5_ref, logp_ref)
        check = {"expected": want, "got": got, "match": all(want.get(k) == got[k] for k in names)}
        if R.get("reference_check") != check:
            R["reference_check"] = check
            json.dump(R, open(ref_path, "w"))
        log(f"reference reproduces the expected hashes: {check['match']}")
        if not check["match"]:
            deviation = {"kind": "reference differs from the expected (earlier) reference (E1b A2: deviation)",
                         "check": check, "previous": deviation}
            log(f"DEVIATION: {deviation['kind']}")
    seqs = np.concatenate([prompts, gen_ref], axis=1)
    rng = np.random.default_rng(0)
    ctx = {"w": w, "cfg": cfg, "N": N, "cal_natural": cal_nat, "free_float": not a.keep_float,
           "cal_random": [np.random.default_rng(s).integers(0, cfg["vocab"], size=(1, N)) for s in (0, 1, 2)]}
    del rng
    # memory: only ctx may hold the float weights, so that free_float can actually release them after rotation
    del ref, w
    recipes = dict(RECIPES)
    recipes["C0"] = lambda ctx: FloatLlama(ctx["w"], max_pos=ctx["N"])
    recipes["C1"] = lambda ctx: FloatLlama(ctx["w"], max_pos=ctx["N"], act_round=bf16_round)
    if a.plugin:
        spec = importlib.util.spec_from_file_location("plugin", a.plugin)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.register(recipes)
    for name in [x for x in a.configs.split(",") if x]:
        path = os.path.join(a.out, f"{name}.json")
        if os.path.exists(path):
            log(f"{name}: already done")
            continue
        free = not (a.tf_only or name.endswith("_tfonly"))
        log(f"{name}: building")
        t0 = time.time()
        try:
            model = recipes[name](ctx)
            t_build = time.time() - t0
            log(f"{name}: built in {t_build:.1f} s; evaluating")
            rep = evaluate(model, prompts, seqs, tf_ref, gen_ref, domains, n_new, a.chunk_tf, a.chunk_gen, do_free=free,
                           desc_ref=(top5_ref, logp_ref), heldout=heldout)
        except Exception as e:  # protocol A7: a technical failure is reported as failed, with the error, never re-run
            import traceback
            fail = {"config": name, "failed": True, "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc(), "seconds_until_failure": round(time.time() - t0, 1),
                    "peak_rss_mib_process_so_far": peak_rss_mib(), "threads": env["threads"],
                    "chunks": {"tf": a.chunk_tf, "gen": a.chunk_gen}}
            if deviation:
                fail["deviation"] = deviation
            json.dump(fail, open(path, "w"), indent=1, default=str)
            log(f"{name}: FAILED: {fail['error']}")
            model = None
            continue
        rep["seconds"]["build"] = round(t_build, 1)
        rep["seconds"]["wall_total"] = round(time.time() - t0, 1)
        # ru_maxrss is monotone over the process: this is the peak so far, not this configuration's own peak
        rep["peak_rss_mib_process_so_far"] = peak_rss_mib()
        rep["threads"] = env["threads"]
        rep["chunks"] = {"tf": a.chunk_tf, "gen": a.chunk_gen}
        if deviation:
            rep["deviation"] = deviation
        for attr in ("stats", "sat"):
            if hasattr(model, attr):
                rep[attr] = getattr(model, attr)   # all passes of this configuration (as E1)
        snap = rep.pop("_snapshot_after_prompts_tf")
        if "sat" in snap:
            rep["sat_prompts_tf"] = snap["sat"]                 # teacher-forced pass on the prompts only
            rep["sat_pos0_prompts_tf"] = snap.get("sat_pos0", {})
            rep["sat_pos0_all_passes"] = getattr(model, "sat_pos0", {})
        if hasattr(model, "bound_report"):
            rep["bounds_log2"] = {k: v[1] for k, v in model.bound_report().items()}
        if hasattr(model, "layer_bound_report"):
            rep["bounds_layer_log2"] = model.layer_bound_report()
            rep["add_static_worst_case_log2"] = {k: round(v, 2) for k, v in sorted(model.add_static.items())}
            rep["rms_error_first_chunk"] = model.rms_error_report()
        if getattr(model, "bos_kf", None) is not None:
            rep["bos"] = {"constants_substituted": bool(model.r.bos_kv_const), "constants_clipped": model.bos_clipped,
                          "integer_bos_kv_rel_error": {str(k): v for k, v in sorted(model.bos_err.items())}}
        if getattr(model, "kv_store", None):
            rep["kv_position_error_first_chunk"] = kv_position_errors(model, seqs[:a.chunk_tf])
        rep["config"] = name
        json.dump(rep, open(path, "w"), indent=1, default=str)
        ta = rep["teacher_forced_agreement"]
        em = rep.get("exact_match", {})
        log(f"{name}: teacher-forced agreement {ta['mean']:.4f} (95% CI {ta['ci95'][0]:.4f}-{ta['ci95'][1]:.4f}); "
            f"exact match {em.get('k', '-')}/{em.get('n', '-')}")
        del model
    log("all configurations done")


if __name__ == "__main__":
    main()
