"""Deterministic construction of a small held-out text set for a language-modelling quality metric (per-token NLL).

32 windows of natural text, each scored as BOS + 255 tokens:
  * prose, 16 windows: 2 from each of the 8 Gutenberg books that the prompt set (`prompts.py`) does not use for
    calibration (PROSE_BOOKS[8:16]), from the final region of each book (fractions 0.91-0.97), at least MIN_SEP
    characters apart;
  * code, 16 windows: one from each of 16 CPython standard-library modules (> 20 kB) that the prompt set uses neither
    for prompts nor for calibration (generated `_sysconfigdata*` files excluded), starting at a top-level `def` or
    `class`.
There is no chat domain. The builder locates every prompt and calibration passage of the prompt set in its source and
fails if any held-out window overlaps one of them (or another held-out window). It stores texts only; token ids are
produced at run time with the model's tokenizer.
Usage: python -I -c "import sys; sys.path.insert(0, sys.argv[1]); from qfid.heldout import build; print(build(*sys.argv[2:6]))" \
       <harness_dir> <gutenberg.zip> <stdlib_dir> <prompts.json> <out.json>
"""
import hashlib
import json
import os
import sys
import zipfile

import numpy as np

from .prompts import MIN_SEP, PROSE_BOOKS, _code_passage, _norm, _passage

SEED = 20261126
WINDOW_TOKENS = 256
PROSE_CHARS = 3000
CODE_CHARS = 3000


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def build(gutenberg_zip, stdlib_dir, prompts_json, out_path, n_per_book=2, n_code=16):
    rng = np.random.default_rng(SEED)
    pdoc = json.load(open(prompts_json))
    zbytes = open(gutenberg_zip, "rb").read()
    if _sha(zbytes) != pdoc["meta"]["gutenberg_zip_sha256"]:
        raise ValueError("gutenberg.zip differs from the one the prompt set was built from")
    z = zipfile.ZipFile(gutenberg_zip)
    books = {b: _norm(z.read(f"gutenberg/{b}.txt").decode("latin-1")) for b in PROSE_BOOKS}
    # character ranges of every prompt-set passage, per source
    taken = {}
    for p in pdoc["prompts"] + pdoc["calibration"]:
        src = p["source"]
        if src.startswith("gutenberg/"):
            b = src[len("gutenberg/"):-len(".txt")]
            j = books[b].find(p["text"])
            if j < 0:
                raise ValueError(f"prompt-set passage not found in {src}")
            taken.setdefault(src, []).append((j, j + len(p["text"])))
    used_modules = {p["source"].split("/", 1)[1] for p in pdoc["prompts"] + pdoc["calibration"] if p["domain"] == "code"}

    def overlaps(src, a, b):
        return any(a < y and x < b for x, y in taken.get(src, []))

    windows = []
    for b in PROSE_BOOKS[8:16]:
        src = f"gutenberg/{b}.txt"
        text = books[b]
        got = []
        tries = 0
        while len(got) < n_per_book:
            tries += 1
            if tries > 10000:
                raise ValueError(f"no room for held-out windows in {b}")
            f = float(rng.uniform(0.91, 0.97))
            if any(abs(f - g) * len(text) < MIN_SEP for g in got):
                continue
            t = _passage(text, f, PROSE_CHARS)
            j = text.find(t)
            if len(t) < PROSE_CHARS or overlaps(src, j, j + len(t)):
                continue
            got.append(f)
            taken.setdefault(src, []).append((j, j + len(t)))
            windows.append({"domain": "prose", "source": src, "frac": round(f, 6), "char_start": j, "text": t})
    files = sorted(f for f in os.listdir(stdlib_dir) if f.endswith(".py") and os.path.getsize(os.path.join(stdlib_dir, f)) > 20000)
    free = [f for f in files if f not in used_modules and not f.startswith("_sysconfigdata")]   # skip generated build data
    pick = sorted(int(i) for i in rng.choice(len(free), size=n_code, replace=False))
    src_hash = {}
    for idx in pick:
        name = free[idx]
        raw = open(os.path.join(stdlib_dir, name), "rb").read()
        src_hash[name] = _sha(raw)
        src = _norm(raw.decode("utf-8", errors="replace"))
        f = float(rng.uniform(0.15, 0.85))
        p = _code_passage(src, f, CODE_CHARS)
        if p is None or len(p) < 1500:
            p = _code_passage(src, 0.0, CODE_CHARS)
        if p is None or len(p) < 1500:
            p = src[:CODE_CHARS]
        windows.append({"domain": "code", "source": f"cpython-stdlib/{name}", "frac": round(f, 6), "text": p})
    # final check: no held-out code module is a prompt-set module; no two prose windows overlap
    assert not ({w["source"].split("/", 1)[1] for w in windows if w["domain"] == "code"} & used_modules)
    meta = {"seed": SEED, "window_tokens": WINDOW_TOKENS, "gutenberg_zip_sha256": _sha(zbytes),
            "prompts_sha256": _sha(open(prompts_json, "rb").read()), "stdlib_dir": stdlib_dir,
            "python": sys.version.split()[0], "stdlib_file_sha256": src_hash,
            "overlaps_with_prompt_set": 0, "domains": "prose 16, code 16; no chat domain",
            "notes": "Prose: public domain (Project Gutenberg via NLTK). Code: Python Software Foundation License."}
    doc = {"meta": meta, "windows": windows}
    verify(doc, pdoc, gutenberg_zip)
    with open(out_path, "w") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)
    return _sha(open(out_path, "rb").read())


def verify(heldout_doc, prompts_doc, gutenberg_zip):
    """Independent disjointness check: locates every prose passage of both sets in its book and every code module, and
    raises if any held-out window overlaps a prompt-set passage or another held-out window. Returns the overlap count (0)."""
    z = zipfile.ZipFile(gutenberg_zip)
    cache = {}

    def locate(p):
        src = p["source"]
        if src not in cache:
            cache[src] = _norm(z.read(src).decode("latin-1"))
        j = cache[src].find(p["text"])
        if j < 0:
            raise ValueError(f"passage not found in {src}")
        return j, j + len(p["text"])

    ref = [(p["source"], *locate(p)) for p in prompts_doc["prompts"] + prompts_doc["calibration"] if p["source"].startswith("gutenberg/")]
    mods = {p["source"] for p in prompts_doc["prompts"] + prompts_doc["calibration"] if p["domain"] == "code"}
    seen = []
    for w in heldout_doc["windows"]:
        if w["domain"] == "code":
            if w["source"] in mods or w["source"] in {s for s, *_ in seen}:
                raise ValueError(f"held-out code window reuses {w['source']}")
            seen.append((w["source"], 0, 0))
            continue
        a, b = locate(w)
        for s2, x, y in ref + seen:
            if s2 == w["source"] and a < y and x < b:
                raise ValueError(f"held-out window in {w['source']} at {a} overlaps another passage")
        seen.append((w["source"], a, b))
    return 0


def tokenise(doc, tok, bos_id):
    """Returns (ids [N, window_tokens] = BOS + the first window_tokens-1 tokens of each window, domains)."""
    n = doc["meta"]["window_tokens"]
    ids, dom = [], []
    for w in doc["windows"]:
        t = tok.encode(w["text"], add_special_tokens=False).ids
        if len(t) < n - 1:
            raise ValueError(f"held-out window from {w['source']} is too short ({len(t)} tokens)")
        ids.append([bos_id] + t[:n - 1])
        dom.append(w["domain"])
    return np.array(ids, dtype=np.int64), dom


if __name__ == "__main__":
    print(build(*sys.argv[1:5]))
