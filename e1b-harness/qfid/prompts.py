"""Deterministic construction of the fixed prompt set and the calibration texts.

Sources (both redistributable):
  * prose: the NLTK Gutenberg corpus (public-domain books), gutenberg.zip from the NLTK data repository;
  * code: the CPython standard library (Python Software Foundation License), a fixed list of module files.
The builder stores the selected TEXTS in a JSON file. Token ids are produced at run time with the model's own tokenizer:
prose and code prompts are BOS + the first 127 tokens of a passage; chat prompts wrap an instruction and a passage in
the model's chat template, with the passage cut so that the whole prompt is exactly 128 tokens.
"""
import hashlib
import json
import os
import zipfile

import numpy as np

SEED = 20261104
MIN_SEP = 3000
PROSE_BOOKS = ["austen-emma", "austen-persuasion", "austen-sense", "bryant-stories", "burgess-busterbrown",
               "carroll-alice", "chesterton-ball", "chesterton-brown", "chesterton-thursday", "edgeworth-parents",
               "melville-moby_dick", "milton-paradise", "shakespeare-caesar", "shakespeare-hamlet",
               "shakespeare-macbeth", "whitman-leaves"]
INSTRUCTIONS = ["Summarise the following passage in two sentences.",
                "Explain in plain words what happens in this passage.",
                "Continue the story from where this passage ends.",
                "What is the main idea of this passage?",
                "Rewrite this passage in modern English.",
                "List three questions a reader might ask after reading this passage.",
                "Describe the tone and style of this passage.",
                "Who are the characters in this passage, and what do they want?"]
SYSTEM = "You are a helpful assistant."
CHAT_TEMPLATE = "<|system|>\n{system}</s>\n<|user|>\n{user}</s>\n<|assistant|>\n"


def _norm(t):
    return t.replace("\r\n", "\n").replace("\r", "\n")


def _passage(text, frac, nchar, rng_unused=None):
    """Passage of nchar characters starting at the first paragraph break after position frac*len."""
    start = int(len(text) * frac)
    j = text.find("\n\n", start)
    j = start if j < 0 else j + 2
    while j < len(text) and text[j] in " \n\t":
        j += 1
    return text[j:j + nchar]


def _code_passage(src, frac, nchar):
    lines = src.split("\n")
    i = int(len(lines) * frac)
    while i < len(lines) and not (lines[i].startswith("def ") or lines[i].startswith("class ")):
        i += 1
    if i >= len(lines):
        return None
    return "\n".join(lines[i:])[:nchar]


def build(gutenberg_zip, stdlib_dir, out_path, n_prose=48, n_code=40, n_chat=40, n_cal_prose=8, n_cal_code=8):
    rng = np.random.default_rng(SEED)
    z = zipfile.ZipFile(gutenberg_zip)
    books = {b: _norm(z.read(f"gutenberg/{b}.txt").decode("latin-1")) for b in PROSE_BOOKS}
    prompts, cal = [], []
    # prose: 3 passages per book at fractions in (0.10, 0.90), sorted, distinct
    per_book = n_prose // len(PROSE_BOOKS)
    used = {b: [] for b in PROSE_BOOKS}
    def draw(b):
        # passages from the same book start at least MIN_SEP characters apart
        while True:
            f = float(rng.uniform(0.10, 0.90))
            if all(abs(f - g) * len(books[b]) >= MIN_SEP for g in used[b]):
                used[b].append(f)
                return f
    for b in PROSE_BOOKS:
        for f in sorted(draw(b) for _ in range(per_book)):
            prompts.append({"domain": "prose", "source": f"gutenberg/{b}.txt", "frac": round(float(f), 6),
                            "text": _passage(books[b], f, 2400)})
    # chat: instruction + passage from the same books at new fractions in (0.10, 0.90)
    for i in range(n_chat):
        b = PROSE_BOOKS[i % len(PROSE_BOOKS)]
        f = draw(b)
        prompts.append({"domain": "chat", "source": f"gutenberg/{b}.txt", "frac": round(f, 6),
                        "system": SYSTEM, "instruction": INSTRUCTIONS[i % len(INSTRUCTIONS)],
                        "text": _passage(books[b], f, 2400)})
    # code: modules > 20 kB, sorted by name; seeded choice without replacement
    files = sorted(f for f in os.listdir(stdlib_dir) if f.endswith(".py") and os.path.getsize(os.path.join(stdlib_dir, f)) > 20000)
    pick = list(rng.choice(len(files), size=n_code + n_cal_code, replace=False))
    for j, idx in enumerate(pick):
        name = files[idx]
        src = _norm(open(os.path.join(stdlib_dir, name), encoding="utf-8", errors="replace").read())
        f = float(rng.uniform(0.15, 0.85))
        p = _code_passage(src, f, 2400)
        if p is None or len(p) < 1500:          # too close to the end of the module: restart from the top
            p = _code_passage(src, 0.0, 2400)
        if p is None or len(p) < 1500:          # no top-level def/class: take the start of the module
            p = src[:2400]
        item = {"domain": "code", "source": f"cpython-stdlib/{name}", "frac": round(f, 6), "text": p}
        (prompts if j < n_code else cal).append(item)
    # prose calibration: final 3-9% of each of the first n_cal_prose books (disjoint from prompt fractions <= 0.90)
    for b in PROSE_BOOKS[:n_cal_prose]:
        f = float(rng.uniform(0.91, 0.97))
        cal.insert(0, {"domain": "prose", "source": f"gutenberg/{b}.txt", "frac": round(f, 6), "text": _passage(books[b], f, 4000)})
    meta = {"seed": SEED, "gutenberg_zip_sha256": hashlib.sha256(open(gutenberg_zip, "rb").read()).hexdigest(),
            "stdlib_dir": stdlib_dir, "chat_template": CHAT_TEMPLATE, "prompt_tokens": 128, "new_tokens": 128,
            "calibration_tokens": 256,
            "notes": "Prose: public domain (Project Gutenberg via NLTK). Code: Python Software Foundation License."}
    doc = {"meta": meta, "prompts": prompts, "calibration": cal}
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    return hashlib.sha256(open(out_path, "rb").read()).hexdigest()


def tokenise(doc, tok, bos_id):
    """tok: a `tokenizers.Tokenizer`. Returns (prompt_ids [N,128], domains, calibration_ids [M,256])."""
    P = doc["meta"]["prompt_tokens"]
    ids, dom = [], []
    for p in doc["prompts"]:
        if p["domain"] in ("prose", "code"):
            t = tok.encode(p["text"], add_special_tokens=False).ids
            seq = [bos_id] + t[:P - 1]
        else:
            head = doc["meta"]["chat_template"].split("{user}")[0].format(system=p["system"])
            tail = doc["meta"]["chat_template"].split("{user}")[1]
            fixed_a = tok.encode(head + p["instruction"] + "\n\n", add_special_tokens=False).ids
            fixed_b = tok.encode(tail, add_special_tokens=False).ids
            body = tok.encode(p["text"], add_special_tokens=False).ids
            room = P - 1 - len(fixed_a) - len(fixed_b)
            seq = [bos_id] + fixed_a + body[:room] + fixed_b
        if len(seq) != P:
            raise ValueError(f"prompt {len(ids)} has {len(seq)} tokens, expected {P}")
        ids.append(seq)
        dom.append(p["domain"])
    C = doc["meta"]["calibration_tokens"]
    cal = []
    for p in doc["calibration"]:
        t = tok.encode(p["text"], add_special_tokens=False).ids
        if len(t) < C - 1:
            raise ValueError("calibration passage too short")
        cal.append([bos_id] + t[:C - 1])
    return np.array(ids, dtype=np.int64), dom, np.array(cal, dtype=np.int64)
