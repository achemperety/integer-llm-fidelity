"""Minimal, dependency-free loaders: safetensors (memory-mapped) and a Llama-style config.json."""
import json
import struct

import numpy as np

_DT = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8}


class SafeTensors:
    """Read-only view of one or more .safetensors files. Tensors are converted to float32 on access."""

    def __init__(self, paths):
        if isinstance(paths, str):
            paths = [paths]
        self._index = {}
        self._maps = []
        for p in paths:
            with open(p, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n))
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            base = 8 + n
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                s, e = meta["data_offsets"]
                self._index[name] = (len(self._maps), meta["dtype"], tuple(meta["shape"]), base + s, base + e)
            self._maps.append(mm)

    def names(self):
        return list(self._index)

    def shape(self, name):
        return self._index[name][2]

    def dtype(self, name):
        return self._index[name][1]

    def raw(self, name):
        i, dt, shape, s, e = self._index[name]
        return self._maps[i][s:e].view(_DT[dt]).reshape(shape)

    def f32(self, name):
        i, dt, shape, s, e = self._index[name]
        a = self.raw(name)
        if dt == "BF16":
            return (a.astype(np.uint32) << 16).view(np.float32)
        return a.astype(np.float32)


def load_config(path):
    with open(path) as f:
        c = json.load(f)
    return {
        "hidden": c["hidden_size"],
        "inter": c["intermediate_size"],
        "layers": c["num_hidden_layers"],
        "heads": c["num_attention_heads"],
        "kv_heads": c.get("num_key_value_heads", c["num_attention_heads"]),
        "vocab": c["vocab_size"],
        "eps": c.get("rms_norm_eps", 1e-6),
        "theta": c.get("rope_theta", 10000.0),
        "tied": c.get("tie_word_embeddings", False),
        "bos": c.get("bos_token_id", 1),
        "eos": c.get("eos_token_id", 2),
        "head_dim": c.get("head_dim", c["hidden_size"] // c["num_attention_heads"]),
    }


def bf16_round(x):
    """Round float32 values to the nearest bfloat16 (ties to even); returns float32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    r = (u + 0x7FFF + lsb) & 0xFFFF0000
    return r.astype(np.uint32).view(np.float32)
