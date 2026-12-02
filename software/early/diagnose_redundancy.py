"""Measure format redundancy before selecting the next compression circuit."""

from pathlib import Path
import json, math, time
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gguf_blocks import Model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
m = Model(ROOT / "models/qwen3.5-2b-q8-copy.gguf")
result = []
global_counts = np.zeros(256, np.int64)
rng = np.random.default_rng(6005)


def entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


for name, t in m.tensors.items():
    if t["type"] != 8 or name.startswith("blk.24."):
        continue
    blocks = m.blocks(name)
    ids = rng.choice(len(blocks), min(8192, len(blocks)), replace=False)
    sample = blocks[ids]
    counts = np.bincount(sample[:, 2:].ravel(), minlength=256)
    global_counts += counts
    signed = sample[:, 2:].copy().view(np.int8).astype(np.int16)
    h = entropy(counts)
    scale_hi = entropy(np.bincount(sample[:, 1], minlength=256))
    scale_lo = entropy(np.bincount(sample[:, 0], minlength=256))
    # This is a specific independent-symbol model, not an absolute compression limit.
    estimated_bits = 32 * h + scale_hi + scale_lo
    result.append(
        {
            "tensor": name,
            "bytes": t["bytes"],
            "sample_blocks": len(sample),
            "code_entropy_bits": h,
            "scale_hi_entropy_bits": scale_hi,
            "scale_lo_entropy_bits": scale_lo,
            "independent_symbol_estimate_bpw": estimated_bits / 32,
            "estimated_reduction_percent": 100 * (272 - estimated_bits) / 272,
            "mean_abs_code": float(abs(signed).mean()),
        }
    )
raw = sum(t["bytes"] for t in result)
weighted = sum(t["bytes"] * t["estimated_reduction_percent"] for t in result) / raw
out = {
    "sample_seed": 6005,
    "q8_bytes": raw,
    "tensors": result,
    "weighted_independent_symbol_estimate_reduction_percent": weighted,
    "global_code_entropy_bits": entropy(global_counts),
    "note": "A conditional independent-symbol estimate on sampled stored codes and separate scale bytes. It is not a bound for all lossless schemes or an actual achieved archive ratio.",
}
(OUT / "q8_redundancy.json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: v for k, v in out.items() if k != "tensors"}, indent=2))
