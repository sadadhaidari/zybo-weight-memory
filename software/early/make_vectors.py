from pathlib import Path
import json, struct, hashlib
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gguf_blocks import Model, decode, TYPES

ROOT = Path(__file__).resolve().parent
(ROOT / "results").mkdir(exist_ok=True)
rng = np.random.default_rng(60052026)
cases = []
labels = []


def add(raw, typ, acts, label):
    q, d = decode(raw, typ)
    a = np.array(acts, dtype=np.int8)
    assert len(q) == len(a)
    dot = sum(int(x) * int(y) for x, y in zip(q, a))
    scale24 = int(d * 2**24)
    assert scale24 / 2**24 == d
    scaled = dot * scale24
    assert -(1 << 63) <= scaled < (1 << 63)
    fmt = {2: 0, 8: 1, 42: 2}[typ]
    data = bytes(raw).ljust(36, b"\0")
    act = a.tobytes().ljust(64, b"\0")
    cases.append(
        f'{fmt:x} {int.from_bytes(data,"little"):072x} {int.from_bytes(act,"little"):0128x} {dot & ((1<<24)-1):06x} {scaled & ((1<<64)-1):016x}'
    )
    labels.append(label)


def pack(q, typ, scale):
    q = np.array(q, dtype=np.int32)
    if typ == 8:
        b = q.astype(np.int8).tobytes()
    elif typ == 2:
        u = (q + 8).astype(np.uint8)
        b = (u[:16] | (u[16:] << 4)).tobytes()
    else:
        u = (q + 1).astype(np.uint8).reshape(-1, 4)
        b = (u[:, 0] | u[:, 1] << 2 | u[:, 2] << 4 | u[:, 3] << 6).tobytes()
    return struct.pack("<e", scale) + b


for typ, lo, hi in [(8, -128, 128), (2, -8, 8), (42, -1, 3)]:
    n = TYPES[typ][1]
    # Every weight/activation pair occurs; separate impulse and random tests
    # reduce the risk that opposing product errors cancel within a dot.
    for a in range(-128, 128):
        for start in range(lo, hi, n):
            q = np.resize(np.arange(start, min(start + n, hi)), n)
            add(
                pack(q, typ, 1.0), typ, np.full(n, a), f"operand-grid-{typ}-{a}-{start}"
            )
    for i in range(200):
        q = rng.integers(lo, hi, n)
        a = rng.integers(-128, 128, n)
        if i < 64:
            a[:] = 0
            a[i % n] = [-128, -1, 1, 127][i % 4]
        scale = [0.0, 2**-24, 2**-14, -0.03125, 0.25, 1.0, 65504.0][i % 7]
        add(pack(q, typ, scale), typ, a, f"directed-random-{typ}-{i}")

for label, filename in [
    ("q8", "qwen3.5-2b-q8-copy.gguf"),
    ("q4", "qwen3.5-2b-q4_0.gguf"),
    ("q2", "qwen3.5-2b-q2_0.gguf"),
    ("mixed", "qwen3.5-2b-mixed.gguf"),
]:
    m = Model(ROOT / "models" / filename)
    selected = [
        t
        for t in m.tensors.values()
        if any(f"blk.{k}." in t["name"] for k in range(24))
        and any(
            x in t["name"]
            for x in ["ffn_up.weight", "ffn_gate.weight", "ffn_down.weight"]
        )
    ]
    for t in selected:
        blocks = m.blocks(t["name"])
        typ = t["type"]
        n = TYPES[typ][1]
        for ix in rng.choice(len(blocks), size=4, replace=False):
            add(
                blocks[ix], typ, rng.integers(-128, 128, n), f'{label}:{t["name"]}:{ix}'
            )
    hidden = np.load(ROOT / "diagnostics/trace.npz")["hidden"]
    t = m.tensors["token_embd.weight"]
    blocks = m.blocks(t["name"])
    n = TYPES[t["type"]][1]
    for i in range(64):
        row = int(rng.integers(0, 248320))
        part = int(rng.integers(0, 2048 // n))
        h = hidden[i]
        scale = max(float(np.max(np.abs(h))) / 127, 1e-12)
        act = np.clip(np.rint(h / scale), -127, 127).astype(np.int8)[
            part * n : (part + 1) * n
        ]
        add(
            blocks[row * (2048 // n) + part],
            t["type"],
            act,
            f"{label}:head-captured-input-{i}:row-{row}:block-{part}",
        )

path = ROOT / "results/vectors.txt"
path.write_text("\n".join(cases) + "\n")
info = {
    "cases": len(cases),
    "real_model_blocks": sum(":" in s for s in labels),
    "real_head_activation_blocks": sum("head-captured" in s for s in labels),
    "seed": 60052026,
    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    "scope": "Exact packed codes/scales from all 24 feed-forward blocks and head. Feed-forward activations are random stress inputs; head activations are captured native inputs rounded to INT8. Full-model inference tests use the native runner, not this circuit.",
    "labels": labels,
}
(ROOT / "results/vector_manifest.json").write_text(json.dumps(info, indent=2))
print("Vectors", len(cases), "real model blocks", info["real_model_blocks"])
