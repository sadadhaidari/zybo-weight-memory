from pathlib import Path
import json, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
from gguf_blocks import Model, TYPES

TYPES[30] = ("BF16", 1, 2)


def frame(bits, base):
    exp = (bits >> 7) & 255
    delta = exp.astype(np.int16) - base
    common = (delta >= 0) & (delta < 15)
    codes = np.where(common, delta, 15).astype(np.uint8)
    payload = ((bits & 127) | ((bits >> 8) & 128)).astype(np.uint8)
    packed = np.concatenate(
        (payload, codes[:16] | (codes[16:] << 4), exp[~common].astype(np.uint8))
    ).tobytes()
    return packed


count = 0
rng = np.random.default_rng(6005)
real = 0
with (ROOT / "vectors.txt").open("w") as f:

    def add(bits, base):
        global count
        packed = frame(bits, base)
        f.write(
            f'{base:02x} {int.from_bytes(bits.astype("<u2").tobytes(),"little"):0128x} {int.from_bytes(packed,"little"):0160x} {len(packed)}\n'
        )
        count += 1

    for v in range(65536):
        bits = np.full(32, 120 << 7, dtype=np.uint16)
        bits[v % 32] = v
        add(bits, 112)
    for i in range(1024):
        add(rng.integers(0, 65536, 32, dtype=np.uint16), int(rng.integers(0, 242)))
    m = Model(ROOT / "qwen3.5-2b-bf16.gguf")
    manifest = json.loads((ROOT / "archive_manifest.json").read_text())
    for t in manifest["tensors"]:
        if not t["rows"]:
            continue
        blocks = m.data(t["name"]).view("<u2").reshape(-1, 32)
        for j in np.linspace(0, len(blocks) - 1, 8, dtype=int):
            add(blocks[j], t["exponent_base"])
            real += 1
digest = hashlib.sha256((ROOT / "vectors.txt").read_bytes()).hexdigest()
(ROOT / "rtl_vector_manifest.json").write_text(
    json.dumps(
        {
            "cases": count,
            "all_bf16_bit_patterns": 65536,
            "random_blocks": 1024,
            "real_model_blocks": real,
            "sha256": digest,
        },
        indent=2,
    )
)
print(count, "vectors", real, "real-model blocks")
