from pathlib import Path
import numpy as np, json, hashlib
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gguf_blocks import Model
from lossless_codec import encode, decode, selftest

root = Path(__file__).resolve().parent
(root / "results").mkdir(exist_ok=True)
rng = np.random.default_rng(60051026)
vectors = []
labels = []
modes = [0, 0, 0, 0]


def add(raw, label):
    data = np.frombuffer(bytes(raw), dtype=np.uint8)
    assert len(data) == 34
    out, bits, counts = encode(data)
    assert np.array_equal(decode(out, 1), data)
    modes[int(out[0] & 3)] += 1
    vectors.append(
        f'{int.from_bytes(data.tobytes(),"little"):072x} {bits:03x} {int.from_bytes(out.tobytes(),"little"):072x}'
    )
    labels.append(label)


selftest()
for v in range(256):
    add(bytes([v, 255 - v]) + bytes([v]) * 32, f"constant-{v}")
    add(bytes([v, 255 - v]) + bytes((v + i) % 256 for i in range(32)), f"ramp-{v}")
for i in range(2048):
    raw = rng.integers(0, 256, 34, dtype=np.uint8)
    if i % 2 == 0:
        raw[2:] = rng.integers(-32, 32, 32, dtype=np.int8).view(np.uint8)
    add(raw, f"random-{i}")
source = (
    Path.home()
    / ".ollama/models/blobs/sha256-b709d81508a078a686961de6ca07a953b895d9b286c46e17f00fb267f4f2d297"
)
m = Model(source)
real = 0
for t in m.tensors.values():
    if t["type"] != 8:
        continue
    blocks = m.blocks(t["name"])
    for i in rng.choice(len(blocks), min(16, len(blocks)), replace=False):
        add(blocks[i], f'{t["name"]}:{i}')
        real += 1
path = root / "results/lossless_vectors.txt"
path.write_text("\n".join(vectors) + "\n")
(root / "results/lossless_vector_manifest.json").write_text(
    json.dumps(
        {
            "cases": len(vectors),
            "real_model_blocks": real,
            "modes": modes,
            "seed": 60051026,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "labels": labels,
        },
        indent=2,
    )
)
print("Vectors", len(vectors), "real model blocks", real, "modes", modes)
