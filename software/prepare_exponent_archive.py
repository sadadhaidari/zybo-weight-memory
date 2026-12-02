from pathlib import Path
import argparse, struct, json, hashlib, time
import numpy as np

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(
    description="Pack model weights into a row-addressable archive."
)
parser.add_argument("--model", type=Path, default=ROOT / "qwen3.5-2b-bf16.gguf")
parser.add_argument("--out", type=Path, default=ROOT)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
from gguf_blocks import Model, TYPES
from exponent_codec import pack_row, unpack_row

TYPES[30] = ("BF16", 1, 2)
source = args.model
m = Model(source)
records = []
start = time.perf_counter()
with (args.out / "weights.rqr").open("wb") as f:
    f.write(b"RQROW001")
    f.write(struct.pack("<I", len(m.tensors)))
    for name, t in m.tensors.items():
        raw = m.data(name)
        nb = name.encode()
        f.write(struct.pack("<I", len(nb)))
        f.write(nb)
        eligible = (
            t["type"] == 30
            and len(t["dims"]) == 2
            and t["dims"][0] % 32 == 0
            and t["bytes"] >= 65536
        )
        index = np.array([], dtype="<u4")
        base = None
        rows = 0
        rowbytes = 0
        if eligible:
            bits = raw.view("<u2")
            sample = bits[:: max(1, len(bits) // 262144)]
            hist = np.bincount((sample >> 7) & 255, minlength=256)
            base = int(np.convolve(hist, np.ones(15, np.int64), mode="valid").argmax())
            rowbytes = t["dims"][0] * 2
            rows = t["bytes"] // rowbytes
            parts = []
            offsets = [0]
            raw_rows = 0
            for i in range(rows):
                row = bits[i * t["dims"][0] : (i + 1) * t["dims"][0]]
                packed = pack_row(row, base)
                if i in [0, rows // 2, rows - 1]:
                    assert np.array_equal(unpack_row(packed, len(row)), row)
                raw_rows += packed[0] == 0
                parts.append(packed)
                offsets.append(offsets[-1] + len(packed))
            payload = b"".join(parts)
            index = np.array(offsets, dtype="<u4")
            if len(payload) + index.nbytes >= len(raw):
                rows = 0
                rowbytes = 0
                payload = raw.tobytes()
                index = np.array([], dtype="<u4")
        else:
            payload = raw.tobytes()
            raw_rows = 0
        f.write(struct.pack("<QQQQ", len(raw), len(payload), rows, rowbytes))
        f.write(index)
        f.write(payload)
        records.append(
            {
                "name": name,
                "type": t["type"],
                "dims": t["dims"],
                "raw_bytes": len(raw),
                "payload_bytes": len(payload),
                "index_bytes": index.nbytes,
                "rows": rows,
                "raw_rows": raw_rows,
                "exponent_base": base,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
        if len(records) % 32 == 0:
            print("Packed", len(records), "tensors", flush=True)
total = sum(t["raw_bytes"] for t in records)
packed = sum(t["payload_bytes"] + t["index_bytes"] for t in records)
with source.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
out = {
    "source": source.name,
    "source_sha256": digest,
    "source_bytes": source.stat().st_size,
    "archive_bytes": (args.out / "weights.rqr").stat().st_size,
    "raw_tensor_bytes": total,
    "payload_index_bytes": packed,
    "reduction_percent": 100 * (total - packed) / total,
    "seconds": time.perf_counter() - start,
    "tensors": records,
    "validation": "Full native byte comparison is required before claiming exact restoration.",
}
(args.out / "archive_manifest.json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: v for k, v in out.items() if k != "tensors"}, indent=2))
