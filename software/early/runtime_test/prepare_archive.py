"""Offline row packaging; each compressed row uses the bit-exact RTL codec."""

from pathlib import Path
import sys, struct, hashlib, json, time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent), str(ROOT.parent.parent)]
from gguf_blocks import Model
from lossless_codec import encode, decode

source = ROOT.parent / "models/qwen3.5-2b-q8-copy.gguf"
m = Model(source)
dest = ROOT / "weights.rqr"
stats = []
start = time.perf_counter()
with dest.open("wb") as f:
    f.write(b"RQROW001")
    f.write(struct.pack("<I", len(m.tensors)))
    for name, t in m.tensors.items():
        raw = m.data(name)
        name_b = name.encode()
        f.write(struct.pack("<I", len(name_b)))
        f.write(name_b)
        if t["type"] == 8:
            rowbytes = t["dims"][0] // 32 * 34
            rows = len(raw) // rowbytes
            parts = []
            offsets = [0]
            raw_rows = 0
            digest = hashlib.sha256()
            for i in range(rows):
                row = raw[i * rowbytes : (i + 1) * rowbytes]
                out, _, _ = encode(row)
                if len(out) < len(row):
                    restored = decode(out, len(row) // 34)
                    assert np.array_equal(restored, row)
                    payload = b"\1" + out.tobytes()
                    digest.update(restored)
                else:
                    payload = b"\0" + row.tobytes()
                    raw_rows += 1
                    digest.update(row)
                parts.append(payload)
                offsets.append(offsets[-1] + len(payload))
            payload = b"".join(parts)
            index = np.array(offsets, dtype="<u4")
            assert digest.hexdigest() == hashlib.sha256(raw).hexdigest()
            # Keep a whole tensor raw if row headers and indexes erase the gain.
            if len(payload) + index.nbytes >= len(raw):
                rows = 0
                rowbytes = 0
                payload = raw.tobytes()
                index = np.array([], dtype="<u4")
        else:
            rows = 0
            rowbytes = 0
            payload = raw.tobytes()
            index = np.array([], dtype="<u4")
            raw_rows = 0
        f.write(struct.pack("<QQQQ", len(raw), len(payload), rows, rowbytes))
        f.write(index)
        f.write(payload)
        stats.append(
            dict(
                name=name,
                raw_bytes=len(raw),
                payload_bytes=len(payload),
                index_bytes=index.nbytes,
                rows=rows,
                raw_rows=raw_rows,
                sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
        if len(stats) % 32 == 0:
            print("Verified", len(stats), "tensors", flush=True)
result = {
    "source": str(source),
    "source_sha256": hashlib.file_digest(source.open("rb"), "sha256").hexdigest(),
    "archive_bytes": dest.stat().st_size,
    "raw_tensor_bytes": sum(t["raw_bytes"] for t in stats),
    "payload_index_bytes": sum(t["payload_bytes"] + t["index_bytes"] for t in stats),
    "tensors": stats,
    "all_rows_roundtrip_exact": True,
    "seconds": time.perf_counter() - start,
}
(ROOT / "archive_manifest.json").write_text(json.dumps(result, indent=2))
print(json.dumps({k: v for k, v in result.items() if k != "tensors"}), flush=True)
