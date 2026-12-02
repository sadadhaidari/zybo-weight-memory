from pathlib import Path
import struct
import numpy as np
from exponent_codec import pack_row

ROOT = Path(__file__).resolve().parent
# Every BF16 bit pattern must survive an escape inside a compressed row.
bits = np.full((65536, 64), 120 << 7, dtype="<u2")
for i in range(65536):
    bits[i, i % 64] = i
name = b"pattern.weight"
with (ROOT / "patterns.gguf").open("wb") as f:
    f.write(b"GGUF" + struct.pack("<IQQ", 3, 1, 0))
    f.write(
        struct.pack("<Q", len(name)) + name + struct.pack("<IQQIQ", 2, 64, 65536, 30, 0)
    )
    f.write(b"\0" * ((-f.tell()) % 32))
    f.write(bits)
parts = [pack_row(row, 112) for row in bits]
assert all(p[0] == 2 for p in parts)
offsets = np.cumsum([0] + [len(p) for p in parts], dtype="<u4")
payload = b"".join(parts)
with (ROOT / "patterns.rqr").open("wb") as f:
    f.write(b"RQROW001" + struct.pack("<I", 1))
    f.write(struct.pack("<I", len(name)) + name)
    f.write(struct.pack("<QQQQ", bits.nbytes, len(payload), len(bits), 128))
    f.write(offsets)
    f.write(payload)
print("Native fixture: all 65536 bit patterns inside packed rows")
