"""Exact Q8_0 block codec shared with the RTL specification; no precision loss."""

from pathlib import Path
import json, hashlib, struct, time
import numpy as np
from numba import njit
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gguf_blocks import Model

ROOT = Path(__file__).resolve().parent
(ROOT / "results").mkdir(exist_ok=True)
MAGIC = b"RQC10000"


@njit(inline="always")
def put(out, pos, acc, held, value, bits):
    acc |= np.uint64(value) << np.uint64(held)
    held += bits
    while held >= 8:
        out[pos] = acc & np.uint64(255)
        pos += 1
        acc >>= np.uint64(8)
        held -= 8
    return pos, acc, held


@njit(inline="always")
def get(data, pos, acc, held, bits):
    while held < bits:
        if pos >= len(data):
            raise ValueError("Truncated stream")
        acc |= np.uint64(data[pos]) << np.uint64(held)
        pos += 1
        held += 8
    value = acc & ((np.uint64(1) << np.uint64(bits)) - np.uint64(1))
    return pos, acc >> np.uint64(bits), held - bits, int(value)


@njit
def encode(data):
    assert len(data) % 34 == 0
    out = np.zeros(len(data) // 34 * 35 + 8, dtype=np.uint8)
    pos = 0
    acc = np.uint64(0)
    held = 0
    counts = np.zeros(4, dtype=np.int64)
    for off in range(0, len(data), 34):
        c4 = 160
        c5 = 192
        c6 = 224
        for i in range(32):
            v = int(data[off + 2 + i])
            q = v if v < 128 else v - 256
            u = 2 * q if q >= 0 else -2 * q - 1
            c4 += u >> 4
            c5 += u >> 5
            c6 += u >> 6
        mode = 0
        best = 256
        if c4 < best:
            mode = 1
            best = c4
        if c5 < best:
            mode = 2
            best = c5
        if c6 < best:
            mode = 3
            best = c6
        counts[mode] += 1
        pos, acc, held = put(out, pos, acc, held, mode, 2)
        pos, acc, held = put(
            out, pos, acc, held, int(data[off]) + (int(data[off + 1]) << 8), 16
        )
        for i in range(32):
            v = int(data[off + 2 + i])
            if mode == 0:
                pos, acc, held = put(out, pos, acc, held, v, 8)
            else:
                q = v if v < 128 else v - 256
                u = 2 * q if q >= 0 else -2 * q - 1
                k = mode + 3
                quot = u >> k
                code = (1 << quot) | ((u & ((1 << k) - 1)) << (quot + 1))
                pos, acc, held = put(out, pos, acc, held, code, quot + 1 + k)
    bit_count = pos * 8 + held
    if held:
        out[pos] = acc & np.uint64(255)
        pos += 1
    return out[:pos], bit_count, counts


@njit
def decode(data, blocks):
    out = np.zeros(blocks * 34, dtype=np.uint8)
    pos = 0
    acc = np.uint64(0)
    held = 0
    for block in range(blocks):
        off = 34 * block
        pos, acc, held, mode = get(data, pos, acc, held, 2)
        pos, acc, held, scale = get(data, pos, acc, held, 16)
        out[off] = scale & 255
        out[off + 1] = scale >> 8
        for i in range(32):
            if mode == 0:
                pos, acc, held, v = get(data, pos, acc, held, 8)
            else:
                k = mode + 3
                quot = 0
                while True:
                    pos, acc, held, b = get(data, pos, acc, held, 1)
                    if b:
                        break
                    quot += 1
                    if quot > 15:
                        raise ValueError("Invalid unary code")
                pos, acc, held, rem = get(data, pos, acc, held, k)
                u = (quot << k) | rem
                if u > 255:
                    raise ValueError("Invalid Q8 code")
                q = u // 2 if u % 2 == 0 else -(u // 2) - 1
                v = q & 255
            out[off + 2 + i] = v
    return out


def selftest():
    rng = np.random.default_rng(6005)
    for n in [1, 2, 65, 1000]:
        data = rng.integers(0, 256, n * 34, dtype=np.uint8)
        for value in [0, 1, 127, 128, 255]:
            data[:34] = value
            packed, bits, _ = encode(data)
            restored = decode(packed, n)
            assert np.array_equal(restored, data)
    try:
        decode(np.array([], dtype=np.uint8), 1)
    except ValueError:
        pass
    else:
        raise AssertionError("Truncation accepted")


def compress(source, target):
    m = Model(source)
    segments = []
    counts = np.zeros(4, dtype=np.int64)
    tensors = sorted(
        [t for t in m.tensors.values() if t["type"] == 8], key=lambda t: t["offset"]
    )
    temp = target.with_suffix(".payload")
    cursor = 0
    start = time.perf_counter()
    with temp.open("wb") as dst:

        def raw(lo, hi):
            if hi > lo:
                offset = dst.tell()
                dst.write(m.mapping[lo:hi].tobytes())
                segments.append(
                    {
                        "kind": "raw",
                        "start": lo,
                        "raw_bytes": hi - lo,
                        "offset": offset,
                        "stored_bytes": hi - lo,
                    }
                )

        for ti, t in enumerate(tensors):
            lo = m.data_start + t["offset"]
            raw(cursor, lo)
            data = m.data(t["name"])
            for begin in range(0, len(data), 65536 * 34):
                chunk = data[begin : begin + 65536 * 34]
                out, bits, c = encode(chunk)
                counts += c
                offset = dst.tell()
                if len(out) >= len(chunk):
                    dst.write(chunk.tobytes())
                    kind = "raw"
                    size = len(chunk)
                else:
                    dst.write(out.tobytes())
                    kind = "q8"
                    size = len(out)
                segments.append(
                    {
                        "kind": kind,
                        "start": lo + begin,
                        "raw_bytes": len(chunk),
                        "offset": offset,
                        "stored_bytes": size,
                        "bits": bits,
                    }
                )
            cursor = lo + t["bytes"]
            if ti % 32 == 0:
                print("Encoded tensors", ti + 1, "/", len(tensors), flush=True)
        raw(cursor, len(m.mapping))
    elapsed = time.perf_counter() - start
    manifest = {
        "version": 1,
        "source_bytes": len(m.mapping),
        "source_sha256": hashlib.file_digest(
            Path(source).open("rb"), "sha256"
        ).hexdigest(),
        "segments": segments,
        "mode_counts": counts.tolist(),
        "encode_seconds": elapsed,
        "format": "Each Q8 block: 2-bit mode, 16 unchanged scale bits, 32 codes. Mode 0 raw eight-bit; modes 1/2/3 use signed zigzag and Rice k=4/5/6. LSB-first. Each segment padded to a byte. Raw fallback at segment level. Other file bytes copied exactly.",
    }
    header = json.dumps(manifest, separators=(",", ":")).encode()
    with target.open("wb") as dst, temp.open("rb") as src:
        dst.write(MAGIC)
        dst.write(struct.pack("<Q", len(header)))
        dst.write(header)
        while b := src.read(8 * 1024 * 1024):
            dst.write(b)
    return manifest


def restore(source, target):
    start = time.perf_counter()
    with source.open("rb") as src, target.open("wb") as dst:
        assert src.read(8) == MAGIC
        length = struct.unpack("<Q", src.read(8))[0]
        assert length < 16 * 1024 * 1024
        info = json.loads(src.read(length))
        base = src.tell()
        cursor = 0
        for s in info["segments"]:
            assert s["start"] == cursor
            src.seek(base + s["offset"])
            b = src.read(s["stored_bytes"])
            assert len(b) == s["stored_bytes"]
            if s["kind"] == "q8":
                b = decode(
                    np.frombuffer(b, dtype=np.uint8), s["raw_bytes"] // 34
                ).tobytes()
            assert len(b) == s["raw_bytes"]
            dst.write(b)
            cursor += len(b)
        assert cursor == info["source_bytes"]
    digest = hashlib.file_digest(target.open("rb"), "sha256").hexdigest()
    assert digest == info["source_sha256"], "Restored model differs"
    return {
        "restore_seconds": time.perf_counter() - start,
        "restored_sha256": digest,
        "bit_exact": True,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run the original Q8/Rice reference codec."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Check synthetic inputs without a model file.",
    )
    args = parser.parse_args()
    selftest()
    print("Codec self-tests passed", flush=True)
    if args.self_test:
        raise SystemExit(0)
    (ROOT / "models").mkdir(exist_ok=True)
    source = (
        Path.home()
        / ".ollama/models/blobs/sha256-b709d81508a078a686961de6ca07a953b895d9b286c46e17f00fb267f4f2d297"
    )
    target = ROOT / "models/qwen3.5-2b-lossless.rqc"
    info = compress(source, target)
    check = restore(target, ROOT / "models/qwen3.5-2b-restored.gguf")
    result = {k: v for k, v in info.items() if k != "segments"}
    result.update(check)
    result["compressed_bytes"] = target.stat().st_size
    result["saving_percent"] = 100 * (
        1 - result["compressed_bytes"] / result["source_bytes"]
    )
    result["producer"] = "Compiled software reference for the RTL codec; Q8 prototype."
    (ROOT / "results/lossless_result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
