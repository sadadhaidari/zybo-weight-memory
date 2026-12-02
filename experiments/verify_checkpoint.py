"""Apply the project's row archive format to the original SmolLM2 safetensors weights."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
from fetch_smol import CHECKPOINT, MODEL, REVISION, WEIGHTS_SHA

HERE = Path(__file__).resolve().parent
from paths import SOFTWARE, RUNS
DEFAULT_PROJECT = SOFTWARE


def window(bits):
    # Same sampling and 15-exponent window as the Qwen archive builder.
    sample = bits[::max(1, len(bits) // 262144)]
    histogram = np.bincount((sample >> 7) & 255, minlength=256)
    return int(np.convolve(histogram, np.ones(15, np.int64), mode="valid").argmax())


def write_archive(entries, output, pack_row):
    records = []
    with output.open("wb") as stream:
        stream.write(b"RQROW001" + struct.pack("<I", len(entries)))
        for name, shape, bits in entries:
            encoded_rows = []
            offsets = [0]
            base = None
            raw_rows = 0
            eligible = len(shape) == 2 and shape[-1] % 32 == 0 and bits.nbytes >= 65536
            if eligible:
                base = window(bits)
                for row in bits.reshape(shape):
                    encoded = pack_row(row, base)
                    encoded_rows.append(encoded)
                    raw_rows += int(encoded[0] == 0)
                    offsets.append(offsets[-1] + len(encoded))
            if encoded_rows and offsets[-1] + len(offsets) * 4 < bits.nbytes:
                payload = b"".join(encoded_rows)
                index = np.array(offsets, dtype="<u4").tobytes()
                rows, width = shape
            else:
                payload, index, rows, width = bits.tobytes(), b"", 0, 0
            name_bytes = name.encode("utf-8")
            stream.write(struct.pack("<I", len(name_bytes)) + name_bytes)
            stream.write(struct.pack("<QQQQ", bits.nbytes, len(payload), rows, 2 * width))
            stream.write(index)
            stream.write(payload)
            records.append(dict(name=name, shape=shape, exponent_base=base, eligible=eligible,
                                packed_rows=rows, escaped_to_raw_rows=raw_rows,
                                original_bytes=bits.nbytes, payload_bytes=len(payload),
                                index_bytes=len(index)))
    return records


def verify_archive(entries, archive, original_header, unpack_row):
    recovered = hashlib.sha256(original_header)
    with archive.open("rb") as stream:
        assert stream.read(8) == b"RQROW001" and struct.unpack("<I", stream.read(4))[0] == len(entries)
        for name, shape, bits in entries:
            name_len = struct.unpack("<I", stream.read(4))[0]
            assert stream.read(name_len).decode("utf-8") == name
            raw_size, payload_size, rows, row_bytes = struct.unpack("<QQQQ", stream.read(32))
            assert raw_size == bits.nbytes
            if rows:
                assert rows == shape[0] and row_bytes == 2 * shape[1]
                offsets = np.frombuffer(stream.read((rows + 1) * 4), dtype="<u4")
                data = stream.read(payload_size)
                assert offsets[0] == 0 and offsets[-1] == len(data) == payload_size
                for i, source in enumerate(bits.reshape(shape)):
                    restored = unpack_row(data[offsets[i]:offsets[i + 1]], shape[1])
                    assert np.array_equal(source, restored), (name, i)
                    recovered.update(restored.tobytes())
            else:
                raw = stream.read(payload_size)
                assert raw == bits.tobytes(), name
                recovered.update(raw)
        assert stream.read(1) == b""
    assert recovered.hexdigest() == WEIGHTS_SHA
    return recovered.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec-dir", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT/"model.safetensors")
    parser.add_argument("--out", type=Path, default=RUNS/"smol-archive")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.codec_dir))
    from exponent_codec import pack_row, unpack_row

    source = args.checkpoint
    with source.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == WEIGHTS_SHA
        handle.seek(0)
        prefix = handle.read(8)
        header = handle.read(struct.unpack("<Q", prefix)[0])
    metadata = json.loads(header)
    metadata.pop("__metadata__", None)
    start = len(prefix) + len(header)
    words = np.memmap(source, mode="r", offset=start, dtype="<u2")
    entries = []
    end = 0
    for name, info in sorted(metadata.items(), key=lambda item: item[1]["data_offsets"][0]):
        begin, finish = info["data_offsets"]
        assert begin == end and info["dtype"] == "BF16"
        assert finish - begin == 2 * int(np.prod(info["shape"]))
        entries.append((name, info["shape"], words[begin // 2:finish // 2]))
        end = finish
    assert end == words.nbytes
    archive = args.out / "smollm2-native-weights.rqr"
    records = write_archive(entries, archive, pack_row)
    print("Archive written. Checking all rows against original bits.", flush=True)
    restored_sha = verify_archive(entries, archive, prefix + header, unpack_row)
    totals = {key: sum(r[key] for r in records) for key in
              ("original_bytes", "payload_bytes", "index_bytes", "packed_rows", "escaped_to_raw_rows")}
    raws = totals["original_bytes"]
    stored = totals["payload_bytes"] + totals["index_bytes"]
    archive_size = archive.stat().st_size
    result = dict(model=MODEL, revision=REVISION, checkpoint_sha256=WEIGHTS_SHA,
                  reassembled_checkpoint_sha256=restored_sha,
                  codec_sha256=hashlib.sha256((args.codec_dir / "exponent_codec.py").read_bytes()).hexdigest(),
                  bf16_weights_compared=raws // 2, bf16_tensors=len(records),
                  packed_matrices=sum(r["packed_rows"] > 0 for r in records),
                  unchanged_tensors=sum(r["packed_rows"] == 0 for r in records),
                  **totals, payload_plus_offsets_bytes=stored,
                  serialized_archive_bytes=archive_size, archive_header_bytes=archive_size - stored,
                  storage_savings_pct=100 * (raws - stored) / raws,
                  storage_savings_pct_including_archive_headers=100 * (raws - archive_size) / raws,
                  method="Original safetensors tensors in file order. Qwen codec's eligibility, row headers, offsets and raw fallback. Every restored row compared as uint16; original safetensors header is reused only for reconstruction of the source file digest.",
                  tensors=records)
    (args.out / "checkpoint_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "tensors"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
