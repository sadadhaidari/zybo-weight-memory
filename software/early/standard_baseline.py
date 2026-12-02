from pathlib import Path
import json, time, hashlib, zstandard as zstd

root = Path(__file__).resolve().parent
(root / "results").mkdir(exist_ok=True)
source = (
    Path.home()
    / ".ollama/models/blobs/sha256-b709d81508a078a686961de6ca07a953b895d9b286c46e17f00fb267f4f2d297"
)
(root / "models").mkdir(exist_ok=True)
target = root / "models/qwen3.5-2b-zstd3.zst"
start = time.perf_counter()
with source.open("rb") as src, target.open("wb") as dst:
    zstd.ZstdCompressor(level=3).copy_stream(src, dst)
seconds = time.perf_counter() - start
h = hashlib.sha256()
count = 0
with target.open("rb") as src, zstd.ZstdDecompressor().stream_reader(src) as reader:
    while b := reader.read(4 * 1024 * 1024):
        h.update(b)
        count += len(b)
assert count == source.stat().st_size and h.hexdigest() == source.name.removeprefix(
    "sha256-"
)
result = {
    "codec": "Zstandard",
    "version": zstd.__version__,
    "level": 3,
    "source_bytes": count,
    "compressed_bytes": target.stat().st_size,
    "saving_percent": 100 * (1 - target.stat().st_size / count),
    "bit_exact": True,
    "sha256": h.hexdigest(),
    "encode_seconds": seconds,
    "scope": "Size baseline. Host elapsed times are not an isolated performance comparison or FPGA measurement.",
}
(root / "results/zstd_baseline.json").write_text(json.dumps(result, indent=2))
print(result)
