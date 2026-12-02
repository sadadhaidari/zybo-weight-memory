"""Fetch a pinned publisher checkpoint; preserve the installed quantized models."""

from pathlib import Path
import urllib.request, json, hashlib, time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "official_bf16"
OUT.mkdir(exist_ok=True)
meta = json.loads((ROOT / "qwen_checkpoint.json").read_text())
revision = meta["sha"]
names = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    "model.safetensors-00001-of-00001.safetensors",
]
records = []
for name in names:
    entry = next(e for e in meta["siblings"] if e["rfilename"] == name)
    target = OUT / name
    expected = entry.get("lfs", {}).get("sha256")
    size = entry["size"]
    if not target.exists() or target.stat().st_size != size:
        req = urllib.request.Request(
            f"https://huggingface.co/Qwen/Qwen3.5-2B/resolve/{revision}/{name}",
            headers={"User-Agent": "ECE6005 compression research"},
        )
        start = time.perf_counter()
        total = 0
        last = start
        with urllib.request.urlopen(req, timeout=60) as response, target.with_suffix(
            target.suffix + ".part"
        ).open("wb") as f:
            while chunk := response.read(4 * 1024 * 1024):
                f.write(chunk)
                total += len(chunk)
                if time.perf_counter() - last > 10:
                    print(name, total, "/", size, flush=True)
                    last = time.perf_counter()
        assert total == size, (total, size)
        target.with_suffix(target.suffix + ".part").replace(target)
    with target.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if expected:
        assert digest == expected, (name, digest, expected)
    records.append(
        {
            "name": name,
            "bytes": size,
            "sha256": digest,
            "publisher_lfs_sha256": expected,
        }
    )
    print("Verified", name, size, flush=True)
(ROOT / "checkpoint_manifest.json").write_text(
    json.dumps(
        {"publisher": "Qwen/Qwen3.5-2B", "revision": revision, "files": records},
        indent=2,
    )
)
