"""Fetch the pinned public checkpoint and verify its published weights digest."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import shutil
from urllib.request import urlopen

MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
from paths import RUNS
CHECKPOINT = RUNS / "checkpoint"
WEIGHTS_SHA = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"


def fetch(name):
    path = CHECKPOINT / name
    if not path.exists():
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}?download=true"
        temp = path.with_suffix(path.suffix + ".partial")
        with urlopen(url, timeout=120) as response, temp.open("wb") as output:
            shutil.copyfileobj(response, output, length=2**20)
        temp.replace(path)
    if name == "model.safetensors":
        with path.open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == WEIGHTS_SHA
    print(name, path.stat().st_size, flush=True)


if __name__ == "__main__":
    CHECKPOINT.mkdir(parents=True, exist_ok=True)
    allowed = {"model.safetensors", "config.json", "generation_config.json", "tokenizer.json",
               "merges.txt", "vocab.json", "special_tokens_map.json", "tokenizer_config.json", "README.md"}
    url = f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true"
    with urlopen(url, timeout=30) as response:
        metadata = json.load(response)
    assert metadata["sha"] == REVISION
    files = [s["rfilename"] for s in metadata["siblings"] if s["rfilename"] in allowed]
    assert "model.safetensors" in files
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, files))
