"""Generate eight tokens on CPU with ordinary vs physically restored input embeddings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from paths import RUNS, SOFTWARE
from physical import check_bank, preserved_board, save
import numpy as np


class LiveRows:
    def __init__(self, board):
        self.board = board

    def embedding(self, raw, base):
        if len(raw) % 64:
            raise ValueError("Expected complete groups of 32 BF16 values")
        items = [(raw[i:i+64], base) for i in range(0, len(raw), 64)]
        if len(items) > 64:
            raise ValueError("Embedding row exceeds the maximum raw bank capacity")
        rows = check_bank(self.board, items)
        return b"".join(r["restored"] for r in rows), dict(
            frames=len(rows), raw_bytes=len(raw),
            payload_word_bytes=sum(r["aligned_bytes"] for r in rows),
            descriptor_bytes=sum(r["directory_bytes"] for r in rows))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=RUNS/"checkpoint"/"model.safetensors")
    parser.add_argument("--out", type=Path, default=RUNS/"smol-board")
    parser.add_argument("inference_dir", type=Path)
    parser.add_argument("--serial", required=True)
    a = parser.parse_args()
    a.inference_dir = a.inference_dir.resolve()
    import native_model as n
    from gguf_blocks import Model, TYPES
    from stress_qwen import test_case
    TYPES[30] = ("BF16", 1, 2)
    gpath = a.inference_dir / "SmolLM2-135M-BF16.gguf"
    model = Model(gpath)
    meta = model.tensors["token_embd.weight"]
    assert meta["type"] == 30
    dim, vocab = meta["dims"]
    weights = model.data("token_embd.weight").view("<u2").reshape(vocab, dim)
    from physical import read_checkpoint
    upstream = read_checkpoint(a.checkpoint)
    assert np.array_equal(weights, upstream["model.embed_tokens.weight"])
    manifest = json.loads((a.inference_dir / "archive_manifest.json").read_text())
    base = next(t["exponent_base"] for t in manifest["tensors"] if t["name"] == "token_embd.weight")
    runner = n.Runner.__new__(n.Runner)
    mp = n.model_default()
    mp.n_gpu_layers=0
    mp.use_extra_bufts=False
    mp.load_mtp=False
    runner.model = n.load(os.fsencode(gpath), mp)
    if not runner.model:
        raise RuntimeError("GGUF load failed")
    cp = n.ctx_default()
    cp.n_ctx=512
    cp.n_batch=cp.n_ubatch=32
    cp.n_threads=cp.n_threads_batch=2
    cp.offload_kqv=False
    cp.op_offload=False
    runner.ctx=n.init(runner.model,cp)
    if not runner.ctx:
        raise RuntimeError("Context failed")
    runner.vocab=n.vocab_get(runner.model)
    runner.n_vocab=n.n_vocab(runner.vocab)
    cases = {"capital":("The capital of France is",8), "voltage":("12 volts / 6 ohms =",8), "months":("January, February, March, April,",4)}
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(model="HuggingFaceTB/SmolLM2-135M",revision="93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
                   gguf_sha256=sha(gpath),checkpoint_sha256=sha(a.checkpoint),
                   original_embedding_matrix_matches_gguf_bitwise=True, embedding_width=dim,
                   embedding_base=base,embeddings="All prompt and feedback rows were written, read and decoded on real hardware. Both paths used the same CPU transformer weights.",
                   threads=2, context=512,batch=32,greedy_steps=[8,8,4],raw_mode_tags="CPU token IDs versus BF16 embedding rows supplied by the board",
                   timing="Includes extra per-slot direct RAM and descriptor validation over USB/JTAG.",cases=[])
    try:
        with preserved_board(a.serial, out) as board:
            for name, (prompt, steps) in cases.items():
                result = test_case(n, runner, LiveRows(board), weights, base, name, prompt, steps)
                save(out / f"{name}.json", result)
                summary["cases"].append({k:v for k,v in result.items() if k != "rows"})
                if (result["exact_scores"] != result["compared_scores"] or result["byte_mismatches"]
                        or result["generated_tokens_equal"] != steps or not result["control_first_prediction_scores_changed"]):
                    raise AssertionError(f"Disagreement in {name}, see its detailed result.")
        summary["prior_bank_restored_and_verified"] = True
        save(out / "live_results.json", summary)
    finally:
        runner.close()


if __name__ == "__main__":
    main()
