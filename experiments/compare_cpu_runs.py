"""Verify the two native CPU paths and collect the literal model continuations."""
from pathlib import Path
import json
import numpy as np

from argparse import ArgumentParser
parser = ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path, help="SmolLM2 CPU benchmark results and score arrays")
parser.add_argument("--out", type=Path, help="Write the comparison and transcripts here.")
args = parser.parse_args()
here = args.directory
out = args.out or here
out.mkdir(parents=True,exist_ok=True)


def read(name):
    return json.loads((here / name).read_text(encoding="utf-8-sig"))


def check_pair(raw_tag, packed_tag):
    raw = read(raw_tag + "-result.json")
    packed = read(packed_tag + "-result.json")
    for key in ("model", "context", "threads", "n_batch", "gpu_layers", "model_tensor_bytes", "runtime_sha256", "cache_enabled"):
        assert raw[key] == packed[key], key
    with np.load(here / (raw_tag + "-logits.npz")) as r, np.load(here / (packed_tag + "-logits.npz")) as p:
        a, b = r["logits"], p["logits"]
        assert a.shape == b.shape and a.dtype == b.dtype == np.float32
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
    output = []
    for before, after in zip(raw["traces"], packed["traces"], strict=True):
        assert before["prompt"] == after["prompt"] and before["prompt_tokens"] == after["prompt_tokens"]
        assert before["generated_tokens"] == after["generated_tokens"] and before["text"] == after["text"]
        output.append({
            "prompt": before["prompt"],
            "original_output": before["text"],
            "packed_output": after["text"],
            "prompt_token_ids": before["prompt_tokens"],
            "generated_token_ids": before["generated_tokens"],
        })
    assert packed["decoded_rows"] > 0 and raw["decoded_rows"] == 0
    return output, {
        "reference": raw_tag,
        "comparison": packed_tag,
        "bit_identical_finite_float32_scores": int(a.size),
        "score_vectors_including_final": len(a),
        "generated_tokens": sum(len(t["generated_token_ids"]) for t in output),
        "packed_rows_decoded_live_during_inference": packed["decoded_rows"],
    }


transcript1, two = check_pair("raw", "packed")
transcript2, months = check_pair("months-raw", "months-compressed")
_, cap_pair = check_pair("raw", "cap-compressed")
raw, packed = read("raw-result.json"), read("packed-result.json")
manifest = read("archive_manifest.json")
validator = read("native-byte-validation.log")
budget = read("cap-exit.json")
assert validator["pass"] and validator["restored_bytes"] == manifest["raw_tensor_bytes"] == raw["model_tensor_bytes"]
assert budget["cap-raw"] != 0 and budget["cap-compressed"] == 0
capped_raw_log = (here / "cap-raw.log").read_text(encoding="utf-8-sig")
assert "GGML_ASSERT(ctx->mem_buffer != NULL) failed" in capped_raw_log
summary = {
    "checkpoint": "HuggingFaceTB/SmolLM2-135M",
    "official_revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "settings": "Native llama.cpp commit 391fac164 with project row loader, CPU only, 2 threads, context 512, batch 32, greedy argmax. Modes run in separate processes.",
    "gguf_sha256": manifest["source_sha256"],
    "runtime_sha256": raw["runtime_sha256"],
    "raw_gguf_tensor_bytes": manifest["raw_tensor_bytes"],
    "packed_payload_and_row_index_bytes": manifest["payload_index_bytes"],
    "tensor_byte_reduction_percent": manifest["reduction_percent"],
    "packed_allocations_bytes_from_runtime": packed["compressed_store_allocated_bytes"],
    "native_byte_verification": validator,
    "independent_uncapped_pairs": [two, months],
    "combined_generated_tokens_identical": two["generated_tokens"] + months["generated_tokens"],
    "combined_bit_identical_float32_scores": two["bit_identical_finite_float32_scores"] + months["bit_identical_finite_float32_scores"],
    "prompt_set_for_speed_and_memory": [item["prompt"] for item in transcript1],
    "raw_vs_packed": {
        "resident_working_set_ready_bytes": [r["ram_ready"]["rss"] for r in [raw, packed]],
        "peak_resident_working_set_bytes": [r["ram_final"]["peak_wset"] for r in [raw, packed]],
        "peak_private_commit_bytes": [r["ram_final"]["peak_pagefile"] for r in [raw, packed]],
        "decode_tokens_per_second_single_uncapped_run": [r["decode_tokens_per_second"] for r in [raw, packed]],
    },
    "calibrated_windows_process_private_commit_cap_bytes": budget["calibrated_limit_bytes"],
    "cap_basis": "Selected after measuring the raw and packed uncapped private commit on these two prompts. This is a limit on one Windows process.",
    "cap_raw_exit": budget["cap-raw"],
    "cap_raw_last_error": "GGML_ASSERT(ctx->mem_buffer != NULL) failed during graph memory reservation, before the first generated token.",
    "cap_packed_exit": budget["cap-compressed"],
    "cap_packed_vs_uncapped_reference": cap_pair,
}
(out / "transcripts.json").write_text(json.dumps(transcript1 + transcript2, indent=2) + "\n")
(out / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
print(f"PASS: {summary['combined_generated_tokens_identical']} generated tokens, {summary['combined_bit_identical_float32_scores']} scores.")
