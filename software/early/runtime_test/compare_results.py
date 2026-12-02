from pathlib import Path
import json, re, hashlib, statistics
import numpy as np

ROOT = Path(__file__).resolve().parent
comparisons = []
for tag in ["repeat1", "repeat2", "final", "full"]:
    a = json.loads((ROOT / f"raw-{tag}-result.json").read_text())
    b = json.loads((ROOT / f"compressed-{tag}-result.json").read_text())
    x = np.load(ROOT / f"raw-{tag}-logits.npz")["logits"]
    z = np.load(ROOT / f"compressed-{tag}-logits.npz")["logits"]
    assert a["runtime_sha256"] == b["runtime_sha256"]
    assert np.array_equal(x.view("u4"), z.view("u4"))
    assert [p["generated_tokens"] for p in a["traces"]] == [
        p["generated_tokens"] for p in b["traces"]
    ]
    raw = a["ram_final"]["peak_wset"]
    packed = b["ram_final"]["peak_wset"]
    assert packed < raw
    comparisons.append(
        {
            "tag": tag,
            "bit_exact_logits": True,
            "logit_values": int(x.size),
            "generated_tokens": sum(len(p["generated_tokens"]) for p in a["traces"]),
            "raw_peak_working_set": raw,
            "compressed_peak_working_set": packed,
            "saved_peak_bytes": raw - packed,
            "peak_reduction_percent": 100 * (raw - packed) / raw,
            "raw_peak_commit": a["ram_final"]["peak_pagefile"],
            "compressed_peak_commit": b["ram_final"]["peak_pagefile"],
            "raw_decode_tokens_per_second": a["decode_tokens_per_second"],
            "compressed_decode_tokens_per_second": b["decode_tokens_per_second"],
            "raw_prefill_seconds": [p["prefill_seconds"] for p in a["traces"]],
            "compressed_prefill_seconds": [p["prefill_seconds"] for p in b["traces"]],
            "runtime_sha256": a["runtime_sha256"],
        }
    )
manifest = json.loads((ROOT / "archive_manifest.json").read_text())
ignored = {
    name: int(size)
    for name, size in re.findall(
        r"model has unused tensor (\S+) \(size = (\d+) bytes\)",
        (ROOT / "raw-final.log").read_text(),
    )
}
ignored_b = {
    name: int(size)
    for name, size in re.findall(
        r"model has unused tensor (\S+) \(size = (\d+) bytes\)",
        (ROOT / "compressed-final.log").read_text(),
    )
}
assert ignored == ignored_b
active = [t for t in manifest["tensors"] if t["name"] not in ignored]
raw_active = sum(t["raw_bytes"] for t in active)
packed_active = sum(t["payload_bytes"] + t["index_bytes"] for t in active)
validation = json.loads((ROOT / "native-byte-validation.json").read_text())
assert (
    validation["pass"] and validation["restored_bytes"] == manifest["raw_tensor_bytes"]
)
result = {
    "model_source_sha256": manifest["source_sha256"],
    "native_all_tensor_validation": validation,
    "active_tensors": len(active),
    "active_raw_weight_bytes": raw_active,
    "active_packed_weight_and_index_bytes": packed_active,
    "active_weight_reduction_percent": 100 * (raw_active - packed_active) / raw_active,
    "ignored_in_both_modes": ignored,
    "comparisons": comparisons,
    "final_build_pair_count": 3,
    "final_build_exact_logit_values": sum(c["logit_values"] for c in comparisons[:3]),
    "final_build_peak_saving_bytes_range": [
        min(c["saved_peak_bytes"] for c in comparisons[:3]),
        max(c["saved_peak_bytes"] for c in comparisons[:3]),
    ],
    "prior_full_run_note": "The full run predates a cache-generation guard. It uses matching raw/compressed DLLs. The final three pairs use the final DLLs.",
    "source_sha256": {
        p.name: hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
        for p in [
            ROOT / "rqc.cpp",
            ROOT / "rqc.h",
            ROOT / "patch_runtime.py",
            ROOT / "bench_runtime.py",
        ]
    },
}
(ROOT / "comparison.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
