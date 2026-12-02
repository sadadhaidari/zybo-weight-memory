from pathlib import Path
import hashlib, json, numpy as np

root = Path(__file__).resolve().parent / "results"
paths = [root / "q8-probes.npz", root / "restored-probes.npz"]
a, b = [np.load(p)["logits"] for p in paths]
assert a.shape == b.shape == (4, 248320)
assert np.array_equal(a, b)
result = {
    "full_model_probes": 4,
    "logits_per_probe": 248320,
    "bit_identical_logit_arrays": True,
    "max_absolute_difference": float(np.max(np.abs(a - b))),
    "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    "scope": "Same native CPU runner and two threads. Eight-bit text copy versus restored original GGUF. Complete-file SHA equality is the stronger all-weights preservation check.",
}
(root / "native_probe_comparison.json").write_text(json.dumps(result, indent=2))
print(result)
