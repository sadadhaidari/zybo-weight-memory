"""Regression checks for native archive errors and rollback."""

from pathlib import Path
import ctypes as C, os, struct, json, shutil
import native_model as n

ROOT = Path(__file__).resolve().parent
load = n.bind("llama_rqc_load_file", C.c_int, [n.P, C.c_char_p])
size = n.bind("ggml_rqc_bytes", C.c_uint64, [], n.base)


def record(name):
    b = name.encode()
    return struct.pack("<I", len(b)) + b + struct.pack("<4Q", 64, 64, 0, 0) + bytes(64)


tests = {
    "missing": b"RQROW001" + struct.pack("<I", 319),
    "unknown": b"RQROW001" + struct.pack("<I", 320) + record("unknown.tensor"),
    "duplicate": b"RQROW001" + struct.pack("<I", 320) + record("blk.0.ssm_a") * 2,
}
out = {}
p = ROOT / "loader-test.tmp"
try:
    for name, data in list(tests.items()) + [("trailing", None)]:
        if data is None:
            shutil.copyfile(ROOT / "weights.rqr", p)
            with p.open("ab") as f:
                f.write(b"extra")
        else:
            p.write_bytes(data)
        mp = n.model_default()
        mp.no_alloc = True
        mp.n_gpu_layers = 0
        mp.load_mtp = False
        mp.use_extra_bufts = False
        mp.load_mode = 0
        mp.lazy_mode = 0
        model = n.load(os.fsencode(ROOT / "qwen3.5-2b-bf16.gguf"), mp)
        assert model
        try:
            rc = load(model, os.fsencode(p))
            assert rc < 0, (name, rc)
            assert size() == 0, (name, size())
            out[name] = {
                "rejected": True,
                "return_code": rc,
                "owned_bytes_after_error": size(),
            }
        finally:
            n.free_model(model)
    (ROOT / "loader-validation.json").write_text(json.dumps(out, indent=2))
    print(out)
finally:
    p.unlink(missing_ok=True)
