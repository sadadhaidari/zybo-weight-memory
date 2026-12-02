"""Matched real inference: CPU, identical BF16 text weights, resident compressed store."""

from pathlib import Path
import argparse, os, json, time, ctypes as C, hashlib
import numpy as np
import psutil
import native_model as n

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["raw", "compressed"], required=True)
p.add_argument("--tag")
p.add_argument("--steps", type=int, default=8)
p.add_argument("--smoke", action="store_true")
p.add_argument("--long", action="store_true")
p.add_argument("--threads", type=int, default=2)
p.add_argument("--memory-limit", type=int)
p.add_argument("--model", type=Path, default=ROOT / "qwen3.5-2b-bf16.gguf")
p.add_argument("--out", type=Path, default=ROOT)
p.add_argument("--prompt", help="Use one literal prompt.")
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
if args.memory_limit:
    from memory_budget import enforce

    enforce(args.memory_limit)
    print("ENFORCED private commit limit", args.memory_limit, flush=True)
process = psutil.Process()
start = time.perf_counter()


def ram():
    m = process.memory_info()
    return {k: getattr(m, k) for k in ("rss", "peak_wset", "private", "peak_pagefile")}


initial = ram()
mp = n.model_default()
mp.n_gpu_layers = 0
mp.load_mtp = False
mp.load_mode = 0
mp.lazy_mode = 0
mp.use_extra_bufts = False
mp.no_alloc = args.mode == "compressed"
r = n.Runner.__new__(n.Runner)
r.model = n.load(os.fsencode(args.model), mp)
assert r.model
if args.mode == "compressed":
    rc = n.bind("llama_rqc_load_file", C.c_int, [n.P, C.c_char_p])(
        r.model, os.fsencode(args.out / "weights.rqr")
    )
    assert rc == 0, rc
loaded = ram()
cp = n.ctx_default()
cp.n_ctx = 512
cp.n_batch = 32
cp.n_ubatch = 32
cp.n_threads = args.threads
cp.n_threads_batch = args.threads
cp.offload_kqv = False
cp.op_offload = False
cp.embeddings = False
r.ctx = n.init(r.model, cp)
assert r.ctx
r.vocab = n.vocab_get(r.model)
r.n_vocab = n.n_vocab(r.vocab)
model_bytes = n.bind("llama_model_size", C.c_uint64, [n.P])(r.model)
store_bytes = n.bind("ggml_rqc_bytes", C.c_uint64, [], n.base)()
row_count = n.bind("ggml_rqc_rows_decoded", C.c_uint64, [], n.base)
ready = ram()
load_seconds = time.perf_counter() - start
prompts = (
    ["The capital of France is"]
    if args.smoke
    else ["The capital of France is", "12 volts / 6 ohms ="]
)
if args.long:
    prompts = [
        "Explain how a CPU cache reduces stalls. Compare sequential reads with random reads. Use these details: "
        + "Load a block, restore its exact bits, then use it in the next calculation. "
        * 18
    ]
if args.prompt is not None:
    prompts = [args.prompt]
logits = []
traces = []
all_times = []
resident = []
checks = []
for prompt in prompts:
    r.clear()
    tokens = r.tokens(prompt)
    tick = time.perf_counter()
    for i in range(0, len(tokens), 32):
        r.step(tokens[i : i + 32])
    prefill = time.perf_counter() - tick
    generated = []
    times = []
    resident.append(ram())
    for step in range(args.steps):
        a = r.logits()
        assert np.isfinite(a).all()
        logits.append(a)
        token = int(a.argmax())
        generated.append(token)
        tick = time.perf_counter()
        r.step([token])
        times.append(time.perf_counter() - tick)
        resident.append(ram())
        print(
            args.mode,
            "prompt",
            len(traces),
            "step",
            step,
            "seconds",
            round(times[-1], 3),
            "RAM",
            resident[-1]["rss"],
            flush=True,
        )
    logits.append(r.logits())
    traces.append(
        {
            "prompt": prompt,
            "prompt_tokens": tokens,
            "generated_tokens": generated,
            "text": r.text(generated),
            "prefill_seconds": prefill,
            "decode_seconds": times,
        }
    )
    all_times += times
final = ram()
total = time.perf_counter() - start
tag = args.tag or args.mode
np.savez(args.out / (tag + "-logits.npz"), logits=np.stack(logits))
result = {
    "mode": args.mode,
    "tag": tag,
    "model": args.model.name,
    "threads": args.threads,
    "context": 512,
    "n_batch": 32,
    "gpu_layers": 0,
    "load_mode": "resident allocations, no mmap",
    "model_tensor_bytes": model_bytes,
    "compressed_store_allocated_bytes": store_bytes,
    "decoder_scratch_bytes_per_thread": 65536,
    "row_cache_bytes_per_thread": 131072,
    "cache_enabled": not bool(os.environ.get("RQC_DISABLE_CACHE")),
    "decoded_rows": row_count(),
    "ram_initial": initial,
    "ram_weights_loaded": loaded,
    "ram_ready": ready,
    "ram_final": final,
    "ram_samples": resident,
    "load_seconds": load_seconds,
    "total_seconds": total,
    "decode_tokens_per_second": len(all_times) / sum(all_times),
    "traces": traces,
    "logit_vectors": len(logits),
    "logit_values": sum(len(x) for x in logits),
    "binding": Path(n.__file__).name,
    "use_extra_bufts": bool(mp.use_extra_bufts),
    "runtime_sha256": {
        p.name: hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
        for p in n.DLL.glob("*.dll")
    },
}
(args.out / (tag + "-result.json")).write_text(json.dumps(result, indent=2))
print("RESULT", tag, result["decode_tokens_per_second"], final, flush=True)
r.close()
