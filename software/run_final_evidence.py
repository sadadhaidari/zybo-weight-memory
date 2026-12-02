from pathlib import Path
import argparse, subprocess, sys, json, hashlib, statistics
import numpy as np

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(
    description="Compare the raw and packed CPU paths on Qwen."
)
parser.add_argument(
    "--with-stock",
    action="store_true",
    help="Also run the measured Ollama version, if installed.",
)
args = parser.parse_args()


def run(script, args, tag, expected=0):
    with (ROOT / (tag + ".log")).open("w") as f:
        p = subprocess.run(
            [sys.executable, str(ROOT / script)] + args,
            cwd=ROOT,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    assert p.returncode == expected, (tag, p.returncode)
    print("DONE", tag, flush=True)


def pair(tag, threads, steps=32, extra=[]):
    for mode in ["raw", "compressed"]:
        name = mode + "-" + tag
        run(
            "bench_runtime.py",
            [
                "--mode",
                mode,
                "--tag",
                name,
                "--threads",
                str(threads),
                "--steps",
                str(steps),
            ]
            + extra,
            name,
        )
    a = np.load(ROOT / ("raw-" + tag + "-logits.npz"))["logits"]
    b = np.load(ROOT / ("compressed-" + tag + "-logits.npz"))["logits"]
    assert np.array_equal(a.view("u4"), b.view("u4")), tag
    return {
        "tag": tag,
        "exact_scores": a.size,
        "raw": json.loads((ROOT / ("raw-" + tag + "-result.json")).read_text()),
        "compressed": json.loads(
            (ROOT / ("compressed-" + tag + "-result.json")).read_text()
        ),
    }


pairs = [pair("final" + str(i), 12) for i in range(1, 4)]
long = pair("long", 12, 48, ["--long"])
threads = [pair("final-t" + str(t), t, 8) for t in [2, 6]]
if args.with_stock:
    run(
        "stock_benchmark.py",
        ["--mode", "raw", "--tag", "stock-final", "--threads", "12", "--steps", "32"],
        "stock-final",
    )
for mode in ["raw", "compressed"]:
    tag = mode + "-budget-final"
    run(
        "bench_runtime.py",
        [
            "--mode",
            mode,
            "--tag",
            tag,
            "--threads",
            "12",
            "--steps",
            "8",
            "--memory-limit",
            "4500000000",
        ],
        tag,
        1 if mode == "raw" else 0,
    )
assert "failed to allocate" in (ROOT / "raw-budget-final.log").read_text()
stock_sanity = None
if args.with_stock:
    stock = json.loads((ROOT / "stock-final-result.json").read_text())
    stock_scores = np.load(ROOT / "stock-final-logits.npz")["logits"]
    ref = np.load(ROOT / "raw-final1-logits.npz")["logits"]
    stock_sanity = {
        "result": stock,
        "same_greedy_ids": all(
            s["generated_tokens"] == r["generated_tokens"]
            for s, r in zip(stock["traces"], pairs[0]["raw"]["traces"], strict=True)
        ),
        "score_max_absolute_difference": float(np.max(np.abs(ref - stock_scores))),
        "bit_exact": bool(np.array_equal(ref.view("u4"), stock_scores.view("u4"))),
    }
rawrate = statistics.median(p["raw"]["decode_tokens_per_second"] for p in pairs)
comprate = statistics.median(p["compressed"]["decode_tokens_per_second"] for p in pairs)
rawram = statistics.median(p["raw"]["ram_final"]["peak_wset"] for p in pairs)
compram = statistics.median(p["compressed"]["ram_final"]["peak_wset"] for p in pairs)
hashes = {
    name: hashlib.file_digest((ROOT / name).open("rb"), "sha256").hexdigest()
    for name in [
        "qwen3.5-2b-bf16.gguf",
        "weights.rqr",
        "patterns.gguf",
        "patterns.rqr",
        "vectors.txt",
    ]
    if (ROOT / name).is_file()
}
out = {
    "pairs": pairs,
    "long_pair": long,
    "thread_pairs": threads,
    "median": {
        "raw_tokens_s": rawrate,
        "compressed_tokens_s": comprate,
        "generation_speedup": comprate / rawrate,
        "raw_peak_rss": rawram,
        "compressed_peak_rss": compram,
        "peak_rss_reduction_fraction": 1 - compram / rawram,
    },
    "exact_score_comparisons_repeats": sum(p["exact_scores"] for p in pairs),
    "exact_scores_long": long["exact_scores"],
    "source_hashes": hashes,
    "stock_sanity": stock_sanity,
    "budget": {
        "private_committed_process_limit_bytes": 4500000000,
        "raw_allocation_failed": True,
        "compressed": json.loads(
            (ROOT / "compressed-budget-final-result.json").read_text()
        ),
    },
    "scope": "Full converted BF16 text model; vision and MTP excluded equally. CPU-only resident inference. Matched local build, 512 context, 32 batch. This experiment measures the CPU path.",
}
assert (
    len(
        {
            json.dumps(x["runtime_sha256"], sort_keys=True)
            for p in pairs + [long] + threads
            for x in [p["raw"], p["compressed"]]
        }
    )
    == 1
)
(ROOT / "comparison-final.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out["median"], indent=2), flush=True)
