"""Generate complete native-model traces and time the full decode path."""

from pathlib import Path
import json
import time
import subprocess
import hashlib
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stock_native import Runner, MODEL, set_embd, get_name

ROOT = Path(__file__).resolve().parent

PROMPTS = [
    "Explain how a CPU cache speeds up a program.",
    "Give three steps to diagnose a laptop that will not charge.",
    "What should I pack for a weekend camping trip in cool weather?",
    "Write a short email asking to move a meeting from 10 AM to noon.",
    "A circuit has a 12 volt source and a 6 ohm resistor. Find the current.",
    "Explain why a solar panel produces less power in shade.",
    "How can I reduce the time spent loading data in a program?",
    "Write a Python function that returns the largest number in a list.",
    "A train travels 120 kilometers in 90 minutes. What is its average speed?",
    "Suggest a simple dinner with rice, beans, and tomatoes.",
    "Explain the difference between RAM and an SSD.",
    "A robot sees an obstacle directly ahead. Describe a safe response.",
    "Summarize this note: The delivery is late. The team needs the parts by Friday.",
    "Translate this sentence into Spanish: The library closes at six.",
    "Explain what happens when a person opens a website in a browser.",
    "A shop offers 20 percent off a 45 dollar item. Find the sale price.",
]


def prompt(text):
    return (
        "<|im_start|>user\n"
        + text
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def main():
    r = Runner()
    states = []
    native = []
    cases = []
    runs = []
    timings = []
    # Warm the CUDA graph and allocation path before the recorded runs.
    r.step(r.tokens(prompt("Explain what a computer does.")))
    for _ in range(12):
        r.step([int(r.logits().argmax())])
    for pi, p in enumerate(PROMPTS):
        r.clear()
        set_embd(r.ctx, False)
        start = time.perf_counter()
        r.step(r.tokens(prompt(p)))
        prefill = time.perf_counter() - start
        first = int(r.logits().argmax())
        out = [first]
        run_ms = []
        set_embd(r.ctx, True)
        for step in range(32):
            start = time.perf_counter()
            r.step([out[-1]])
            duration = (time.perf_counter() - start) * 1000
            logits = r.logits()
            nxt = int(logits.argmax())
            out.append(nxt)
            run_ms.append(duration)
            if step in (0, 7, 15, 31):
                states.append(r.hidden())
                native.append(logits)
                cases.append(
                    {
                        "prompt": pi,
                        "decode_step": step,
                        "native_token": nxt,
                        "input_tokens": r.tokens(prompt(p)) + out[:-1],
                    }
                )
        timings.extend(run_ms[4:])
        runs.append(
            {
                "prompt": p,
                "prompt_tokens": len(r.tokens(prompt(p))),
                "prefill_ms": prefill * 1000,
                "decode_ms": run_ms,
                "token_ids": out,
                "output": r.text(out),
            }
        )
        print(
            "Captured prompt", pi + 1, "mean decode ms", np.mean(run_ms[4:]), flush=True
        )
    np.savez_compressed(
        ROOT / "trace.npz", hidden=np.array(states), native_logits=np.array(native)
    )
    if (ROOT / "manifest.json").exists():
        manifest = json.loads((ROOT / "manifest.json").read_text())
        manifest["trace_sha256"] = hashlib.sha256(
            (ROOT / "trace.npz").read_bytes()
        ).hexdigest()
        (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    info = {
        "model_path": str(MODEL),
        "native_commit": "391fac164",
        "prompt_template": prompt("{prompt}"),
        "cases": cases,
        "runs": runs,
        "decode_ms_mean": float(np.mean(timings)),
        "decode_ms_median": float(np.median(timings)),
        "decode_tokens_per_second": 1000 / float(np.mean(timings)),
        "timed_steps": len(timings),
        "scope": "16 fixed prompts, 32 generated decode steps each; 64 captured head inputs. Timings include embedding export; prompts and first four decode steps per prompt excluded.",
    }
    info["gpu_snapshot"] = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    (ROOT / "capture.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    r.close()
    # Separate instrumented pass. Each callback boundary waits for the device.
    # These segment times include launch/callback cost and alter CUDA graph use.
    clock = {}
    segments = []

    def cb(t, ask, user):
        name = get_name(t).decode()
        if ask:
            return name in ("result_norm", "result_output")
        now = time.perf_counter()
        if name == "result_norm":
            clock["norm"] = now
        elif name == "result_output" and "norm" in clock:
            clock["head_ms"] = (now - clock["norm"]) * 1000
        return True

    r = Runner(cb)
    for pi, p in enumerate(PROMPTS[:4]):
        r.clear()
        r.step(r.tokens(prompt(p)))
        token = int(r.logits().argmax())
        for step in range(20):
            start = time.perf_counter()
            r.step([token])
            total = (time.perf_counter() - start) * 1000
            token = int(r.logits().argmax())
            if step >= 4:
                segments.append(
                    {
                        "prompt": pi,
                        "step": step,
                        "total_ms": total,
                        "head_ms": clock["head_ms"],
                    }
                )
    r.close()
    (ROOT / "profile.json").write_text(
        json.dumps(
            {
                "segments": segments,
                "scope": "Synchronized wall times in an instrumented graph. Head segment begins after result_norm and ends after result_output. Includes launch and callback overhead; not a production CUDA kernel speed claim.",
            },
            indent=2,
        )
    )
    print("Capture complete", info["decode_tokens_per_second"], "tokens/s", flush=True)


if __name__ == "__main__":
    main()
