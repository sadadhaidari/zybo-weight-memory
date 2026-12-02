"""Measure native whole-model decode cost at three prompt lengths."""

import json, time
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stock_native import Runner

ROOT = Path(__file__).resolve().parent


def main():
    r = Runner()
    records = []
    start = r.tokens("<|im_start|>user\nRead these notes. ")
    filler = r.tokens("The controller reads stored weights and computes a score. ")[1:]
    tail = r.tokens(
        "\nExplain how to reduce data transfers in a processor.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    # Rotate the order to reduce a fixed warmup/thermal-order effect.
    for repeat, lengths in enumerate(((64, 256, 768), (256, 768, 64), (768, 64, 256))):
        for length in lengths:
            n = length - len(start) - len(tail)
            assert n > 0
            tokens = start + (filler * (n // len(filler) + 1))[:n] + tail
            assert len(tokens) == length
            r.clear()
            before = time.perf_counter()
            for offset in range(0, len(tokens), 256):
                r.step(tokens[offset : offset + 256])
            prefill = (time.perf_counter() - before) * 1000
            token = int(r.logits().argmax())
            times = []
            for step in range(36):
                before = time.perf_counter()
                r.step([token])
                elapsed = (time.perf_counter() - before) * 1000
                token = int(r.logits().argmax())
                if step >= 4:
                    times.append(elapsed)
            records.append(
                {
                    "prompt_tokens": length,
                    "repeat": repeat,
                    "prefill_ms": prefill,
                    "decode_ms": times,
                }
            )
            print(length, repeat, float(np.mean(times)), flush=True)
    r.close()
    summary = []
    for length in (64, 256, 768):
        group = [z for z in records if z["prompt_tokens"] == length]
        means = [float(np.mean(z["decode_ms"])) for z in group]
        summary.append(
            {
                "prompt_tokens": length,
                "decode_steps": sum(len(z["decode_ms"]) for z in group),
                "mean_decode_ms": float(np.mean(means)),
                "repeat_mean_ms_min": min(means),
                "repeat_mean_ms_max": max(means),
                "tokens_per_second": 1000 / float(np.mean(means)),
            }
        )
    (ROOT / "context_scale.json").write_text(
        json.dumps(
            {
                "runs": records,
                "summary": summary,
                "scope": "Unmodified full native model, three repeated runs per prompt length, 32 timed single-token decode steps after four discarded warmup steps. Context extends during each run. This tests context cost; it is not a larger-parameter-model test or an adaptive-kernel speed test.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
