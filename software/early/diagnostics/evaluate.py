"""Replay the certificate on a trained 2B head, with exact integer sums.

The installed Q8_0 weights and FP16 scales are retained. Activations are
quantized to signed INT8 per captured vector, as in the preceding experiment.
This changes the numeric contract relative to the native runner. Both native
and unrounded activation reference tokens are checked and reported separately.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
from pathlib import Path
import hashlib, json, time, csv
import numpy as np
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parent
MODEL = (
    Path.home()
    / ".ollama/models/blobs/sha256-b709d81508a078a686961de6ca07a953b895d9b286c46e17f00fb267f4f2d297"
)


def main():
    start = time.perf_counter()
    r = GGUFReader(str(MODEL))
    ts = {t.name: t for t in r.tensors}
    assert "output.weight" not in ts
    head = ts["token_embd.weight"]
    assert int(head.tensor_type) == 8
    width, rows = map(int, head.shape)
    assert width == 2048
    raw = head.data.reshape(rows, width // 32, 34)
    trace = np.load(ROOT / "trace.npz")
    hidden = trace["hidden"].astype(np.float64)
    native = trace["native_logits"]
    assert np.isfinite(hidden).all() and np.isfinite(native).all()
    act_scale = np.max(np.abs(hidden), axis=1) / 127
    x = np.rint(hidden / act_scale[:, None]).clip(-127, 127).astype(np.int64)
    exact = np.empty((rows, len(x)), dtype=np.int64)
    mid2 = np.empty_like(exact)
    radius2 = np.empty_like(exact)
    unrounded = np.empty((rows, len(x)), dtype=np.float64)
    x64 = x.T.astype(np.float64)
    abs_groups = np.abs(x).reshape(len(x), -1, 32).sum(-1).T.astype(np.float64)
    sum_groups = x.reshape(len(x), -1, 32).sum(-1).T.astype(np.float64)
    worst_abs_sum = 0
    min_scale = float("inf")
    max_scale = 0
    for lo in range(0, rows, 2048):
        hi = min(lo + 2048, rows)
        block = raw[lo:hi]
        scales = (
            block[:, :, :2].copy().view("<f2").reshape(hi - lo, -1).astype(np.float64)
        )
        # Every finite FP16 scale is an integer multiple of 2**-24.
        si = np.rint(scales * 2**24).astype(np.int64)
        assert np.array_equal(si.astype(np.float64) * 2**-24, scales)
        assert np.all(
            (si > 0) & (si <= 65535)
        ), "Exact uint16 scale format does not fit"
        q = block[:, :, 2:].view(np.int8).astype(np.int64)
        weighted = (q * si[:, :, None]).reshape(hi - lo, width)
        bound = int(np.max(np.abs(weighted).sum(1))) * 127
        worst_abs_sum = max(worst_abs_sum, bound)
        # All integer products and partial sums fit exactly in IEEE float64.
        # BLAS is used only under this exact-integer envelope.
        assert bound * 8 < 2**53
        full = weighted.astype(np.float64) @ x64
        base = ((q >> 4) * 16 * si[:, :, None]).reshape(hi - lo, width).astype(
            np.float64
        ) @ x64
        middle = 2 * base + 15 * (si.astype(np.float64) @ sum_groups)
        radius = 15 * (np.abs(si).astype(np.float64) @ abs_groups)
        assert np.max(np.abs(middle)) + np.max(radius) < 2**53
        assert np.array_equal(full, np.rint(full))
        exact[lo:hi] = full.astype(np.int64)
        mid2[lo:hi] = middle.astype(np.int64)
        radius2[lo:hi] = radius.astype(np.int64)
        unrounded[lo:hi] = (weighted.astype(np.float64) @ hidden.T) * 2**-24
        min_scale = min(min_scale, float(scales.min()))
        max_scale = max(max_scale, float(scales.max()))
        if lo % 32768 == 0:
            print(
                "Rows",
                hi,
                "/",
                rows,
                "seconds",
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    assert np.all(2 * exact >= mid2 - radius2) and np.all(2 * exact <= mid2 + radius2)
    # Prefix max equals the incumbent of a correct streaming implementation:
    # a rejected row cannot improve the incumbent because its upper bound fails.
    prefix = np.maximum.accumulate(exact, axis=0)
    fetch = np.ones_like(exact, dtype=bool)
    fetch[1:] = (mid2[1:] + radius2[1:]) > 2 * prefix[:-1]
    full_tokens = exact.argmax(0)
    fixed_tokens = mid2.argmax(0)
    native_tokens = native.argmax(1)
    float_tokens = unrounded.argmax(0)
    scalar_checks = 0
    for case in range(len(x)):
        for row in (0, int(full_tokens[case]), int(mid2[:, case].argmax())):
            rb = raw[row]
            ss = np.rint(
                rb[:, :2].copy().view("<f2").reshape(-1).astype(np.float64) * 2**24
            ).astype(np.int64)
            qq = rb[:, 2:].view(np.int8).reshape(-1)
            scalar = sum(
                int(qq[i]) * int(ss[i // 32]) * int(x[case, i]) for i in range(width)
            )
            assert scalar == int(exact[row, case])
            scalar_checks += 1
    chosen = np.argmax(np.where(fetch, exact, np.iinfo(np.int64).min), axis=0)
    assert np.array_equal(chosen, full_tokens)
    # Independent row-at-a-time decision audit, with explicit first-row fetch.
    audit_counts = np.zeros(len(x), dtype=np.int64)
    best = np.full(len(x), np.iinfo(np.int64).min)
    best_id = np.zeros(len(x), dtype=np.int64)
    for row in range(rows):
        need = (
            np.ones(len(x), dtype=bool)
            if row == 0
            else mid2[row] + radius2[row] > 2 * best
        )
        audit_counts += need
        update = need & (exact[row] > best)
        best[update] = exact[row, update]
        best_id[update] = row
    assert np.array_equal(audit_counts, fetch.sum(0)) and np.array_equal(
        best_id, full_tokens
    )
    # Full text decode touches transformer block weights and the tied head.
    # Vision and unused multi-token prediction (MTP) tensors are excluded.
    text_tensors = [
        t
        for t in r.tensors
        if t.name.startswith("blk.")
        or t.name in ("token_embd.weight", "output_norm.weight")
    ]
    text_bytes = sum(t.n_bytes for t in text_tensors)
    all_bytes = sum(t.n_bytes for t in r.tensors)
    base_bytes = rows * (width // 2 + 2 * (width // 32))
    correction_per_row = width // 2
    full_head_bytes = head.n_bytes
    counts = fetch.sum(0)
    adaptive_bytes = base_bytes + counts * correction_per_row
    total_read_baseline = text_bytes + width * 34 // 32  # one input embedding row
    gain = full_head_bytes - adaptive_bytes
    # A diagnostic ablation seeds the incumbent from the largest coarse score.
    # It needs a second pass or a score buffer, unlike the original stream.
    seed = mid2.argmax(0)
    seed_score = exact[seed, np.arange(len(x))]
    prior = np.empty_like(exact)
    prior[0] = seed_score
    prior[1:] = np.maximum(prefix[:-1], seed_score)
    seeded = (mid2 + radius2) >= 2 * prior
    seeded[seed, np.arange(len(x))] = True
    assert np.array_equal(
        np.argmax(np.where(seeded, exact, np.iinfo(np.int64).min), axis=0), full_tokens
    )
    seed_counts = seeded.sum(0)
    categories = {
        "head": int(head.n_bytes),
        "feed_forward": 0,
        "attention_and_recurrent": 0,
        "norms_and_other": 0,
    }
    for t in text_tensors:
        if t is head:
            continue
        key = (
            "feed_forward"
            if ".ffn_" in t.name and "norm" not in t.name
            else "norms_and_other" if "norm" in t.name else "attention_and_recurrent"
        )
        categories[key] += t.n_bytes
    gaps = np.sort(exact, axis=0)[-1] - np.sort(exact, axis=0)[-2]
    results = []
    for k in range(len(x)):
        results.append(
            {
                "case": k,
                "native_token": int(native_tokens[k]),
                "unrounded_token": int(float_tokens[k]),
                "int8_token": int(full_tokens[k]),
                "fixed4_token": int(fixed_tokens[k]),
                "adaptive_token": int(chosen[k]),
                "correction_rows": int(counts[k]),
                "seeded_correction_rows": int(seed_counts[k]),
                "head_bytes": int(adaptive_bytes[k]),
                "head_read_reduction_percent": float(100 * gain[k] / full_head_bytes),
                "full_model_weight_read_reduction_percent": float(
                    100 * gain[k] / total_read_baseline
                ),
                "top_score_gap": float(gaps[k] * 2**-24 * act_scale[k]),
            }
        )
    with (ROOT / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    h = hashlib.sha256()
    with MODEL.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    assert h.hexdigest() == MODEL.name.removeprefix(
        "sha256-"
    ), "Installed model file hash changed"
    capture = json.loads((ROOT / "capture.json").read_text())
    profile = json.loads((ROOT / "profile.json").read_text())["segments"]
    info = {
        "model": "qwen3.5:2b",
        "model_sha256": h.hexdigest(),
        "model_file_bytes": MODEL.stat().st_size,
        "format": "Q8_0",
        "width": width,
        "vocab": rows,
        "cases": len(x),
        "all_tensor_bytes": all_bytes,
        "active_text_weight_bytes": text_bytes,
        "head_weight_bytes": head.n_bytes,
        "head_share_active_weights_percent": 100 * head.n_bytes / text_bytes,
        "scale_min": min_scale,
        "scale_max": max_scale,
        "exact_integer_absolute_dot_bound": worst_abs_sum,
        "interval_checks": rows * len(x),
        "interval_violations": 0,
        "stream_audit_mismatches": 0,
        "adaptive_matches_int8_reference": int(np.sum(chosen == full_tokens)),
        "int8_reference_matches_native": int(np.sum(full_tokens == native_tokens)),
        "unrounded_reference_matches_native": int(
            np.sum(float_tokens == native_tokens)
        ),
        "fixed4_matches_int8_reference": int(np.sum(fixed_tokens == full_tokens)),
        "correction_rows_mean": float(counts.mean()),
        "correction_rows_min": int(counts.min()),
        "correction_rows_max": int(counts.max()),
        "head_read_reduction_percent_mean": float(100 * gain.mean() / full_head_bytes),
        "full_model_weight_read_reduction_percent_mean": float(
            100 * gain.mean() / total_read_baseline
        ),
        "ideal_weight_bandwidth_speedup": float(
            total_read_baseline / (total_read_baseline - gain.mean())
        ),
        "storage_reduction_bytes": 0,
        "native_decode_tokens_per_second": capture["decode_tokens_per_second"],
        "native_decode_ms_mean": capture["decode_ms_mean"],
        "instrumented_head_ms_mean": float(np.mean([p["head_ms"] for p in profile])),
        "instrumented_full_ms_mean": float(np.mean([p["total_ms"] for p in profile])),
        "elapsed_seconds": time.perf_counter() - start,
        "numeric_contract": "Q8_0 integer codes and exact stored FP16 scales retained; per-vector INT8 activations. Scale unit 2^-24. Exact integer sums below 2^53 computed with float64 BLAS. Native CUDA arithmetic is a distinct reference.",
        "traffic_scope": "Analytic packed split-plane weight bytes per batch-one text decode. Includes all active block tensors, final norm, tied head, and one input embedding row. Does not include KV/state traffic, caches, burst alignment, control, or activation traffic. No modified GPU kernel or measured adaptive whole-model speedup.",
        "timing_scope": "Native full decode timings are observed. Profile timings include synchronization and callbacks and alter graph execution; they are not kernel-only timings.",
    }
    (ROOT / "verification.json").write_text(json.dumps(info, indent=2))
    info["arbitrary_precision_scalar_dot_checks"] = scalar_checks
    (ROOT / "verification.json").write_text(json.dumps(info, indent=2))
    diag = {
        "weight_categories_bytes": categories,
        "saved_bytes_per_token_mean": float(gain.mean()),
        "adaptive_total_weight_bytes_mean": float(total_read_baseline - gain.mean()),
        "correction_rows_seeded_mean": float(seed_counts.mean()),
        "seeded_extra_saving_bytes_mean": float(
            (counts - seed_counts).mean() * correction_per_row
        ),
        "remaining_head_savings_upper_bound_bytes_mean": float(
            (counts.mean() - 1) * correction_per_row
        ),
        "saved_fraction_of_maximum_head_savings_percent": float(
            100 * gain.mean() / (rows * correction_per_row - correction_per_row)
        ),
        "unrounded_head_native_max_logit_error": float(
            np.max(np.abs(unrounded.T - native))
        ),
        "scaled_head_fraction_scenarios": [],
        "bandwidth_scenarios": [],
    }
    for fraction in (0.02, 0.05, 0.1, head.n_bytes / text_bytes, 0.5):
        saved = fraction * gain.mean() / full_head_bytes
        diag["scaled_head_fraction_scenarios"].append(
            {
                "head_fraction": fraction,
                "full_weight_read_reduction_percent": 100 * saved,
                "ideal_weight_only_speedup": 1 / (1 - saved),
            }
        )
    for bandwidth in (25, 50, 100, 300):
        diag["bandwidth_scenarios"].append(
            {
                "weight_bandwidth_GB_s": bandwidth,
                "baseline_weight_read_ms": total_read_baseline / (bandwidth * 1e6),
                "adaptive_weight_read_ms": float(
                    (total_read_baseline - gain.mean()) / (bandwidth * 1e6)
                ),
                "gross_saved_ms_and_max_added_overhead_before_break_even": float(
                    gain.mean() / (bandwidth * 1e6)
                ),
            }
        )
    diag["scope"] = (
        "Read-volume and bandwidth scenarios, not measured speed or power. Seeded ablation assumes a saved score table or a second pass; its extra reads and sort/control costs are not credited. All real trace cases are saved in results.csv."
    )
    (ROOT / "diagnostic.json").write_text(json.dumps(diag, indent=2))
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
