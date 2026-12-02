"""Exact residual-sum intervals and fair 64-byte transfer experiments.

New research prototype; independent of the preserved original experiment.
No pretrained-model or hardware performance claim is made by this script.
"""

from pathlib import Path
import csv
import itertools
import json
import numpy as np

OUT = Path(__file__).resolve().parent


def interval(x, total, maximum=15):
    """Tight dot-product interval given 0<=r_i<=maximum and sum(r)=total.

    x has shape [..., K]; total broadcasts over x's leading dimensions.
    All integer totals and bounds are exact before floating-point scaling.
    Extremizers fill the smallest/largest x entries first.
    """
    a = np.sort(x, axis=-1)
    k = a.shape[-1]
    total = np.asarray(total, dtype=np.int64)
    assert np.all((total >= 0) & (total <= maximum * k))
    n, rem = total // maximum, total % maximum
    shape = np.broadcast_shapes(a.shape[:-1], total.shape)
    a = np.broadcast_to(a, shape + (k,))
    n = np.broadcast_to(n, shape)
    rem = np.broadcast_to(rem, shape)

    def extreme(values):
        prefix = np.concatenate(
            [np.zeros(shape + (1,)), np.cumsum(values, axis=-1)], axis=-1
        )
        full = np.take_along_axis(prefix, n[..., None], axis=-1)[..., 0]
        last = np.take_along_axis(values, np.minimum(n, k - 1)[..., None], axis=-1)[
            ..., 0
        ]
        return maximum * full + rem * last

    return extreme(a), extreme(a[..., ::-1])


def choose(gb, target, group_first=False):
    blocks = gb.reshape(-1, 4).sum(axis=-1)
    priority = gb.reshape(-1, 4).max(axis=-1) if group_first else blocks
    order = np.argsort(-priority, kind="stable")
    remain = np.concatenate([[blocks.sum()], blocks.sum() - np.cumsum(blocks[order])])
    n = int(np.flatnonzero(remain <= target + 1e-11)[0])
    mask = np.zeros(len(blocks), dtype=bool)
    mask[order[:n]] = True
    return np.repeat(mask, 4)


def verify():
    checks = 0
    # Exhaustive small instances: extrema must equal exhaustive feasible vectors.
    residuals = np.array(list(itertools.product(range(4), repeat=4)))
    for x in itertools.product(range(-2, 3), repeat=4):
        values = residuals @ np.array(x)
        for total in range(13):
            candidates = values[residuals.sum(axis=1) == total]
            lo, hi = interval(np.array(x), total, 3)
            assert lo == candidates.min() and hi == candidates.max()
            checks += len(candidates)
    rng = np.random.default_rng(91827)
    x = rng.integers(-128, 128, (100000, 16), dtype=np.int64)
    r = rng.integers(0, 16, x.shape, dtype=np.int64)
    sums = r.sum(axis=-1)
    packed = sums.astype(np.uint8)
    assert np.array_equal(packed.astype(np.int64), sums)
    lo, hi = interval(x, packed)
    actual = (x * r).sum(axis=-1)
    assert np.all((actual >= lo) & (actual <= hi))
    for c in [-128, -1, 0, 1, 127]:
        lo, hi = interval(np.full((241, 16), c), np.arange(241))
        assert np.array_equal(lo, c * np.arange(241)) and np.array_equal(lo, hi)
    # Endpoints, signed nibbles, and full correction reconstruction.
    q = np.arange(-128, 128, dtype=np.int16)
    assert np.array_equal(16 * (q >> 4) + (q & 15), q)
    return {
        "exhaustive_feasible_cases": checks,
        "random_integer_cases": len(x),
        "constant_input_cases": 5 * 241,
        "violations": 0,
        "integer_interval_extrema_exact": True,
    }


def data(seed, profile):
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.06, (32, 64, 32))
    scales = (
        (np.maximum(np.max(np.abs(w), axis=-1), 1e-12) / 127)
        .astype(np.float32)
        .astype(np.float64)
    )
    q = np.rint(w / scales[..., None]).clip(-127, 127).astype(np.int16)
    gs = rng.lognormal(0, 0.75, 64)
    x = rng.normal(size=(256, 64, 32)) * gs[None, :, None]
    mask = rng.random(x.shape) < 0.012
    x += mask * rng.normal(0, 9, x.shape)
    if profile == "shared-offset":
        # Explicit favorable stress case, not a trained-model activation trace.
        common = rng.normal(0, 4, (256, 64, 2, 1))
        x = x.reshape(256, 64, 2, 16) * 0.25 + common
        x = x.reshape(256, 64, 32)
    return q, scales, x


def run():
    checks = verify()
    records = []
    for seed in range(6005, 6010):
        for profile in ["original", "shared-offset"]:
            q, scales, inputs = data(seed, profile)
            low = (q & 15).astype(np.int64)
            sums = low.reshape(32, 64, 2, 16).sum(axis=-1).astype(np.uint8)
            for tau in [0.05, 0.10, 0.20, 0.30, 0.50]:
                stats = {
                    p: [] for p in ["old-block", "cofetch-group", "midpoint", "sum16"]
                }
                for x in inputs:
                    l1 = np.abs(x).sum(axis=-1)
                    original = scales * low.max(axis=-1) * l1
                    target = tau * original.sum(axis=-1)
                    midpoint = scales * 7.5 * x.sum(axis=-1)
                    mid_bound = scales * 7.5 * l1
                    lo, hi = interval(x.reshape(1, 64, 2, 16), sums)
                    center = scales * ((lo + hi) / 2).sum(axis=-1)
                    radius = scales * ((hi - lo) / 2).sum(axis=-1)
                    actual = scales * (low * x).sum(axis=-1)
                    for row in range(32):
                        for name in stats:
                            if name in ["old-block", "cofetch-group"]:
                                gb, estimate, meta = original[row], np.zeros(64), 128
                            elif name == "midpoint":
                                gb, estimate, meta = mid_bound[row], midpoint[row], 0
                            else:
                                gb, estimate, meta = radius[row], center[row], 128
                            fetched = choose(gb, target[row], name == "cofetch-group")
                            bound = gb[~fetched].sum()
                            error = abs(
                                (actual[row, ~fetched] - estimate[~fetched]).sum()
                            )
                            assert bound <= target[row] + 1e-8
                            assert error <= bound + 1e-8
                            cb = fetched.sum() // 4 * 64
                            # All formats share 4-bit base and 64 FP32 scales.
                            stats[name].append(
                                (cb, 1024 + 256 + meta + cb, error, bound)
                            )
                for name, values in stats.items():
                    a = np.array(values)
                    records.append(
                        dict(
                            seed=seed,
                            profile=profile,
                            tau=tau,
                            method=name,
                            correction_bytes=float(a[:, 0].mean()),
                            total_weight_bytes=float(a[:, 1].mean()),
                            mean_abs_error=float(a[:, 2].mean()),
                            mean_bound=float(a[:, 3].mean()),
                            cases=len(a),
                            violations=0,
                        )
                    )
            print("Completed", seed, profile, flush=True)
    with (OUT / "sum_certificate_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    checks["dot_product_checks"] = sum(r["cases"] for r in records)
    checks["profiles"] = [
        "original generated inputs",
        "favorable shared-offset stress inputs",
    ]
    checks["comparison"] = (
        "Same absolute error tolerance for all four methods per output."
    )
    checks["scale_bytes_per_row"] = 256
    checks["input_output_bus_overhead_charged"] = False
    checks["trained_model_measured"] = False
    checks["hardware_measured"] = False
    (OUT / "sum_certificate_verification.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))
    for profile in ["original", "shared-offset"]:
        for tau in [0.05, 0.1, 0.2, 0.3, 0.5]:
            print(
                profile,
                tau,
                {
                    name: round(
                        np.mean(
                            [
                                r["total_weight_bytes"]
                                for r in records
                                if r["profile"] == profile
                                and r["tau"] == tau
                                and r["method"] == name
                            ]
                        ),
                        2,
                    )
                    for name in stats
                },
            )


if __name__ == "__main__":
    run()
