#!/usr/bin/env python3
"""Reproducible microbenchmark for error-bounded, 64-byte-block-aware precision fetching.

This is a controller/representation validation experiment, not an LLM trace result.
Weights are quantized per 32-weight group to signed INT8.  The INT8 code is split into:
  * signed high nibble (base, 4 bits/weight), and
  * low nibble (correction, 4 bits/weight).
Fetching a correction reconstructs the INT8 code exactly for that group.

The controller stores one residual-max metadata value per group. For input x_g and
omitted correction r_g, |x_g^T r_g| <= ||x_g||_1 * ||r_g||_inf.  Summing group
bounds gives a conservative output-error certificate without fetching corrections.
Correction groups are packed four per 64-byte physical memory block.
"""

from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np

SEED = 6005
N_IN = 2048
N_OUT = 32
N_SAMPLES = 256
GROUP = 32
GROUPS = N_IN // GROUP
CORRECTION_BYTES_PER_GROUP = GROUP * 4 // 8  # 16 B
BLOCK_BYTES = 64
GROUPS_PER_BLOCK = BLOCK_BYTES // CORRECTION_BYTES_PER_GROUP  # 4
N_BLOCKS = GROUPS // GROUPS_PER_BLOCK
BASE_BYTES_PER_ROW = N_IN * 4 // 8  # high nibble
METADATA_BYTES_PER_GROUP = 2  # modeled compact fixed-point rmax
METADATA_BYTES_PER_ROW = GROUPS * METADATA_BYTES_PER_GROUP
FULL_CORRECTION_BYTES_PER_ROW = N_BLOCKS * BLOCK_BYTES


@dataclass
class PackedRow:
    scale: np.ndarray  # [groups]
    base_w: np.ndarray  # [n_in], dequantized base
    corr_w: np.ndarray  # [n_in], dequantized low-nibble correction
    ref_w: np.ndarray  # [n_in], dequantized INT8 reference
    rmax: np.ndarray  # [groups]


def pack_row(w: np.ndarray) -> PackedRow:
    wg = w.reshape(GROUPS, GROUP)
    maxabs = np.maximum(np.max(np.abs(wg), axis=1), 1e-12)
    scale = maxabs / 127.0
    q8 = np.rint(wg / scale[:, None]).clip(-127, 127).astype(np.int16)

    # Exact signed-int8 nibble split: q8 = (signed_high << 4) + low_unsigned.
    high = np.right_shift(q8, 4).astype(np.int16)  # arithmetic shift
    low = np.bitwise_and(q8, 0xF).astype(np.int16)
    q_base = np.left_shift(high, 4)
    assert np.array_equal(q_base + low, q8)

    base = q_base * scale[:, None]
    corr = low * scale[:, None]
    ref = q8 * scale[:, None]
    rmax = np.max(np.abs(corr), axis=1)
    return PackedRow(scale, base.reshape(-1), corr.reshape(-1), ref.reshape(-1), rmax)


def block_bounds(group_bounds: np.ndarray) -> np.ndarray:
    return group_bounds.reshape(N_BLOCKS, GROUPS_PER_BLOCK).sum(axis=1)


def choose_blocks(group_bounds: np.ndarray, tau: float, policy: str) -> np.ndarray:
    """Return bool mask of fetched physical correction blocks.

    tau is the remaining-bound target as a fraction of the no-correction bound.
    block-aware ranks physical blocks by aggregate certified bound reduction.
    group-naive selects individual logical groups by bound reduction per 16-B
    payload, then pays for every 64-B physical block those groups touch.
    """
    bblocks = block_bounds(group_bounds)
    total = float(np.sum(bblocks))
    target = tau * total
    fetched = np.zeros(N_BLOCKS, dtype=bool)
    remaining = total
    if total <= 0:
        return fetched

    if policy == "block-aware":
        while remaining > target + 1e-15:
            candidates = np.flatnonzero(~fetched)
            if len(candidates) == 0:
                break
            scores = bblocks[candidates] / BLOCK_BYTES
            chosen = candidates[int(np.argmax(scores))]
            fetched[chosen] = True
            remaining -= float(bblocks[chosen])
        return fetched

    if policy == "group-naive":
        # Logical baseline: select individual 16-B correction groups by their
        # apparent benefit/byte, *without* accounting for 64-B transaction
        # co-fetching.  Only after the logical selection is complete do we map
        # touched groups to the physical blocks the memory system must read.
        order = np.argsort(-group_bounds)
        logical_remaining = total
        selected_groups = np.zeros(GROUPS, dtype=bool)
        for g in order:
            if logical_remaining <= target + 1e-15:
                break
            selected_groups[g] = True
            logical_remaining -= float(group_bounds[g])
        touched = np.flatnonzero(selected_groups) // GROUPS_PER_BLOCK
        fetched[np.unique(touched)] = True
        return fetched

    raise ValueError(policy)


def output_with_blocks(row: PackedRow, x: np.ndarray, fetched: np.ndarray) -> float:
    use_group = np.repeat(fetched, GROUPS_PER_BLOCK)
    mask = np.repeat(use_group, GROUP)
    return float(np.dot(x, row.base_w + row.corr_w * mask))


def certified_remaining_bound(group_bounds: np.ndarray, fetched: np.ndarray) -> float:
    use_group = np.repeat(fetched, GROUPS_PER_BLOCK)
    return float(np.sum(group_bounds[~use_group]))


def main() -> None:
    rng = np.random.default_rng(SEED)

    # Synthetic architecture microbenchmark.  We deliberately add channel/group
    # scale variation and rare activation outliers so runtime importance differs
    # across groups, as it does in activation-sensitive quantization workloads.
    W = rng.normal(0.0, 0.06, size=(N_OUT, N_IN)).astype(np.float64)
    packed = [pack_row(W[r]) for r in range(N_OUT)]

    group_scales = rng.lognormal(mean=0.0, sigma=0.75, size=GROUPS)
    X = rng.normal(0.0, 1.0, size=(N_SAMPLES, GROUPS, GROUP))
    X *= group_scales[None, :, None]
    outlier_mask = rng.random(size=X.shape) < 0.012
    X += outlier_mask * rng.normal(0.0, 9.0, size=X.shape)
    X = X.reshape(N_SAMPLES, N_IN).astype(np.float64)

    taus = [0.70, 0.50, 0.30, 0.20, 0.10]
    policies = ["block-aware", "group-naive"]
    rows = []
    violations = 0
    total_cases = 0

    # Baseline errors for context.
    base_abs_err = []
    base_rel_err = []
    for x in X:
        for row in packed:
            y_ref = float(np.dot(x, row.ref_w))
            y_base = float(np.dot(x, row.base_w))
            e = abs(y_base - y_ref)
            base_abs_err.append(e)
            base_rel_err.append(e / (abs(y_ref) + 1e-9))

    for tau in taus:
        for policy in policies:
            corr_bytes = []
            total_bytes = []
            actual_errors = []
            relative_errors = []
            bound_ratios = []
            fetched_blocks = []
            for x in X:
                xg = x.reshape(GROUPS, GROUP)
                l1 = np.sum(np.abs(xg), axis=1)
                for row in packed:
                    gb = l1 * row.rmax
                    fetched = choose_blocks(gb, tau, policy)
                    y_ref = float(np.dot(x, row.ref_w))
                    y_hat = output_with_blocks(row, x, fetched)
                    err = abs(y_hat - y_ref)
                    bound = certified_remaining_bound(gb, fetched)
                    total_cases += 1
                    if err > bound + 1e-9 * max(1.0, abs(y_ref)):
                        violations += 1
                    actual_errors.append(err)
                    relative_errors.append(err / (abs(y_ref) + 1e-9))
                    bound_ratios.append(err / (bound + 1e-15) if bound > 0 else 0.0)
                    nb = int(np.sum(fetched))
                    fetched_blocks.append(nb)
                    cb = nb * BLOCK_BYTES
                    corr_bytes.append(cb)
                    total_bytes.append(BASE_BYTES_PER_ROW + METADATA_BYTES_PER_ROW + cb)

            rows.append(
                {
                    "tau": tau,
                    "policy": policy,
                    "mean_blocks": float(np.mean(fetched_blocks)),
                    "mean_correction_bytes": float(np.mean(corr_bytes)),
                    "mean_total_weight_bytes": float(np.mean(total_bytes)),
                    "correction_fraction_of_full": float(
                        np.mean(corr_bytes) / FULL_CORRECTION_BYTES_PER_ROW
                    ),
                    "mean_abs_error": float(np.mean(actual_errors)),
                    "median_rel_error": float(np.median(relative_errors)),
                    "p95_rel_error": float(np.quantile(relative_errors, 0.95)),
                    "max_error_over_bound": float(np.max(bound_ratios)),
                }
            )

    outdir = Path(__file__).resolve().parent
    csv_path = outdir / "adaptive_precision_results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("=== Architecture microbenchmark ===")
    print(
        f"seed={SEED}, rows={N_OUT}, inputs={N_SAMPLES}, dot-products={N_OUT*N_SAMPLES}"
    )
    print(
        f"n_in={N_IN}, groups={GROUPS} x {GROUP}, correction blocks={N_BLOCKS} x {BLOCK_BYTES} B"
    )
    print(
        f"base={BASE_BYTES_PER_ROW} B/row, metadata={METADATA_BYTES_PER_ROW} B/row, full correction={FULL_CORRECTION_BYTES_PER_ROW} B/row"
    )
    print(
        f"base-only median relative error={np.median(base_rel_err):.5f}; p95={np.quantile(base_rel_err,0.95):.5f}"
    )
    print(f"certificate violations={violations}/{total_cases}")
    print()
    header = f"{'tau':>5} {'policy':>13} {'blocks':>8} {'corr B':>9} {'total B':>9} {'corr/full':>10} {'med rel':>10} {'p95 rel':>10} {'max e/b':>10}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['tau']:5.2f} {r['policy']:>13} {r['mean_blocks']:8.3f} {r['mean_correction_bytes']:9.1f} {r['mean_total_weight_bytes']:9.1f} {r['correction_fraction_of_full']:10.3f} {r['median_rel_error']:10.5f} {r['p95_rel_error']:10.5f} {r['max_error_over_bound']:10.5f}"
        )

    print("\nBlock-aware savings vs group-naive at equal tau:")
    for tau in taus:
        a = next(r for r in rows if r["tau"] == tau and r["policy"] == "block-aware")
        n = next(r for r in rows if r["tau"] == tau and r["policy"] == "group-naive")
        save_corr = (
            1 - a["mean_correction_bytes"] / n["mean_correction_bytes"]
            if n["mean_correction_bytes"]
            else 0
        )
        save_total = 1 - a["mean_total_weight_bytes"] / n["mean_total_weight_bytes"]
        print(
            f"tau={tau:.2f}: correction traffic {save_corr*100:.1f}% lower; total modeled weight+metadata traffic {save_total*100:.1f}% lower"
        )

    print(f"\nWrote {csv_path}")


if __name__ == "__main__":
    main()
