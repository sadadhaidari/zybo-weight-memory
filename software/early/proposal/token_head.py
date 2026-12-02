"""Integer-exact next-token selection with demand-loaded correction rows.

The reference is a specified INT8 output head with uint16 group scales and
INT8 inputs. This is NOT a claim of equality to the original floating model.
Only the payload reader can access correction bits during token selection.
"""

from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent


def nibble_pack(values):
    v = np.asarray(values, dtype=np.int16).reshape(-1) & 15
    return (v[::2] | (v[1::2] << 4)).astype(np.uint8)


def nibble_unpack(packed, signed=False):
    a = np.asarray(packed, dtype=np.uint8).reshape(-1)
    out = np.empty(a.size * 2, dtype=np.int64)
    out[::2] = a & 15
    out[1::2] = a >> 4
    if signed:
        out = np.where(out >= 8, out - 16, out)
    return out


def sum_interval_integer(x, sums):
    """Exact extrema of a 16-term dot product with 4-bit residuals."""
    a = np.sort(x.reshape(-1, 16), axis=-1).astype(np.int64)
    n, rem = sums.astype(np.int64) // 15, sums.astype(np.int64) % 15
    indices = np.arange(a.shape[0])[None, :]

    def extreme(v):
        prefix = np.pad(np.cumsum(v, axis=-1), ((0, 0), (1, 0)))
        return 15 * prefix[indices, n] + rem * v[indices, np.minimum(n, 15)]

    return extreme(a), extreme(a[:, ::-1])


class Payload:
    def __init__(self, packed, width):
        self._packed = packed.reshape(-1, width // 2)
        self.width = width
        self.reads = set()

    def read(self, row):
        assert row not in self.reads
        self.reads.add(row)
        return nibble_unpack(self._packed[row])


def select(base, scales, packed_corrections, x, sums=None, streaming=False):
    """No reference logits or unrequested payload participate in decisions.

    A complete correction row is 64 bytes for the measured 128-wide head.
    General widths must be multiples of 128; costs round complete rows up.
    """
    rows, width = base.shape
    assert width % 128 == 0
    x = x.astype(np.int64)
    scales = scales.astype(np.int64)
    xb = x.reshape(-1, 32)
    # base stores the signed high nibble, not an approximate reference output.
    base_score = (16 * (base.reshape(rows, -1, 32) * xb).sum(axis=-1) * scales).sum(
        axis=-1
    )
    if sums is None:
        center2 = 15 * (xb.sum(axis=-1) * scales).sum(axis=-1)
        radius2 = 15 * (np.abs(xb).sum(axis=-1) * scales).sum(axis=-1)
        lower2 = 2 * base_score + center2 - radius2
        upper2 = 2 * base_score + center2 + radius2
    else:
        low, high = sum_interval_integer(x, sums)
        repeated = np.repeat(scales, 2, axis=-1)
        lower2 = 2 * (base_score + (low * repeated).sum(axis=-1))
        upper2 = 2 * (base_score + (high * repeated).sum(axis=-1))
    reader = Payload(packed_corrections, width)

    def refine(row):
        residual = reader.read(row).reshape(-1, 32)
        return int(
            2 * (base_score[row] + ((residual * xb).sum(axis=-1) * scales[row]).sum())
        )

    candidate = 0 if streaming else int(np.argmax(lower2 + upper2))
    best, best_score = candidate, refine(candidate)
    # Descending upper limits permit one pass. Equal scores use smallest ID.
    order = range(rows) if streaming else np.lexsort((np.arange(rows), -upper2))
    for row in order:
        row = int(row)
        if upper2[row] < best_score:
            if streaming:
                continue
            break
        if row in reader.reads or (upper2[row] == best_score and row > best):
            continue
        score = refine(row)
        if score > best_score or (score == best_score and row < best):
            best, best_score = row, score
    unread = np.ones(rows, dtype=bool)
    unread[list(reader.reads)] = False
    assert np.all(upper2[unread] <= best_score)
    assert np.all(np.flatnonzero(unread & (upper2 == best_score)) > best)
    # A score is doubled to represent midpoint halves without rounding.
    return best, len(reader.reads), int(best_score), lower2, upper2


def unit_tests():
    q = np.arange(-128, 128, dtype=np.int16)
    assert np.array_equal(nibble_unpack(nibble_pack(q >> 4), True), q >> 4)
    assert np.array_equal(nibble_unpack(nibble_pack(q & 15)), q & 15)
    rng = np.random.default_rng(721)
    checks = 0
    for width in [128, 256]:
        for _ in range(100):
            q = rng.integers(-128, 128, (11, width), dtype=np.int16)
            scales = rng.integers(1, 65536, (11, width // 32), dtype=np.int64)
            x = rng.integers(-128, 128, width, dtype=np.int64)
            if _ % 10 == 0:
                q[0] = q[1]
                scales[0] = scales[1]
            if _ == 0:
                x[:] = 0
            true = (
                ((q.reshape(11, -1, 32) * x.reshape(-1, 32)).sum(axis=-1)) * scales
            ).sum(axis=-1)
            sums = (q & 15).reshape(11, -1, 16).sum(axis=-1).astype(np.uint8)
            for summary in [None, sums]:
                for streaming in [False, True]:
                    chosen, reads, score, lo, hi = select(
                        q >> 4, scales, nibble_pack(q & 15), x, summary, streaming
                    )
                    assert chosen == int(np.argmax(true)) and score == 2 * true[chosen]
                    assert np.all((lo <= 2 * true) & (2 * true <= hi))
                    checks += 1
    return checks


def evaluate():
    checks = unit_tests()
    data = np.load(ROOT / "head_fixture.npz", allow_pickle=False)
    base = nibble_unpack(data["base"], True).reshape(-1, 128)
    scales, packed, inputs = data["scales"], data["corrections"], data["inputs"]
    rows = base.shape[0]
    low = nibble_unpack(packed).reshape(rows, 128)
    q = 16 * base + low
    sums = data["sums"]
    full_bytes = q.size + scales.nbytes
    results = []
    for i, x in enumerate(inputs):
        ref = ((q.reshape(rows, 4, 32) * x.reshape(4, 32)).sum(axis=-1) * scales).sum(
            axis=-1
        )
        reference = int(np.argmax(ref))
        midpoint2 = (
            ((32 * base.reshape(rows, 4, 32) + 15) * x.reshape(4, 32)).sum(axis=-1)
            * scales
        ).sum(axis=-1)
        static = int(np.argmax(midpoint2))
        for method, summary in [
            ("midpoint-certificate", None),
            ("sum-certificate", sums),
            ("stream-certificate", None),
        ]:
            chosen, reads, score, lo, hi = select(
                base, scales, packed, x, summary, method == "stream-certificate"
            )
            assert chosen == reference
            assert np.all((lo <= 2 * ref) & (2 * ref <= hi))
            total = (
                data["base"].nbytes
                + scales.nbytes
                + reads * 64
                + (sums.nbytes if summary is not None else 0)
            )
            results.append(
                dict(
                    case=i,
                    method=method,
                    rows=rows,
                    correction_reads=reads,
                    correction_bytes=reads * 64,
                    total_head_bytes=total,
                    full_head_bytes=full_bytes,
                    reference_token=reference,
                    chosen_token=chosen,
                    static_midpoint_token=static,
                    floating_token=int(data["floating_tokens"][i]),
                    match=chosen == reference,
                    static_match=static == reference,
                )
            )
        if (i + 1) % 16 == 0:
            print("Head cases", i + 1, flush=True)
    with (ROOT / "token_head_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    summary = {
        "cases": len(inputs),
        "unit_tests": checks,
        "vocab": rows,
        "width": 128,
        "interval_checks": len(inputs) * rows * 3,
        "interval_violations": 0,
        "reference": "INT8 input, INT8 weight, uint16 scale, INT64 accumulator output head",
        "full_head_bytes": full_bytes,
        "fixed_midpoint_token_matches": sum(r["static_match"] for r in results[::3]),
        "reference_vs_float_matches": sum(
            r["reference_token"] == r["floating_token"] for r in results[::3]
        ),
        "traffic_is_modeled": True,
        "hardware_measured": False,
        "methods": {},
    }
    for method in ["midpoint-certificate", "sum-certificate", "stream-certificate"]:
        rs = [r for r in results if r["method"] == method]
        total = float(np.mean([r["total_head_bytes"] for r in rs]))
        summary["methods"][method] = {
            "matches": sum(r["match"] for r in rs),
            "mean_correction_reads": float(
                np.mean([r["correction_reads"] for r in rs])
            ),
            "max_correction_reads": max(r["correction_reads"] for r in rs),
            "mean_head_bytes": total,
            "head_byte_reduction_percent": 100 * (1 - total / full_bytes),
        }
    (ROOT / "token_head_verification.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    evaluate()
