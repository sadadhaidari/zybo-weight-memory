"""Independent row-at-a-time replay: no score arrays, sorting or midpoints.

Uses the one-sided bound base + 15 * sum(scale * positive_input_sum).
Compares exact token IDs and read counts to the main implementation.
"""

from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent


def unpack(a, signed=False):
    # Independent decoder rather than importing the selector's helper.
    values = np.column_stack((a % 16, a // 16)).reshape(-1).astype(np.int64)
    if signed:
        values[values >= 8] -= 16
    return values


def main():
    fixture = np.load(ROOT / "head_fixture.npz", allow_pickle=False)
    highs = unpack(fixture["base"], True).reshape(-1, 4, 32)
    payload = fixture["corrections"].reshape(-1, 64)
    scales = fixture["scales"].astype(np.int64)
    with (ROOT / "token_head_results.csv").open() as stream:
        expected = [
            r for r in csv.DictReader(stream) if r["method"] == "stream-certificate"
        ]
    for i, x in enumerate(fixture["inputs"]):
        x = x.astype(np.int64).reshape(4, 32)
        positive = np.maximum(x, 0).sum(axis=-1)
        best = None
        winner = None
        reads = 0
        for row in range(len(highs)):
            base = int(16 * np.dot((highs[row] * x).sum(axis=-1), scales[row]))
            upper = base + 15 * int(np.dot(positive, scales[row]))
            if best is not None and upper <= best:
                continue
            low = unpack(payload[row]).reshape(4, 32)
            score = base + int(np.dot((low * x).sum(axis=-1), scales[row]))
            reads += 1
            if best is None or score > best:
                best, winner = score, row
        assert winner == int(expected[i]["reference_token"])
        assert reads == int(expected[i]["correction_reads"])
        if (i + 1) % 16 == 0:
            print("Direct streaming audit", i + 1, flush=True)
    # Width bound also covers the 256-wide unit tests and doubled endpoints.
    max_intermediate = 256 * 128 * 65535 * (32 * 8 + 30)
    assert max_intermediate < 2**63
    result = {
        "cases": len(expected),
        "token_id_mismatches": 0,
        "read_count_mismatches": 0,
        "score_table_used": False,
        "sorted_candidates_used": False,
        "proof_bound": "base + 15 * sum(scale * positive_input_sum)",
        "conservative_abs_intermediate_bound_width_256": max_intermediate,
        "int64_overflow_excluded_for_tested_widths": True,
    }
    (ROOT / "direct_stream_verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
