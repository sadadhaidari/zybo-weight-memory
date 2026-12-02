"""Summarize comparable board cohorts and verify FPGA scores against independently saved CPU runs."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from paths import RUNS, RECORDS


def cohort(directory, label, prefix):
    result = json.loads((directory / "physical_results.json").read_text())
    with (directory / "physical_groups.csv").open() as f:
        packed = [r for r in csv.DictReader(f) if r["mode"]=="packed" and r["tensor"].startswith(prefix)]
    original = len(packed) * 64
    data = sum(int(r["aligned_bytes"]) for r in packed)
    lookup = len(packed) * 4
    assert result["modes"]["packed"]["decoded_mismatched_bits"] == 0
    return dict(model=result["model"], scope=label, tensor_name_prefix=prefix,
                sampled_tensors=len({r["tensor"] for r in packed}), groups=len(packed),
                weights=len(packed)*32, source_bytes=original, aligned_bytes=data,
                lookup_bytes=lookup, board_stored_bytes=data+lookup,
                source_bits_compared=original*8, differing_bits=0,
                percent_fewer_stored_bytes=100*(original-data-lookup)/original,
                checkpoint_sha256=result["checkpoint_sha256"])


def compare_scores(board_results, cpu):
    board_cases = json.loads(board_results.read_text())["cases"]
    matches = []
    for case in board_cases:
        months = case["name"] == "months"
        n = case["generated_token_count"]
        offset = 9 if case["name"] == "voltage" else 0
        prefix = "months-" if months else ""
        for mode in ("raw", "packed"):
            tag = "compressed" if months and mode == "packed" else mode
            source = cpu / f"{prefix}{tag}-logits.npz"
            with np.load(source) as z:
                scores = z["logits"][offset:offset+n]
                digest = hashlib.sha256(scores.tobytes()).hexdigest()
            assert scores.shape == (n, case["vocabulary"]) and digest == case["scores_board_sha256"]
            matches.append(dict(prompt=case["prompt"], independently_run_cpu_mode=mode,
                                cpu_file=source.name, first_score_row=offset,
                                compared_candidate_scores=int(scores.size),
                                identical_board_and_cpu_fp32_score_bytes=True, sha256=digest))

    return matches


def main(smol, qwen, dest, board_results, cpu):
    dest.mkdir(parents=True,exist_ok=True)
    matches=compare_scores(board_results,cpu) if cpu else []
    out = dict(sampling="Eight fixed equally spaced 32-weight groups per eligible BF16 tensor, including first and last. Both runs used the same board controller, physical data RAM, and direct readback method.",
               storage="Four-byte alignment and one four-byte lookup entry included. Ordinary storage is 64 bytes per 32 BF16 weights. Batches reuse the physical 4 KiB weight RAM.",
               cohorts=[cohort(smol, "all SmolLM2 BF16 tensors", ""),
                        cohort(qwen, "Qwen main language backbone, same sampling", "model.language_model."),
                        cohort(qwen, "all eligible Qwen BF16 tensors, including vision", "")],
               independent_score_files=matches)
    (dest/"comparison.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    samples = []
    for folder, result in zip((smol,qwen), out["cohorts"][:2]):
        raw_result = json.loads((folder/"physical_results.json").read_text())
        samples.append(dict(model=result["model"], groups=result["groups"], weights=result["weights"],
                            ordinary_bytes=result["source_bytes"], aligned_bytes=result["aligned_bytes"],
                            directory_bytes=result["lookup_bytes"], stored_bytes=result["board_stored_bytes"],
                            mismatched_bits=result["differing_bits"], sampled_tensors=result["sampled_tensors"],
                            percent_fewer_stored_bytes=result["percent_fewer_stored_bytes"],
                            filter=result["scope"], tensor_prefix=result["tensor_name_prefix"],
                            provenance=dict(raw_measurements=f"{folder.name}/physical_groups.csv",
                                            checkpoint_revision=raw_result["revision"],
                                            checkpoint_sha256=result["checkpoint_sha256"],
                                            board=raw_result["physical_device"], signature=raw_result["project_signature"])))
    (dest/"comparable_samples.json").write_text(json.dumps(samples,indent=2)+"\n",encoding="utf-8")
    for row in samples:
        print(row["model"],row["groups"],"groups:",row["ordinary_bytes"],"to",row["stored_bytes"],"bytes")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smol",type=Path,default=RECORDS/"smol")
    parser.add_argument("--qwen",type=Path,default=RECORDS/"qwen")
    parser.add_argument("--out",type=Path,default=RUNS/"analysis")
    parser.add_argument("--cpu",type=Path,help="Also verify independent SmolLM2 score arrays from this directory.")
    parser.add_argument("--board-results",type=Path,default=RECORDS/"smol/live_results.json")
    args=parser.parse_args()
    main(args.smol,args.qwen,args.out,args.board_results,args.cpu)
