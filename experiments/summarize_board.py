"""Summarize saved board evidence. Run with Python 3; no FPGA connection is used."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from paths import RECORDS, RUNS
ROW_COLUMNS = ("raw_mode", "payload", "aligned", "encode_cycles", "decode_cycles")


def write_csv(out, name, rows):
    with (out / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    ordered = sorted(values)
    return {
        "min": ordered[0], "median": median(ordered),
        "p95_nearest_rank": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "max": ordered[-1], "mean": round(mean(ordered), 6),
    }


def summarize_frames(frame_rows, totals):
    count = len(frame_rows)
    assert count == totals["frames"]
    directory_size, remainder = divmod(totals["directory"], count)
    assert directory_size == 4 and not remainder
    original_size, remainder = divmod(totals["source_bytes"], count)
    assert original_size == 64 and not remainder
    groups = Counter(tuple(int(r[k]) for k in ROW_COLUMNS) for r in frame_rows)
    bands = []
    for (raw, payload, aligned, write, read), n in sorted(groups.items()):
        assert raw in (0, 1) and aligned == 4 * math.ceil(payload / 4)
        bands.append(dict(mode="ordinary" if raw else "packed", frames=n,
                          pct_of_frames=round(100*n/count, 6), payload_bytes=payload,
                          aligned_data_bytes=aligned, padding_bytes=aligned-payload,
                          table_bytes=directory_size, total_bytes=aligned+directory_size,
                          write_ticks=write, read_ticks=read))
    assert sum(b["frames"]*b["payload_bytes"] for b in bands) == totals["payload"]
    assert sum(b["frames"]*b["aligned_data_bytes"] for b in bands) == totals["aligned"]
    fallback = sum(b["frames"] for b in bands if b["mode"] == "ordinary")
    assert fallback == totals["raw_frames"]
    reported_total = totals["aligned"] + totals["directory"]
    summary = dict(frames=count, weights=count*32, original_bytes_per_frame=original_size,
                   packed_frames=count-fallback, fallback_frames=fallback,
                   packed_percent=round(100*(count-fallback)/count, 6),
                   fallback_percent=round(100*fallback/count, 6),
                   measured_original_bytes=totals["source_bytes"],
                   verified_payload_bytes=totals["payload"], aligned_data_bytes=totals["aligned"],
                   padding_bytes=totals["aligned"]-totals["payload"], table_bytes=totals["directory"],
                   total_board_bytes=reported_total,
                   saving_vs_original_percent=round(100*(1-reported_total/totals["source_bytes"]), 6))
    summary["per_frame"] = {key: stats([band[key] for band in bands for _ in range(band["frames"])])
                            for key in ("payload_bytes","aligned_data_bytes","total_bytes","write_ticks","read_ticks")}
    return summary, bands


def summarize_host(report):
    by_trial = defaultdict(dict)
    for t in report["trials"]:
        assert t["mode"] not in by_trial[t["trial"]]
        by_trial[t["trial"]][t["mode"]] = t
    rows = []
    for trial, pair in sorted(by_trial.items()):
        packed, ordinary = pair["packed"], pair["raw"]
        assert packed["returned_bytes"] == ordinary["returned_bytes"] == 4096
        to_ms = 1000
        pms, oms = packed["seconds"]*to_ms, ordinary["seconds"]*to_ms
        rows.append(dict(trial=trial, first_mode=next(iter(pair)), reads=64,
                         returned_bytes=packed["returned_bytes"], ordinary_ms=round(oms, 6),
                         packed_ms=round(pms, 6), packed_minus_ordinary_ms=round(pms-oms, 6),
                         paired_time_change_percent=round(100*(pms/oms-1), 6),
                         ordinary_core_ticks=ordinary["core_cycles"], packed_core_ticks=packed["core_cycles"]))
    delta = [r["packed_minus_ordinary_ms"] for r in rows]
    pm, om = (median(r[key] for r in rows) for key in ("packed_ms","ordinary_ms"))
    assert math.isclose(pm/1000,report["median_seconds"]["packed"])
    assert math.isclose(om/1000,report["median_seconds"]["raw"])
    summary = dict(scope=report["scope"], pairs=len(rows), paired_dataset="first 64 recorded model groups, repeated",
                   reads_per_batch=64, output_bytes_per_batch=4096, median_packed_ms=pm,
                   median_ordinary_ms=om, difference_of_mode_medians_ms=round(pm-om, 6),
                   median_paired_difference_ms=median(delta), mean_paired_difference_ms=round(mean(delta), 6),
                   paired_range_ms=[min(delta),max(delta)], pairs_packed_faster=sum(d<0 for d in delta),
                   pairs_ordinary_faster=sum(d>0 for d in delta),
                   median_paired_time_change_percent=median(r["paired_time_change_percent"] for r in rows))
    return summary, rows


def main(evidence, out):
    out.mkdir(parents=True, exist_ok=True)
    with (evidence / "board_frames.csv").open(newline="", encoding="utf-8") as f:
        frames = list(csv.DictReader(f))
    result = json.loads((evidence / "board_results.json").read_text())
    timing = json.loads((evidence / "host_timing.json").read_text())
    assert len(frames) == result["frames"] and result["mismatches"] == 0
    models, distribution = {}, []
    for cohort in ("model", "model_raw_control"):
        rows = [r for r in frames if r["kind"] == cohort]
        models[cohort], bands = summarize_frames(rows, result["groups"][cohort])
        distribution.extend({"cohort": cohort, **b} for b in bands)
    host, pairs = summarize_host(timing)
    summary = {
        "source_sha256": {f: hashlib.sha256((evidence/f).read_bytes()).hexdigest()
                          for f in ("board_frames.csv", "board_results.json", "host_timing.json")},
        "population": "Eight sampled groups of 32 weights from each of 187 Qwen weight matrices. The ordinary control is a paired repeat of those same inputs with base 241. These samples do not establish a model-wide packing rate.",
        "measurement": "The board checks compared physical RAM and descriptors with the software reference. Payload is bytes of chosen data before rounding. The RAM allocation rounds up to whole four-byte words. Add a separate four-byte address entry per group. Board cycles and interleaved host trial times were recorded.",
        "statistics": "Means, percentiles, percentages, frame totals and paired differences are derived from the original recorded evidence. Median is the sample median. P95 is nearest rank. Host differences are packed minus ordinary; a negative value means less elapsed time.",
        "cohorts": models, "host_reads": host,
    }
    write_csv(out, "frame_distribution.csv", distribution)
    write_csv(out, "host_pairs.csv", pairs)
    (out/"measured_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(f"Verified {len(frames)} recorded frames; summarized {len(distribution)} model/control bands and {len(pairs)} paired host timings.")


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records",type=Path,default=RECORDS/"board")
    parser.add_argument("--out",type=Path,default=RUNS/"analysis")
    args=parser.parse_args()
    main(args.records,args.out)
