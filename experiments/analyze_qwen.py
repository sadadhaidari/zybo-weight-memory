"""Regenerate the compact slides data and individual-workload CSV from the recorded rows."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

from paths import RECORDS, RUNS
LABELS={
    "queue":("Queue order","Incorrect. Both began with Ada. The remaining queue was Dara, then Eli."),
    "code":("Python loop trace","Incomplete in 20 decisions. Both began an explanation. The expected output was 6 [4, 5, 4, 6]."),
    "long_ledger":("Shipment ledger","Correct. Both returned Cedar Harbor before their first end-of-text token; 39 intervening crate entries."),
    "color_lookup":("Updated color record","Correct. Both returned AMBER as the first word under the predeclared scoring rule."),
    "color_lookup_repeat":("Updated color record, repeat","Correct. Both returned AMBER; reversed execution order."),
}
def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    cases=[]
    for suite in ("measurements","lookup"):
        for f in sorted((root/suite).glob("[0-9][0-9]-*.json")):
            rec=json.loads(f.read_text(encoding="utf-8"))
            rec["is_repeat"]=rec["name"].endswith("_repeat")
            tag,assessment=LABELS[rec["name"]]
            rec["workload"]=tag
            rec["answer_assessment"]=assessment
            all_rows=rec["rows"]
            assert len(all_rows)==rec["embedding_rows"]==rec["input_tokens"]+rec["generated_token_count"]-1
            assert rec["compared_scores"]==rec["generated_token_count"]*rec["vocabulary"]
            assert sum(r["raw_bytes"] for r in all_rows)==rec["ordinary_bytes"]==4096*len(all_rows)
            assert sum(r["byte_mismatches"] for r in all_rows)==rec["byte_mismatches"]==0
            assert rec["embedding_source_sha256"]==rec["embedding_board_sha256"]
            assert rec["scores_ref_sha256"]==rec["scores_board_sha256"]
            assert rec["reference_token_ids"]==rec["board_token_ids"]
            assert rec["control_first_prediction_scores_changed"]==rec["vocabulary"]
            cases.append(rec)
    assert [r["name"] for r in cases]==list(LABELS)
    distinct=[r for r in cases if not r["is_repeat"]]
    sums={k:sum(r[k] for r in distinct) for k in (
        "input_tokens","generated_token_count","generated_tokens_equal","compared_scores","exact_scores",
        "embedding_rows","weight_groups","bytes_returned","byte_mismatches","ordinary_bytes",
        "aligned_payload_bytes","descriptor_bytes","total_stored_bytes")}
    ds=[v for r in distinct for v in r["rows"]]
    sums.update(distinct_token_ids=len(set(v["token_id"] for v in ds)),
                maximum_absolute_score_error=max(r["maximum_absolute_score_error"] for r in distinct),
                stored_bytes_saved=sums["ordinary_bytes"]-sums["total_stored_bytes"],
                percent_fewer_stored_bytes=100*(1-sums["total_stored_bytes"]/sums["ordinary_bytes"]),
                pooled_row_roundtrip_median_ms=float(np.median([v["write_read_ms"] for v in ds])),
                pooled_row_roundtrip_p95_ms=float(np.percentile([v["write_read_ms"] for v in ds],95)))
    compact=[{k:v for k,v in r.items() if k not in ("rows","prompt","input_token_ids","board_token_ids","reference_token_ids")} for r in cases]
    report=dict(distinct_workloads=sums,workloads=compact,
        hardware_control=json.loads((root/"hardware_control/paired_row_summary.json").read_text()))
    (out/"board-stress-summary.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    cols=["workload","is_repeat","input_tokens","generated_token_count","generated_tokens_equal","compared_scores",
          "exact_scores","maximum_absolute_score_error","control_first_prediction_scores_changed","embedding_rows",
          "weight_groups","bytes_returned","byte_mismatches","ordinary_bytes","aligned_payload_bytes","descriptor_bytes",
          "total_stored_bytes","percent_fewer_stored_bytes","row_roundtrip_median_ms","row_roundtrip_p95_ms",
          "ordinary_first_prediction_ms","board_first_prediction_ms","ordinary_total_ms","board_total_ms",
          "scores_ref_sha256","scores_board_sha256","answer_assessment"]
    with (out/"workloads.csv").open("w",encoding="utf-8",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=cols,extrasaction="ignore")
        w.writeheader();w.writerows(compact)
    print(json.dumps(sums,indent=2))
if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records",type=Path,default=RECORDS)
    parser.add_argument("--out",type=Path,default=RUNS/"analysis")
    args=parser.parse_args()
    main(args.records,args.out)
