"""Recalculate the project results from the saved measurements without a board or model download."""
import hashlib
import json
import subprocess
import sys

from paths import HERE, RECORDS, RUNS
import analyze_qwen
import compare_models
import summarize_board


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    out=RUNS/"analysis"
    analyze_qwen.main(RECORDS,out)
    summarize_board.main(RECORDS/"board",out)
    compare_models.main(RECORDS/"smol",RECORDS/"qwen",out,None,None)
    subprocess.run([sys.executable,str(HERE/"transcripts.py")],check=True)

    board=read(RECORDS/"board/board_results.json")
    assert board["packed_capacity_frames"]*32==2720 and board["raw_capacity_frames"]*32==2048
    slot=read(RECORDS/"board/board-trace.json")
    raw=bytes.fromhex(slot["raw"])
    packed=bytes.fromhex(slot["payload"])
    assert slot["slot"]==64 and len(raw)==64 and len(packed)==48
    assert len(packed)+4==52 and slot["start"]+36//4==777 and packed[36]==0xBC
    assert slot["returned"]==slot["raw"] and hashlib.sha256(raw).hexdigest()==slot["returned_sha256"]
    queue=read(RECORDS/"live-queue.json")
    assert queue["reference_output"]==queue["board_output"]
    assert queue["input_tokens"]+queue["generated_token_count"]-1==queue["embedding_rows"]==86
    assert queue["exact_scores"]==queue["compared_scores"]==3973120 and queue["byte_mismatches"]==0
    assert queue["scores_ref_sha256"]==queue["scores_board_sha256"]
    groups=read(out/"comparable_samples.json")
    assert [(g["groups"],g["ordinary_bytes"],g["stored_bytes"]) for g in groups]==[
        (2176,139264,113228),(2128,136192,110768)]
    smol=read(RECORDS/"smol/comparison.json")
    assert smol["native_byte_verification"]["restored_bytes"]==269100288
    assert smol["packed_payload_and_row_index_bytes"]==203129000
    print("The recorded capacity, slot bytes, USB generation and two-model storage results match.")


if __name__=="__main__":
    main()
