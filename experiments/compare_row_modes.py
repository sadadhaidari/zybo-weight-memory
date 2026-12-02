"""Pair both hardware storage formats on identical real Qwen embedding rows."""
import argparse
import csv
import json
from pathlib import Path
import random
import sys
from time import perf_counter
import numpy as np

HERE = Path(__file__).resolve().parent
from paths import HARDWARE, SOFTWARE, RECORDS, RUNS
from board import Board, cmd

def main():
    op=argparse.ArgumentParser()
    op.add_argument("runner",type=Path)
    op.add_argument("serial")
    op.add_argument("out",type=Path)
    op.add_argument("--records",type=Path,default=RECORDS)
    a=op.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    from gguf_blocks import Model,TYPES
    TYPES[30]=("BF16",1,2)
    model=Model(a.runner/"qwen3.5-2b-bf16.gguf")
    weights=model.data("token_embd.weight").view("<u2").reshape(-1,2048)
    manifest=json.loads((a.runner/"archive_manifest.json").read_text())
    base=next(t["exponent_base"] for t in manifest["tensors"] if t["name"]=="token_embd.weight")
    ids=set()
    for dir_name in ("measurements","lookup"):
        for f in (a.records/dir_name).glob("[0-9][0-9]-*.json"):
            ids.update(json.loads(f.read_text(encoding="utf-8"))["input_token_ids"])
    rng=random.Random(6005)
    chosen=rng.sample(sorted(ids),24)
    # Both orders occur equally often in each repeat. A seeded shuffle randomizes row order.
    samples=[]
    with Board(a.serial) as b:
        for repeat in range(3):
            order=chosen.copy()
            rng.shuffle(order)
            for pos,token in enumerate(order):
                raw=weights[token].tobytes()
                modes=["packed","ordinary"] if (pos+repeat)%2==0 else ["ordinary","packed"]
                for position,mode in enumerate(modes):
                    start=perf_counter()
                    received,stats=b.embedding(raw,base if mode=="packed" else 241)
                    ms=1000*(perf_counter()-start)
                    # Inspect descriptor flags outside the timed USB path.
                    desc=b.commands([cmd(8,i) for i in range(64)])
                    flags=sum((v>>25)&1 for v in desc)
                    samples.append(dict(repeat=repeat+1,token_id=token,mode=mode,position_in_pair=position+1,
                        roundtrip_ms=ms,original_bytes=len(raw),aligned_payload_bytes=stats["payload_word_bytes"],
                        table_bytes=stats["descriptor_bytes"],raw_flags=flags,byte_mismatches=sum(x!=y for x,y in zip(raw,received))))
                    assert len(received)==len(raw) and received==raw
                    if mode=="ordinary": assert flags==64
    with (a.out/"paired_row_samples.csv").open("w",newline="",encoding="utf-8") as fp:
        w=csv.DictWriter(fp,fieldnames=list(samples[0]))
        w.writeheader();w.writerows(samples)
    by={}
    for mode in ("ordinary","packed"):
        values=[v for v in samples if v["mode"]==mode]
        dt=[v["roundtrip_ms"] for v in values]
        by[mode]=dict(observations=len(values),median_ms=float(np.median(dt)),p95_ms=float(np.percentile(dt,95)),
            aligned_payload_bytes=sum(v["aligned_payload_bytes"] for v in values),
            directory_bytes=sum(v["table_bytes"] for v in values),
            byte_mismatches=sum(v["byte_mismatches"] for v in values),stored_ordinary_groups=sum(v["raw_flags"] for v in values))
    result=dict(unique_rows=len(chosen),repeats=3,seed=6005,selected_token_ids=chosen,
        measure="wall time to reset bank, write, read and return one 4096-byte row using USB/JTAG; excludes descriptor probe after measurement",
        by_mode=by)
    (a.out/"paired_row_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(by,indent=2))

if __name__=="__main__": main()
