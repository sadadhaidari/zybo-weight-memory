"""Compare physical payload words, frame directory, and decoded values against a byte oracle."""
from collections import Counter
import csv, hashlib, json, random, struct, sys
from pathlib import Path
from board import Board, cmd

ROOT=Path(__file__).resolve().parent

def reference(raw,base):
    words=struct.unpack("<32H",raw)
    signs=bytes(((w>>8)&128)|(w&127) for w in words)
    exp=[(w>>7)&255 for w in words]
    codes=[e-base if base<=e<base+15 else 15 for e in exp]
    packed=signs+bytes(codes[i]|codes[i+16]<<4 for i in range(16))+bytes(e for e,c in zip(exp,codes) if c==15)
    return (raw,1) if len(packed)>=64 else (packed,0)

def corpus():
    for start in range(0,65536,32):
        yield "all_patterns", min((start>>7)&255,241),struct.pack("<32H",*range(start,start+32))
    rng=random.Random(6005)
    for count in range(33):
        exps=[110+rng.randrange(15) for _ in range(32-count)]+[255]*count
        rng.shuffle(exps)
        yield "escape_sweep",110,struct.pack("<32H",*((rng.randrange(2)<<15)|(e<<7)|rng.randrange(128) for e in exps))
    for _ in range(128):
        yield "random",rng.randrange(242),rng.randbytes(64)
    for line in (ROOT/"model_vectors.txt").read_text().splitlines():
        base,raw,packed,size=line.split()
        data=int(raw,16).to_bytes(64,"little")
        expect,raw_mode=reference(data,int(base,16))
        if not raw_mode and expect!=int(packed,16).to_bytes(80,"little")[:int(size)]:
            raise AssertionError("Independent oracle disagrees with midterm vector")
        yield "model",int(base,16),data
        yield "model_raw_control",241,data

def run(board, folder):
    records=[]
    cases=list(corpus())
    rng=random.Random(7020)
    for first in range(0,len(cases),64):
        batch=cases[first:first+64]
        board.commands([cmd(7)])
        offset=0
        for i,(kind,base,raw) in enumerate(batch):
            packed,raw_mode=reference(raw,base)
            board.put(raw,base)
            desc,ec=board.commands([cmd(8,i),cmd(9)])
            expected=offset | len(packed)<<10 | base<<17 | raw_mode<<25
            if desc!=expected: raise AssertionError(f"Directory mismatch at {first+i}: {desc:x} expected {expected:x}")
            nwords=(len(packed)+3)//4
            values=board.commands([cmd(5,k) for k in range(offset,offset+nwords)])
            memory=struct.pack(f"<{nwords}I",*values)
            if memory!=packed.ljust(nwords*4,b"\0"): raise AssertionError(f"Payload mismatch {first+i}: {memory.hex()} {packed.hex()}")
            offset+=nwords
            records.append(dict(case=first+i,kind=kind,raw_mode=raw_mode,payload=len(packed),aligned=nwords*4,encode_cycles=ec))
        status=board.commands([cmd(6)])[0]
        if status!=(len(batch)<<11)|offset: raise AssertionError(f"Bank status {status:x}")
        order=list(range(len(batch)));rng.shuffle(order)
        for i in order:
            restored,dc=board.get(i)
            if restored!=batch[i][2]: raise AssertionError(f"Decoded mismatch at {first+i}")
            records[first+i]["decode_cycles"]=dc
        if board.commands([cmd(6)])[0] & (1<<18): raise AssertionError("Hardware flagged error")
        if first%512==0: print("Checked through frame",first+len(batch),flush=True)
    # Fill the complete bank (64 incompressible frames), reject invalid operations, and recover.
    board.commands([cmd(7)])
    raw=struct.pack("<32H",*([0x7f80]*32))
    for _ in range(64): board.put(raw,0)
    full=(64<<11)|1024
    if board.commands([cmd(6)])[0]!=full: raise AssertionError("Full capacity mismatch")
    for bad in [cmd(2,value=0),cmd(3,64),cmd(5,1024)]:
        board.commands([bad])
        if board.commands([cmd(6)])[0]!=(full|1<<18): raise AssertionError("Full bank guard failed")
    board.commands([cmd(7),cmd(2,value=242)])
    if board.commands([cmd(6)])[0]!=(1<<18): raise AssertionError("Invalid base guard failed")
    board.commands([cmd(7),cmd(3,0)])
    if board.commands([cmd(6)])[0]!=(1<<18): raise AssertionError("Empty bank guard failed")
    board.commands([cmd(7)])
    if board.commands([cmd(6)])[0]!=0: raise AssertionError("Reset did not recover")
    # Eighty-five distinct common frames must remain readable after a rejected append.
    common=[struct.pack("<32H",*((120<<7)|((j+i)&127) for j in range(32))) for i in range(85)]
    for data in common: board.put(data,112)
    capacity_status=board.commands([cmd(6)])[0]
    if capacity_status!=((85<<11)|1020): raise AssertionError("Packed capacity mismatch")
    board.put(raw,0)
    if board.commands([cmd(6)])[0]!=(capacity_status|1<<18): raise AssertionError("Slot limit guard failed")
    for i in reversed(range(85)):
        if board.get(i)[0]!=common[i]: raise AssertionError("Capacity readback mismatch")
    # Three one-escape frames leave 13 words free after 84 allocations.
    board.commands([cmd(7)])
    for i in range(84):
        data=(b"\x80\x7f"+common[i][2:]) if i<3 else common[i]
        board.put(data,112)
    before=board.commands([cmd(6)])[0]
    if before!=((84<<11)|1011): raise AssertionError("Tail setup failed")
    board.put(raw,0)
    if board.commands([cmd(6)])[0]!=(before|1<<18): raise AssertionError("Oversize write changed tail")
    board.put(common[-1],112)
    if board.get(84)[0]!=common[-1] or board.commands([cmd(6)])[0]!=(1<<18|85<<11|1023):
        raise AssertionError("Smaller frame did not fit after rejected write")
    board.commands([cmd(7)])
    with (folder/"board_frames.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    summary={}
    for kind in dict.fromkeys(row["kind"] for row in records):
        rows=[r for r in records if r["kind"]==kind]
        summary[kind]=dict(frames=len(rows),source_bytes=64*len(rows),payload=sum(r["payload"] for r in rows),
            aligned=sum(r["aligned"] for r in rows),directory=4*len(rows),raw_frames=sum(r["raw_mode"] for r in rows),
            encode_cycles=sorted(set(r["encode_cycles"] for r in rows)),decode_cycles=sorted(set(r["decode_cycles"] for r in rows)))
    info=dict(frames=len(records),mismatches=0,groups=summary,capacity_bytes=4096,source_sha256=hashlib.sha256((ROOT/"model_vectors.txt").read_bytes()).hexdigest(),
            bit_sha256=hashlib.sha256((ROOT/'build'/'top.bit').read_bytes()).hexdigest(),packed_capacity_frames=85,packed_capacity_payload=4080,raw_capacity_frames=64,guard_checks="partial-tail overflow, recovery, packed and raw full bank, invalid slot, invalid payload address, invalid base, empty bank and reset")
    (folder/"board_results.json").write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2))

if __name__=="__main__":
    folder=Path(sys.argv[2]);folder.mkdir(exist_ok=True,parents=True)
    with Board(sys.argv[1]) as board: run(board,folder)
