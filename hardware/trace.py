"""Append one real block without clearing the running demonstration."""
from pathlib import Path
from hashlib import sha256
import json
import struct
import sys
import argparse

here = Path(__file__).resolve().parent
src = here
sys.path.insert(0, str(src))
from board import Board, cmd
from verify_board import reference

parser = argparse.ArgumentParser(description='Save the physical trace measurement')
parser.add_argument('serial', help='FTDI channel A serial')
parser.add_argument('out', type=Path, help='Directory for both trace and control measurements')
args=parser.parse_args()
args.out.mkdir(parents=True,exist_ok=True)

base, raw, vector, count = (src/'model_vectors.txt').read_text().splitlines()[0].split()
base = int(base,16)
raw = int(raw,16).to_bytes(64,'little')
expected, raw_mode = reference(raw,base)
assert not raw_mode and expected == int(vector,16).to_bytes(80,'little')[:int(count)]
with Board(args.serial) as b:
    status = b.commands([cmd(6)])[0]
    slot, start = status >> 11, status & 2047
    n = (len(expected)+3)//4
    assert slot < 85 and start+n <= 1024
    b.put(raw,base)
    descriptor,write_ticks = b.commands([cmd(8,slot),cmd(9)])
    assert descriptor == (base<<17 | len(expected)<<10 | start)
    words = b.commands([cmd(5,addr) for addr in range(start,start+n)])
    stored = struct.pack(f'<{n}I',*words)
    assert stored == expected
    returned,read_ticks = b.get(slot)
    assert returned == raw
record=dict(vector=1,slot=slot,start=start,end=start+n-1,base=base,
            descriptor=f'{descriptor:08X}',write_ticks=write_ticks,read_ticks=read_ticks,
            payload=stored.hex(),raw=raw.hex(),returned=returned.hex(),
            first_ram_word=f'{words[0]:08X}',raw_sha256=sha256(raw).hexdigest(),
            returned_sha256=sha256(returned).hexdigest())
(args.out/'board-trace.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))

