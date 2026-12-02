from pathlib import Path
import json,struct,sys
import argparse
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from board import Board,cmd
from verify_board import reference

parser = argparse.ArgumentParser(description='Save the physical control measurement')
parser.add_argument('serial', help='FTDI channel A serial')
parser.add_argument('out', type=Path, help='Directory for both trace and control measurements')
args=parser.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
t=json.loads((args.out/'board-trace.json').read_text())
raw=bytes.fromhex(t['raw'])
expected,flag=reference(raw,241)
assert flag==1 and expected==raw
with Board(args.serial) as b:
    # Identify the earlier packed transaction before appending an untouched copy.
    assert b.commands([cmd(8,t['slot'])])[0]==int(t['descriptor'],16)
    packed_words=b.commands([cmd(5,a) for a in range(t['start'],t['end']+1)])
    assert struct.pack('<12I',*packed_words)==bytes.fromhex(t['payload'])
    packed_back,packed_ticks=b.get(t['slot'])
    assert packed_back==raw and packed_ticks==t['read_ticks']
    state=b.commands([cmd(6)])[0]
    slot,start=state>>11,state&2047
    assert slot<85 and start+16<=1024
    b.put(raw,241)
    desc,wt=b.commands([cmd(8,slot),cmd(9)])
    assert desc==(1<<25 | 241<<17 | 64<<10 | start)
    words=b.commands([cmd(5,a) for a in range(start,start+16)])
    observed=struct.pack('<16I',*words)
    returned,rt=b.get(slot)
    assert observed==returned==raw
out=dict(input=raw.hex(),packed_slot=t['slot'],packed_base=t['base'],packed_words=len(packed_words),
         packed_read_cycles=packed_ticks,raw_base=241,raw_slot=slot,raw_start=start,raw_end=start+15,
         raw_descriptor=f'{desc:08X}',raw_words=len(words),raw_write_cycles=wt,raw_read_cycles=rt,
         raw_ram_data=observed.hex(),raw_returned=returned.hex(),identical_input_and_readback=True)
(args.out/'paired-board-control.json').write_text(json.dumps(out,indent=2))
print(slot,start,start+15,wt,rt)

