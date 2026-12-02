"""Time the complete host call for 64 addressed reads; verify every returned byte."""
import json, statistics, sys, time
from pathlib import Path
from board import Board,cmd
from verify_board import corpus
def run(board):
    vectors=[(b,r) for k,b,r in corpus() if k=="model"][:64]
    results=[]
    for repeat in range(5):
        modes=("packed","raw") if repeat%2==0 else ("raw","packed")
        for mode in modes:
            board.commands([cmd(7)])
            for b,r in vectors:
                board.put(r,b if mode=="packed" else 241)
            status=board.commands([cmd(6)])[0]
            if status>>11!=64: raise AssertionError("Unexpected number of frames")
            elapsed_start=time.perf_counter_ns()
            values=[board.get(i) for i in range(64)]
            elapsed=(time.perf_counter_ns()-elapsed_start)/1e9
            if [v[0] for v in values]!=[v[1] for v in vectors]: raise AssertionError("Wrong readback")
            results.append(dict(mode=mode,trial=repeat+1,seconds=elapsed,returned_bytes=4096,
                                payload_bytes=(status&2047)*4,core_cycles=sum(v[1] for v in values)))
    summary={m:statistics.median(r["seconds"] for r in results if r["mode"]==m) for m in ("packed","raw")}
    return dict(trials=results,median_seconds=summary,scope="64 addressed reads back to Python with output and cycle counters. Loading and comparison are outside the interval. Five interleaved pairs.")
if __name__=="__main__":
    with Board(sys.argv[1]) as board: report=run(board)
    Path(sys.argv[2]).write_text(json.dumps(report,indent=2))
    print(report["median_seconds"])
