"""Run the archived physical-board benchmark with console output outside its timed sections."""
from pathlib import Path
import ctypes
import json
import os
import sys
import textwrap
from datetime import datetime
from time import perf_counter

import argparse
from paths import RUNS, SOFTWARE
import stress_qwen as benchmark
from board import Board, cmd

def write(msg='', tint=''):
    shell=ctypes.windll.kernel32
    shell.GetStdHandle.restype=ctypes.c_void_p
    handle=ctypes.c_void_p(shell.GetStdHandle(-11))
    colors={'96;1':11,'93;1':14,'90;1':8,'92;1':10,'91;1':12}
    shell.SetConsoleTextAttribute(handle,colors.get(tint,7))
    print(msg,flush=True)
    shell.SetConsoleTextAttribute(handle,7)

def run(serial, source, here):
    import native_model as n
    from gguf_blocks import Model, TYPES
    here.mkdir(parents=True, exist_ok=True)
    with (here/'native-llama.log').open('w') as native_log:
        os.dup2(native_log.fileno(), 2)
    write('Qwen3.5-2B   /   Zybo Z7-20   /   live USB readback', '96;1')
    TYPES[30] = ('BF16',1,2)
    with Board(serial) as board:
        signature = board.commands([cmd(11)])[0]
        assert signature == 0x6005bf16
        write(f'Controller replied {signature:#010x}. The PC runs the model in both cases.')
        write('Loading the BF16 model once on the PC (12 CPU threads, 0 GPU layers)...')
        gg = Model(source/'qwen3.5-2b-bf16.gguf')
        weights=gg.data('token_embd.weight').view('<u2').reshape(-1,2048)
        manifest=json.loads((source/'archive_manifest.json').read_text())
        base=next(t['exponent_base'] for t in manifest['tensors'] if t['name']=='token_embd.weight')
        runner=n.Runner.__new__(n.Runner)
        mp=n.model_default()
        mp.n_gpu_layers=0; mp.load_mtp=False; mp.use_extra_bufts=False
        t=perf_counter()
        runner.model=n.load(os.fsencode(gg.path),mp)
        model_load=perf_counter()-t
        if not runner.model: raise RuntimeError('Model load failed')
        cp=n.ctx_default()
        cp.n_ctx=512; cp.n_batch=32; cp.n_ubatch=32; cp.n_threads=12; cp.n_threads_batch=12
        cp.offload_kqv=False; cp.op_offload=False
        t=perf_counter()
        runner.ctx=n.init(runner.model,cp)
        context_init=perf_counter()-t
        if not runner.ctx: raise RuntimeError('Context creation failed')
        runner.vocab=n.vocab_get(runner.model); runner.n_vocab=n.n_vocab(runner.vocab)
        write(f'Shared model load: {model_load:.3f} s     Context setup: {context_init:.3f} s')
        try:
            name,prompt,count=benchmark.workloads(runner)[0]
            assert name=='queue' and count==16
            write();write('SAME PROMPT FOR BOTH RUNS', '96;1')
            for line in prompt.splitlines():
                for chunk in textwrap.wrap(line,106): write(chunk)
            write()
            messages=iter(['[1] PC with ordinary input weights',
                           '[2] PC with weights restored by the Zybo over USB',
                           '[3] Checking scores and testing a changed input row...'])
            clear=runner.clear
            native_logits=runner.logits
            snapshots=[]
            collected=[]
            def observe_logits():
                values=native_logits()
                snapshots.append(values)
                return values
            runner.logits=observe_logits
            def report_phase():
                if snapshots:
                    ids=[int(values.argmax()) for values in snapshots[-count:]]
                    collected.append(ids)
                    write('Output: '+runner.text(ids).strip())
                    snapshots.clear()
                write(next(messages), '96;1' if not collected else '93;1')
                return clear()
            runner.clear=report_phase
            result=benchmark.test_case(n,runner,board,weights,base,name,prompt,count)
            ref=runner.text(result['reference_token_ids']); got=runner.text(result['board_token_ids'])
            result.update(model_load_s=model_load, context_setup_s=context_init, controller_signature=hex(signature),
                          recorded_at=datetime.now().astimezone().isoformat(), reference_output=ref,
                          board_output=got, note='The two runs shared one native llama.cpp model load and context. Each timed run began after clearing model state.')
            benchmark.save_json(here/'live-queue.json',result)
            assert collected == [result['reference_token_ids'],result['board_token_ids']]
            write();write('MEASURED AFTER MODEL LOAD                FIRST PREDICTION       TOTAL','96;1')
            for label,key in [('PC only','ordinary'),('PC + Zybo over USB','board')]:
                write(f'{label:<40} {result[key+"_first_prediction_ms"]/1000:>7.3f} s      {result[key+"_total_ms"]/1000:>7.3f} s')
            write()
            write(f"{result['exact_scores']:,} / {result['compared_scores']:,} prediction scores matched.  {result['byte_mismatches']:,} differing bytes in {result['embedding_rows']} returned rows.",'92;1')
            write(f"Correct queue: Dara, then Eli. Both runs stopped at the same {count}-token limit.")
            assert ref==got and result['exact_scores']==result['compared_scores'] and not result['byte_mismatches']
        finally: runner.close()
    (here/'capture-done.flag').write_text('success')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial',default=os.environ.get('BOARD_CHANNEL'))
    parser.add_argument('--runner',type=Path,default=SOFTWARE)
    parser.add_argument('--out',type=Path,default=RUNS/'queue-demo')
    args=parser.parse_args()
    if not args.serial:
        parser.error('Set BOARD_CHANNEL to the FTDI channel A or pass --serial.')
    try:
        run(args.serial,args.runner.resolve(),args.out.resolve())
    except Exception:
        import traceback
        args.out.mkdir(parents=True,exist_ok=True)
        (args.out/'capture-error.txt').write_text(traceback.format_exc())
        raise
