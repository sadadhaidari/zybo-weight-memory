"""Supply complete prompt embeddings to a pinned llama.cpp CPU forward pass."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
from paths import HARDWARE, SOFTWARE
import numpy as np

def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()

def run(root, board=None, model_path=None):
    import native_model as n
    from gguf_blocks import Model,TYPES
    TYPES[30]=("BF16",1,2)
    gg=Model(model_path or root/"qwen3.5-2b-bf16.gguf")
    weights=gg.data("token_embd.weight").view("<u2").reshape(-1,2048)
    manifest=json.loads((root/"archive_manifest.json").read_text())
    base=next(t["exponent_base"] for t in manifest["tensors"] if t["name"]=="token_embd.weight")
    r=n.Runner.__new__(n.Runner)
    mp=n.model_default()
    mp.n_gpu_layers=0; mp.load_mtp=False; mp.use_extra_bufts=False
    r.model=n.load(os.fsencode(gg.path),mp)
    if not r.model: raise RuntimeError("Model failed to load")
    cp=n.ctx_default()
    cp.n_ctx=512; cp.n_batch=32; cp.n_ubatch=32
    cp.n_threads=12; cp.n_threads_batch=12; cp.offload_kqv=False; cp.op_offload=False
    r.ctx=n.init(r.model,cp)
    if not r.ctx: raise RuntimeError("Could not create context")
    r.vocab=n.vocab_get(r.model);r.n_vocab=n.n_vocab(r.vocab)
    def supplied(matrix, start_pos=0):
        ids=(n.I*len(matrix))()
        batch=n.batch_one(ids,len(matrix))
        batch.token=n.PI()
        # Text positions repeat across the four M-RoPE arrays for external embeddings.
        positions=(n.I*(4*len(matrix)))(*(list(range(start_pos,start_pos+len(matrix)))*4))
        batch.pos=positions
        batch.embd=matrix.ctypes.data_as(n.PF)
        flags=(C.c_int8*len(matrix))(*([0]*(len(matrix)-1)+[1]))
        batch.logits=flags
        rc=n.decode(r.ctx,batch)
        if rc: raise RuntimeError(f"External embedding decode failed: {rc}")
        n.sync(r.ctx)
        return r.logits()
    results=[]
    try:
        for prompt in ["The capital of France is","12 volts / 6 ohms ="]:
            ids=r.tokens(prompt)
            r.clear()
            r.step(ids)
            reference=[r.logits()]
            continuation=[]
            for _ in range(4):
                token=int(reference[-1].argmax())
                continuation.append(token)
                r.step([token])
                reference.append(r.logits())
            stats=[]
            def embeddings(tokens):
                rows=[]
                for token in tokens:
                    row=weights[token]
                    if board:
                        received,info=board.embedding(row.tobytes(),base)
                        row=np.frombuffer(received,dtype="<u2")
                        if not np.array_equal(row,weights[token]):
                            raise ValueError("Board returned wrong embedding")
                        stats.append(info)
                    rows.append(row)
                return (np.stack(rows).astype("<u4")<<16).view("<f4")
            r.clear()
            initial=embeddings(ids)
            observed=[supplied(initial)]
            for step in range(4):
                token=int(observed[-1].argmax())
                if token!=continuation[step]: raise AssertionError("Token divergence")
                observed.append(supplied(embeddings([token]),len(ids)+step))
            ref=np.stack(reference)
            scores=np.stack(observed)
            control=initial.copy()
            control[-1]*=-1
            r.clear()
            control_scores=supplied(control)
            eq=int(np.count_nonzero(ref.view("u4")==scores.view("u4")))
            changed=int(np.count_nonzero(scores[0].view("u4")!=control_scores.view("u4")))
            results.append(dict(prompt=prompt,token_ids=ids,scores=ref.size,exact=eq,control_changed=changed,
                ref_sha256=digest(ref),observed_sha256=digest(scores),generated_tokens=continuation,
                generated_text=r.text(continuation),maximum_absolute_difference=float(np.abs(ref-scores).max()),board_rows=stats))
            print(prompt,eq,"/",ref.size,"control changed",changed,flush=True)
            if eq!=ref.size or changed==0: raise AssertionError("Logit comparison failed")
    finally:
        r.close()
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--serial")
    p.add_argument("--model",type=Path,help="Path to the pinned BF16 GGUF")
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.serial:
        from board import Board
        with Board(a.serial) as board: results=run(a.root,board,a.model)
    else: results=run(a.root,model_path=a.model)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results,indent=2))
