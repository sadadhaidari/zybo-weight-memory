"""Disposable integration probe: metadata-only model plus per-operation weights."""

import sys, os, ctypes as C, traceback
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))
import stock_native as n
from gguf_blocks import Model


class Tensor(C.Structure):
    _fields_ = [
        ("type", C.c_int),
        ("buffer", C.c_void_p),
        ("ne", C.c_int64 * 4),
        ("nb", C.c_size_t * 4),
        ("op", C.c_int),
        ("op_params", C.c_int32 * 16),
        ("flags", C.c_int),
        ("src", C.c_void_p * 10),
        ("view_src", C.c_void_p),
        ("view_offs", C.c_size_t),
        ("data", C.c_void_p),
        ("name", C.c_char * 64),
        ("extra", C.c_void_p),
        ("padding", C.c_char * 8),
    ]


def tensor(p):
    return C.cast(p, C.POINTER(Tensor)).contents


modelpath = ROOT / "models/qwen3.5-2b-q8-copy.gguf"
meta = Model(modelpath)
held = {}
active = {}
seen = set()


def callback(ptr, ask, user):
    try:
        t = tensor(ptr)
        if not ask:
            for p in active:
                tensor(p).data = None
            active.clear()
            held.clear()
            return True

        def prepare(p):
            if not p:
                return
            s = tensor(p)
            name = s.name.decode()
            if name in meta.tensors and s.op == 0:
                if p not in active:
                    a = meta.data(name).copy()
                    held[p] = a
                    active[p] = 1
                    s.data = a.ctypes.data
                if name not in seen:
                    print("LEAF", name, s.type, list(s.ne), s.op, flush=True)
                    seen.add(name)
            elif s.view_src:
                prepare(s.view_src)
                s.data = tensor(s.view_src).data + s.view_offs

        for p in t.src:
            prepare(p)
        return True
    except BaseException:
        traceback.print_exc()
        os._exit(21)


cb = n.EVAL(callback)
mp = n.model_default()
mp.no_alloc = True
mp.n_gpu_layers = 0
mp.load_mode = 0
mp.lazy_mode = 0
mp.load_mtp = False
mp.use_extra_bufts = False
r = n.Runner.__new__(n.Runner)
r.model = n.load(os.fsencode(modelpath), mp)
assert r.model
cp = n.ctx_default()
cp.n_ctx = 128
cp.n_batch = 16
cp.n_ubatch = 16
cp.n_threads = 2
cp.n_threads_batch = 2
cp.offload_kqv = False
cp.op_offload = False
cp.embeddings = False
cp.cb_eval = C.cast(cb, n.P)
r.ctx = n.init(r.model, cp)
assert r.ctx
r.vocab = n.vocab_get(r.model)
r.n_vocab = n.n_vocab(r.vocab)
r.step(r.tokens("The capital of France is"))
a = r.logits()
print("PASS", np.isfinite(a).all(), r.text([a.argmax()]), flush=True)
np.save(ROOT / "runtime_test/probe_logits.npy", a)
r.close()
