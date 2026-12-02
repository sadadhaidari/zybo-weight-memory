"""Minimal ABI binding to the installed runner, pinned to header commit 391fac164."""

from pathlib import Path
import ctypes as C
import os
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
DLL = Path(os.environ["LOCALAPPDATA"]) / "Programs/Ollama/lib/ollama"
MODEL = (
    Path.home()
    / ".ollama/models/blobs/sha256-b709d81508a078a686961de6ca07a953b895d9b286c46e17f00fb267f4f2d297"
)
# Fail before passing structs across an ABI changed by a runner update.
for name, digest in {
    "libllama.dll": "a88ecd6c604a96f611bd845efee2dbb1d59d3437a042aaa2922fae28358a10d4",
    "ggml.dll": "eeaa5b8843f96615e07745110d4f85e0982959ec9177f81baaaa3e825cc00b74",
    "ggml-base.dll": "1d6a904ab257c593d0005f3c162cfa75b3ccc53089b0e7c0d17e0b452549b1e5",
    "cuda_v13/ggml-cuda.dll": "fda14f21c2f5470dd91caf9646891792b7c18be50b4ffa9839eafe6724043977",
}.items():
    if hashlib.sha256((DLL / name).read_bytes()).hexdigest() != digest:
        raise RuntimeError(
            "Native runner changed; update the pinned ABI binding before recapture: "
            + name
        )
P = C.c_void_p
I = C.c_int32
U = C.c_uint32
F = C.c_float
B = C.c_bool
PI = C.POINTER(I)
PF = C.POINTER(F)


class ModelParams(C.Structure):
    _fields_ = (
        [(n, P) for n in ("devices", "tensor_buft_overrides")]
        + [
            (n, I)
            for n in (
                "n_gpu_layers",
                "split_mode",
                "load_mode",
                "lazy_mode",
                "main_gpu",
            )
        ]
        + [
            (n, P)
            for n in (
                "tensor_split",
                "progress_callback",
                "progress_callback_user_data",
                "kv_overrides",
            )
        ]
        + [
            (n, B)
            for n in (
                "vocab_only",
                "check_tensors",
                "use_extra_bufts",
                "no_host",
                "no_alloc",
                "load_mtp",
            )
        ]
    )


class ContextParams(C.Structure):
    _fields_ = (
        [
            (n, U)
            for n in (
                "n_ctx",
                "n_batch",
                "n_ubatch",
                "n_seq_max",
                "n_rs_seq",
                "n_outputs_max",
                "n_outputs_max_per_seq",
            )
        ]
        + [
            (n, I)
            for n in (
                "n_threads",
                "n_threads_batch",
                "ctx_type",
                "rope_scaling_type",
                "pooling_type",
                "attention_type",
                "flash_attn_type",
            )
        ]
        + [
            (n, F)
            for n in (
                "rope_freq_base",
                "rope_freq_scale",
                "yarn_ext_factor",
                "yarn_attn_factor",
                "yarn_beta_fast",
                "yarn_beta_slow",
            )
        ]
        + [
            ("yarn_orig_ctx", U),
            ("defrag_thold", F),
            ("cb_eval", P),
            ("cb_eval_user_data", P),
            ("type_k", I),
            ("type_v", I),
            ("abort_callback", P),
            ("abort_callback_data", P),
        ]
        + [
            (n, B)
            for n in (
                "embeddings",
                "offload_kqv",
                "no_perf",
                "op_offload",
                "swa_full",
                "kv_unified",
            )
        ]
        + [("samplers", P), ("n_samplers", C.c_size_t), ("ctx_other", P)]
    )


class Batch(C.Structure):
    _fields_ = [
        ("n_tokens", I),
        ("token", PI),
        ("embd", PF),
        ("pos", PI),
        ("n_seq_id", PI),
        ("seq_id", C.POINTER(PI)),
        ("logits", C.POINTER(C.c_int8)),
    ]


HANDLES = [os.add_dll_directory(str(DLL)), os.add_dll_directory(str(DLL / "cuda_v13"))]
os.environ["PATH"] = (
    str(DLL / "cuda_v13") + os.pathsep + str(DLL) + os.pathsep + os.environ["PATH"]
)
ggml = C.CDLL(str(DLL / "ggml.dll"))
base = C.CDLL(str(DLL / "ggml-base.dll"))
lib = C.CDLL(str(DLL / "libllama.dll"))


def bind(name, restype, args, library=lib):
    fn = getattr(library, name)
    fn.restype = restype
    fn.argtypes = args
    return fn


bind("ggml_backend_load_all_from_path", None, [C.c_char_p], ggml)(os.fsencode(DLL))
cuda_backend = bind("ggml_backend_load", P, [C.c_char_p], ggml)(
    os.fsencode(DLL / "cuda_v13/ggml-cuda.dll")
)
if not cuda_backend:
    raise RuntimeError("CUDA backend failed")
bind("llama_backend_init", None, [])()
model_default = bind("llama_model_default_params", ModelParams, [])
ctx_default = bind("llama_context_default_params", ContextParams, [])
load = bind("llama_model_load_from_file", P, [C.c_char_p, ModelParams])
init = bind("llama_init_from_model", P, [P, ContextParams])
vocab_get = bind("llama_model_get_vocab", P, [P])
n_vocab = bind("llama_vocab_n_tokens", I, [P])
tokenize = bind("llama_tokenize", I, [P, C.c_char_p, I, PI, I, B, B])
piece = bind("llama_token_to_piece", I, [P, I, C.c_char_p, I, I, B])
batch_one = bind("llama_batch_get_one", Batch, [PI, I])
decode = bind("llama_decode", I, [P, Batch])
sync = bind("llama_synchronize", None, [P])
get_logits = bind("llama_get_logits_ith", PF, [P, I])
get_embd = bind("llama_get_embeddings_ith", PF, [P, I])
get_mem = bind("llama_get_memory", P, [P])
clear_mem = bind("llama_memory_clear", None, [P, B])
set_embd = bind("llama_set_embeddings", None, [P, B])
free_ctx = bind("llama_free", None, [P])
free_model = bind("llama_model_free", None, [P])
get_name = bind("ggml_get_name", C.c_char_p, [P], base)
EVAL = C.CFUNCTYPE(B, P, B, P)


class Runner:
    def __init__(self, callback=None):
        mp = model_default()
        mp.n_gpu_layers = -1
        mp.load_mtp = False
        self.model = load(os.fsencode(MODEL), mp)
        if not self.model:
            raise RuntimeError("Model load failed")
        cp = ctx_default()
        cp.n_ctx = 1024
        cp.n_batch = 512
        cp.n_ubatch = 512
        cp.n_threads = 4
        cp.n_threads_batch = 4
        cp.embeddings = False
        cp.pooling_type = 0
        cp.no_perf = False
        self.callback = EVAL(callback) if callback else None
        if self.callback:
            cp.cb_eval = C.cast(self.callback, P)
        self.ctx = init(self.model, cp)
        if not self.ctx:
            raise RuntimeError("Context failed")
        self.vocab = vocab_get(self.model)
        self.n_vocab = n_vocab(self.vocab)

    def tokens(self, text):
        raw = text.encode()
        a = (I * 2048)()
        n = tokenize(self.vocab, raw, len(raw), a, 2048, True, True)
        if n < 0:
            raise ValueError("Input exceeds token buffer")
        return list(a[:n])

    def step(self, tokens, embeddings=False):
        a = (I * len(tokens))(*tokens)
        batch = batch_one(a, len(tokens))
        # Explicit flags prevent all prompt positions from producing huge logits.
        flags = (C.c_int8 * len(tokens))(*([0] * (len(tokens) - 1) + [1]))
        batch.logits = flags
        rc = decode(self.ctx, batch)
        if rc:
            raise RuntimeError(f"decode returned {rc}")
        sync(self.ctx)

    def logits(self):
        return np.ctypeslib.as_array(get_logits(self.ctx, -1), (self.n_vocab,)).copy()

    def hidden(self):
        return np.ctypeslib.as_array(get_embd(self.ctx, -1), (2048,)).copy()

    def clear(self):
        clear_mem(get_mem(self.ctx), True)

    def text(self, tokens):
        out = []
        for token in tokens:
            buf = C.create_string_buffer(4096)
            n = piece(self.vocab, int(token), buf, 4096, 0, True)
            if n < 0:
                raise ValueError("Token piece exceeds buffer")
            out.append(buf.raw[:n])
        return b"".join(out).decode("utf-8", errors="replace")

    def close(self):
        free_ctx(self.ctx)
        free_model(self.model)


if __name__ == "__main__":
    print(
        "ABI bytes",
        C.sizeof(ModelParams),
        C.sizeof(ContextParams),
        C.sizeof(Batch),
        flush=True,
    )
    r = Runner()
    set_embd(r.ctx, True)
    r.step(r.tokens("The capital of France is"))
    logits = r.logits()
    hidden = r.hidden()
    print(
        "Loaded",
        r.n_vocab,
        "hidden",
        hidden.shape,
        "finite",
        np.isfinite(hidden).all(),
        "next",
        r.text([logits.argmax()]),
        flush=True,
    )
    np.savez(ROOT / "smoke.npz", hidden=hidden, logits=logits)
    r.close()
