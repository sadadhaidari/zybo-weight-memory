"""Full native CPU inference from the saved packed GGUF, not an RTL speed test."""

from pathlib import Path
import sys, os, json, time, hashlib, argparse, ctypes as C
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent
(ROOT / "results").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT.parent))
import stock_native as n


def prompt(text):
    return (
        "<|im_start|>user\n"
        + text
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def questions():
    # Fixed before inspecting compressed-model results. This is a small smoke set.
    items = [
        ("What is 17 + 26?", ["43", "33", "53", "41"], 0),
        ("What is 9 times 7?", ["54", "63", "72", "56"], 1),
        ("What is 84 divided by 12?", ["6", "8", "7", "9"], 2),
        (
            "A 40 dollar item has a 25 percent discount. What is its price?",
            ["10", "20", "35", "30"],
            3,
        ),
        (
            "A 12 V source is across a 6 ohm resistor. What current flows?",
            ["2 A", "72 A", "6 A", "18 A"],
            0,
        ),
        (
            "A train travels 120 km in 90 minutes. What is its speed?",
            ["60 km/h", "80 km/h", "90 km/h", "120 km/h"],
            1,
        ),
        ("Which fraction equals 0.75?", ["1/4", "1/2", "3/4", "4/3"], 2),
        (
            "What is the area of a rectangle 6 cm long and 4 cm wide?",
            ["10 cm squared", "20 cm squared", "12 cm squared", "24 cm squared"],
            3,
        ),
        (
            "All ravens are birds. This animal is a raven. What follows?",
            ["It is a bird", "It is not a bird", "It is a mammal", "Nothing follows"],
            0,
        ),
        (
            "No red blocks are heavy. This block is red. What follows?",
            ["It is heavy", "It is not heavy", "It is blue", "It is metal"],
            1,
        ),
        (
            "A is taller than B. B is taller than C. Who is shortest?",
            ["A", "B", "C", "They are equal"],
            2,
        ),
        (
            "A lamp is on if and only if both switches are on. One switch is off. Is the lamp on?",
            ["Always", "Sometimes", "Cannot tell", "No"],
            3,
        ),
        (
            "The box contains only blue balls. One ball is removed. What color is it?",
            ["Blue", "Red", "Green", "Unknown"],
            0,
        ),
        (
            "If it rains the road gets wet. The road is wet. Does that prove it rained?",
            ["Yes", "No", "Only at night", "Only in winter"],
            1,
        ),
        (
            "There are three apples. Two more arrive, then one is eaten. How many remain?",
            ["2", "3", "4", "5"],
            2,
        ),
        (
            "A meeting starts at 10:30 and lasts 45 minutes. When does it end?",
            ["10:45", "11:00", "11:30", "11:15"],
            3,
        ),
        (
            "Note: Mira put the key in the drawer and the coin in the jar. Where is the key?",
            ["Drawer", "Jar", "Pocket", "Table"],
            0,
        ),
        (
            "Note: The shop closes at six on Friday and eight on Saturday. When does it close on Saturday?",
            ["Six", "Eight", "Seven", "Five"],
            1,
        ),
        (
            "Note: The blue cable is broken; the green cable works. Which cable works?",
            ["Blue", "Both", "Green", "Neither"],
            2,
        ),
        (
            "Note: Sam ordered tea, Lee ordered coffee, and Pat ordered water. Who ordered water?",
            ["Sam", "Lee", "No one", "Pat"],
            3,
        ),
        (
            "Note: A sensor reads 20 before heating and 28 after heating. How much did it rise?",
            ["8", "28", "20", "48"],
            0,
        ),
        (
            "Note: The package is delayed until Monday. It was expected Friday. When will it arrive?",
            ["Friday", "Monday", "Sunday", "Thursday"],
            1,
        ),
        (
            "Note: Route A takes 12 minutes; route B takes 9 minutes. Which route is faster?",
            ["A", "Both equal", "B", "Unknown"],
            2,
        ),
        (
            "Note: The motor must stop when the red light comes on. The red light is on. What must the motor do?",
            ["Speed up", "Turn left", "Continue", "Stop"],
            3,
        ),
        (
            "Which component normally loses its data when power is removed?",
            ["RAM", "SSD", "Hard disk", "Flash drive"],
            0,
        ),
        ("What is the capital of France?", ["Berlin", "Paris", "Rome", "Madrid"], 1),
        (
            "Which gas do humans need for normal breathing?",
            ["Helium", "Neon", "Oxygen", "Argon"],
            2,
        ),
        (
            "Which device converts sunlight into electrical power?",
            ["Resistor", "Battery charger alone", "Transformer", "Solar panel"],
            3,
        ),
        (
            "What does a CPU cache primarily reduce?",
            [
                "Time to access frequently used data",
                "Screen brightness",
                "Disk capacity",
                "Network distance",
            ],
            0,
        ),
        (
            "Which unit measures electrical resistance?",
            ["Volt", "Ohm", "Ampere", "Watt"],
            1,
        ),
        (
            "What happens to current through a fixed resistor when its applied voltage doubles?",
            ["It halves", "It stays fixed", "It doubles", "It becomes zero"],
            2,
        ),
        (
            "Which action is best before touching exposed wiring?",
            [
                "Wet the wires",
                "Increase voltage",
                "Remove insulation",
                "Disconnect power",
            ],
            3,
        ),
    ]
    return [
        {
            "text": q
            + "\n"
            + "\n".join(f"{chr(65+i)}. {s}" for i, s in enumerate(a))
            + "\nReturn one letter: A, B, C, or D.",
            "answer": ans,
        }
        for q, a, ans in items
    ]


PASSAGES = [
    "A processor fetches instructions and operates on data. A cache keeps some data close to the compute units. If the requested data is absent, the processor must wait for a slower storage level. A smaller weight format can reduce the amount of data transferred. Extra decoding work can offset part of that benefit.",
    "The team tested a small motor before installing it in the robot. First they checked the supply voltage. Next they measured the current with no load. The motor stopped when the emergency switch opened. They recorded the result and repeated the test under load.",
    "A shop received twelve boxes on Monday and eight boxes on Tuesday. Four boxes were damaged and could not be sold. The manager placed the remaining boxes on a shelf. On Wednesday a customer bought five boxes. The staff counted the remaining stock before closing.",
    "Water flows from a higher level to a lower level through a pipe. A valve controls the flow. Closing the valve reduces the flow rate. A pressure sensor measures conditions near the inlet. The readings help an operator check whether the pump is working as intended.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("label")
    ap.add_argument("--probe-only", action="store_true")
    args = ap.parse_args()
    path = Path(args.model)
    proc = psutil.Process()
    before = proc.memory_info()._asdict()
    r = n.Runner.__new__(n.Runner)
    mp = n.model_default()
    mp.n_gpu_layers = 0
    mp.load_mtp = False
    start = time.perf_counter()
    r.model = n.load(os.fsencode(path), mp)
    if not r.model:
        raise RuntimeError("load failed")
    cp = n.ctx_default()
    cp.n_ctx = 512
    cp.n_batch = 64
    cp.n_ubatch = 64
    cp.n_threads = 2
    cp.n_threads_batch = 2
    cp.embeddings = False
    cp.offload_kqv = False
    cp.op_offload = False
    r.callback = None
    r.ctx = n.init(r.model, cp)
    if not r.ctx:
        raise RuntimeError("context failed")
    r.vocab = n.vocab_get(r.model)
    r.n_vocab = n.n_vocab(r.vocab)
    load_seconds = time.perf_counter() - start

    def prefill(tokens):
        for i in range(0, len(tokens), 64):
            r.step(tokens[i : i + 64])

    def raw_tokens(s):
        b = s.encode()
        a = (n.I * 128)()
        k = n.tokenize(r.vocab, b, len(b), a, 128, False, False)
        assert 0 < k <= 128
        return list(a[:k])

    letters = [raw_tokens(s) for s in "ABCD"]
    assert all(len(t) == 1 for t in letters), letters
    letter_ids = np.array([t[0] for t in letters])
    tasks = []
    probes = []
    for i, q in enumerate(questions()[:4] if args.probe_only else questions()):
        r.clear()
        prefill(r.tokens(prompt(q["text"])))
        logits = r.logits()
        score = logits[letter_ids]
        predicted = int(score.argmax())
        tasks.append(
            {
                **q,
                "predicted": predicted,
                "correct": predicted == q["answer"],
                "letter_logits": score.tolist(),
                "native_top_token": int(logits.argmax()),
            }
        )
        if i < 4:
            probes.append(logits)
        if i % 8 == 7:
            print(args.label, "tasks", i + 1, flush=True)
    if args.probe_only:
        np.savez_compressed(
            ROOT / "results" / f"{args.label}-probes.npz", logits=probes
        )
        (ROOT / "results" / f"{args.label}-probe.json").write_text(
            json.dumps(
                {
                    "label": args.label,
                    "model_file": str(path),
                    "tasks": tasks,
                    "scope": "Four full-model CPU inference probes; deterministic logits saved.",
                },
                indent=2,
            )
        )
        r.close()
        print("Probe complete", args.label, flush=True)
        return
    nll = []
    for p in PASSAGES:
        r.clear()
        tokens = r.tokens(p)
        r.step(tokens[:1])
        for t in tokens[1:]:
            logits = r.logits().astype(np.float64)
            m = logits.max()
            nll.append(float(m + np.log(np.exp(logits - m).sum()) - logits[t]))
            r.step([t])
    runs = []
    for repeat in range(3):
        r.clear()
        prefill(r.tokens(prompt("Explain in simple terms what a CPU cache does.")))
        out = []
        durations = []
        for i in range(40):
            t = int(r.logits().argmax())
            out.append(t)
            start = time.perf_counter()
            r.step([t])
            durations.append(time.perf_counter() - start)
        runs.append(
            {
                "seconds": durations[8:],
                "tokens": out,
                "text": r.text(out),
                "tokens_per_second": 32 / sum(durations[8:]),
            }
        )
    mem = proc.memory_info()._asdict()
    model_size = n.bind("llama_model_size", C.c_uint64, [n.P])(r.model)
    info = {
        "label": args.label,
        "model_file": str(path),
        "file_bytes": path.stat().st_size,
        "sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest(),
        "loaded_tensor_bytes": int(model_size),
        "cpu_threads": 2,
        "gpu_layers": 0,
        "context_tokens": 512,
        "load_seconds": load_seconds,
        "memory_before_load": before,
        "memory_after_run": mem,
        "task_correct": sum(t["correct"] for t in tasks),
        "task_count": len(tasks),
        "tasks": tasks,
        "nll_token_count": len(nll),
        "mean_nll": float(np.mean(nll)),
        "perplexity": float(np.exp(np.mean(nll))),
        "runs": runs,
        "decode_tokens_per_second": 96 / sum(sum(x["seconds"]) for x in runs),
        "scope": "Native x86 CPU inference, 2 threads, no GPU offload. Small fixed smoke tasks and authored passages, not a broad quality benchmark. Peak working set includes this process and mapped data; not a Zynq footprint or enforced RAM cap.",
    }
    np.savez_compressed(ROOT / "results" / f"{args.label}-probes.npz", logits=probes)
    (ROOT / "results" / f"{args.label}-bench.json").write_text(
        json.dumps(info, indent=2), encoding="utf8"
    )
    print(
        args.label,
        info["task_correct"],
        info["perplexity"],
        info["decode_tokens_per_second"],
        mem,
        flush=True,
    )
    r.close()


if __name__ == "__main__":
    main()
