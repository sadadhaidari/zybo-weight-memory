"""Replay longer Qwen sequences with physical Zybo embedding reads; save each condition."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
from paths import HARDWARE, SOFTWARE, RECORDS, RUNS
from board import Board, cmd


def workloads(runner):
    queue = ("At a ticket desk, people stand in a first-in, first-out queue. "
             "Initially Ada, Ben, and Cleo are waiting in that order. Dara joins at the back. "
             "One person is served. Eli joins. Two more people are served. "
             "Who is at the front now, and who is behind them? Answer in one sentence.\nAnswer:")
    code = ("Read the following Python code without running it. Track both the accumulator "
            "and the sequence of values it appends.\n"
            "values = [3, 8, 2, 7, 4]\nacc = 1\nkept = []\n"
            "for v in values:\n    if v % 2 == 0:\n        acc += v // 2\n"
            "    else:\n        acc -= 1\n    if acc >= 3:\n        kept.append(acc)\n"
            "print(acc, kept)\nWhat exactly is printed?\nAnswer:")
    first = ("A shipment ledger lists a destination for each crate. The entry for crate "
             "MIRA reads: special destination Cedar Harbor.\n")
    last = ("\nConsult the ledger above. Which destination was assigned to crate MIRA? "
            "Give only the destination.\nAnswer:")
    towns = ("Meadow Ridge", "Stone Bridge", "Lake Junction", "West Station", "Pine Market")
    ledger = first
    for i in range(1, 150):
        entry = f"Crate L{i:02d} goes to {towns[(i - 1) % len(towns)]}.\n"
        if len(runner.tokens(ledger + entry + last)) > 485:
            break
        ledger += entry
    return [("queue", queue, 16), ("code", code, 20), ("long_ledger", ledger + last, 24)]


def save_json(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def test_case(n, runner, board, weights, base, name, prompt, count, live_first=False):
    tokens = runner.tokens(prompt)
    assert len(tokens) + count - 1 <= 512
    rows = []
    received_prompt = []
    raw_hash, restored_hash = hashlib.sha256(), hashlib.sha256()

    def physical_embeddings(ids):
        vectors = []
        for token_id in ids:
            raw = weights[token_id].tobytes()
            t = perf_counter()
            received, stats = board.embedding(raw, base)
            stats["write_read_ms"] = (perf_counter() - t) * 1000
            stats["byte_mismatches"] = sum(a != b for a, b in zip(raw, received))
            assert len(received) == len(raw)
            stats["token_id"] = token_id
            rows.append(stats)
            raw_hash.update(raw)
            restored_hash.update(received)
            vectors.append(np.frombuffer(received, dtype="<u2"))
        return (np.stack(vectors).astype("<u4") << 16).view("<f4")

    def supplied(matrix, pos):
        length = len(matrix)
        fake_ids = (n.I * length)()
        batch = n.batch_one(fake_ids, length)
        batch.token = n.PI()
        positions = (n.I * (4 * length))(*(list(range(pos, pos + length)) * 4))
        batch.pos = positions
        batch.embd = matrix.ctypes.data_as(n.PF)
        flags = (C.c_int8 * length)(*([0] * (length - 1) + [1]))
        batch.logits = flags
        rc = n.decode(runner.ctx, batch)
        if rc:
            raise RuntimeError(f"External row decode failed with {rc}")
        n.sync(runner.ctx)
        return runner.logits()

    def replay(live):
        runner.clear()
        start = perf_counter()
        for pos in range(0, len(tokens), 32):
            chunk = tokens[pos:pos + 32]
            if live:
                matrix = physical_embeddings(chunk)
                received_prompt.append(matrix)
                current = supplied(matrix, pos)
            else:
                runner.step(chunk)
                current = runner.logits()
        first_ms = (perf_counter() - start) * 1000
        scores, generated = [current], [int(current.argmax())]
        for i in range(1, count):
            if live:
                current = supplied(physical_embeddings([generated[-1]]), len(tokens) + i - 1)
            else:
                runner.step([generated[-1]])
                current = runner.logits()
            scores.append(current)
            generated.append(int(current.argmax()))
        return np.stack(scores), generated, first_ms, (perf_counter() - start) * 1000

    if live_first:
        got, board_tokens, hw_first, hw_total = replay(True)
        ref, ref_tokens, ref_first, ref_total = replay(False)
    else:
        ref, ref_tokens, ref_first, ref_total = replay(False)
        got, board_tokens, hw_first, hw_total = replay(True)
    runner.clear()
    for i, matrix in enumerate(received_prompt):
        perturbed = matrix.copy()
        if i == len(received_prompt) - 1:
            perturbed[-1] *= -1
        control = supplied(perturbed, i * 32)
    control_changed = int(np.count_nonzero(got[0].view("<u4") != control.view("<u4")))
    matches = int(np.count_nonzero(got.view("<u4") == ref.view("<u4")))
    ordinary = sum(row["raw_bytes"] for row in rows)
    aligned = sum(row["payload_word_bytes"] for row in rows)
    directory = sum(row["descriptor_bytes"] for row in rows)
    durations = [row["write_read_ms"] for row in rows]
    result = dict(name=name, prompt=prompt, input_tokens=len(tokens), input_token_ids=tokens,
                  run_order="board then CPU" if live_first else "CPU then board",
                  generated_token_count=count, generated_tokens_equal=sum(a == b for a,b in zip(ref_tokens,board_tokens)),
                  reference_token_ids=ref_tokens, board_token_ids=board_tokens, generated_text=runner.text(board_tokens),
                  vocabulary=runner.n_vocab, compared_scores=int(ref.size), exact_scores=matches,
                  maximum_absolute_score_error=float(np.max(np.abs(ref-got))),
                  control_first_prediction_scores_changed=control_changed,
                  bytes_returned=ordinary, byte_mismatches=sum(row["byte_mismatches"] for row in rows),
                  embedding_rows=len(rows), weight_groups=sum(row["frames"] for row in rows),
                  ordinary_bytes=ordinary, aligned_payload_bytes=aligned, descriptor_bytes=directory,
                  total_stored_bytes=aligned+directory,
                  percent_fewer_stored_bytes=100*(ordinary-aligned-directory)/ordinary,
                  row_roundtrip_median_ms=float(np.median(durations)),
                  row_roundtrip_p95_ms=float(np.percentile(durations,95)),
                  ordinary_first_prediction_ms=ref_first, ordinary_total_ms=ref_total,
                  board_first_prediction_ms=hw_first, board_total_ms=hw_total,
                  scores_ref_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
                  scores_board_sha256=hashlib.sha256(got.tobytes()).hexdigest(),
                  embedding_source_sha256=raw_hash.hexdigest(), embedding_board_sha256=restored_hash.hexdigest(),
                  rows=rows)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runner", type=Path)
    parser.add_argument("serial")
    parser.add_argument("out", type=Path)
    parser.add_argument("--suite", choices=("stress","lookup"),default="stress")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import native_model as n
    from gguf_blocks import Model, TYPES
    TYPES[30] = ("BF16", 1, 2)
    model = Model(args.runner/"qwen3.5-2b-bf16.gguf")
    weights = model.data("token_embd.weight").view("<u2").reshape(-1,2048)
    manifest = json.loads((args.runner/"archive_manifest.json").read_text())
    base = next(t["exponent_base"] for t in manifest["tensors"] if t["name"] == "token_embd.weight")
    runner = n.Runner.__new__(n.Runner)
    mp = n.model_default()
    mp.n_gpu_layers=0; mp.load_mtp=False; mp.use_extra_bufts=False
    runner.model = n.load(os.fsencode(model.path), mp)
    if not runner.model: raise RuntimeError("Model failed to load")
    cp=n.ctx_default()
    cp.n_ctx=512; cp.n_batch=32; cp.n_ubatch=32; cp.n_threads=12; cp.n_threads_batch=12
    cp.offload_kqv=False; cp.op_offload=False
    runner.ctx=n.init(runner.model,cp)
    if not runner.ctx: raise RuntimeError("Context failed")
    runner.vocab=n.vocab_get(runner.model);runner.n_vocab=n.n_vocab(runner.vocab)
    if args.suite == "lookup":
        # Record the task, independently derived answer and scoring rule before running.
        updates=[("A4","BLUE"),("K7","RED"),("J2","AMBER"),("A4","RED"),
                 ("Z1","AMBER"),("K7","BLUE"),("J2","RED"),("X9","BLUE"),
                 ("Z1","BLUE"),("K7","AMBER"),("J2","BLUE"),("A4","BLUE")]
        expected=dict(updates)["K7"]
        prompt=("<|im_start|>system\nReturn only the requested uppercase color word.<|im_end|>\n"
                "<|im_start|>user\nA warehouse records color changes, oldest to newest. "
                "Each later entry replaces the earlier color for that same unit.\n"
                + "\n".join(f"{i:02}: {key} = {value}" for i,(key,value) in enumerate(updates,1))
                + "\nWhat is the final color of unit K7? Answer with the color only.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        cases=[("color_lookup",prompt,12),("color_lookup_repeat",prompt,12)]
        save_json(args.out/"predeclared_task.json",dict(prompt=prompt,expected=expected,
            scoring="The first alphabetic word after optional leading whitespace must equal AMBER, ignoring case.",
            generation="12 fixed greedy decisions; answer scoring uses the first word",repeats=2))
    else:
        cases=workloads(runner)
    settings=dict(model=model.path.name, tensor="token_embd.weight", exponent_base=base,
                  cpu_threads=12,gpu_layers=0,context=512,batch=32,ubatch=32,
                  greedy=True,early_stopping=False,evaluated_rows="every prompt row and each fed-back generated token; final prediction is not fed back",
                  storage="sum over repeated row transfers; each 4096-byte bank is reused",
                  timing="wall clock after model load; ordinary before board except reversed-order lookup repeat; no output display or negative-control time included",
                  row_timing="one whole USB/JTAG reset, write and read of 4096 embedding bytes; one observation per visited token position",
                  workload=[dict(name=k,input_tokens=len(runner.tokens(p)),outputs=c) for k,p,c in cases])
    save_json(args.out/"settings.json",settings)
    rows=[]
    try:
        with Board(args.serial) as board, (args.out/"metrics.txt").open("w",encoding="utf-8",buffering=1) as log:
            print("Qwen3.5-2B | Zybo Z7-20 live embedding round trips",file=log)
            signature=board.commands([cmd(11)])[0]
            assert signature==0x6005bf16
            print("Board project signature:",hex(signature),file=log)
            for index,(name,prompt,count) in enumerate(cases):
                print("Starting",name,len(runner.tokens(prompt)),"input tokens",flush=True)
                result=test_case(n,runner,board,weights,base,name,prompt,count,
                                 live_first=(args.suite=="lookup" and index==1))
                if args.suite=="lookup":
                    first=re.match(r"^\s*([A-Za-z]+)",result["generated_text"])
                    word=first.group(1).upper() if first else None
                    result.update(expected_answer=expected,first_word=word,answer_correct=word==expected)
                save_json(args.out/f"{index+1:02}-{name}.json",result)
                summary={k:v for k,v in result.items() if k not in {"rows","input_token_ids","reference_token_ids","board_token_ids"}}
                rows.append(summary)
                save_json(args.out/"summary.json",rows)
                print(f"{name}: {result['input_tokens']} input tokens | {result['generated_tokens_equal']}/{count} generated tokens matched | {result['exact_scores']:,}/{result['compared_scores']:,} exact scores | max error {result['maximum_absolute_score_error']:g}",file=log)
                print(f"  Embeddings: {result['embedding_rows']} rows | {result['byte_mismatches']} differing bytes | {result['ordinary_bytes']:,} original / {result['total_stored_bytes']:,} stored including the table.",file=log)
                print(f"  USB+board round trip per row: median {result['row_roundtrip_median_ms']:.2f} ms, 95th percentile {result['row_roundtrip_p95_ms']:.2f} ms.",file=log)
                print(f"  First prediction, CPU / board path: {result['ordinary_first_prediction_ms']:.0f} / {result['board_first_prediction_ms']:.0f} ms. Total: {result['ordinary_total_ms']:.0f} / {result['board_total_ms']:.0f} ms.",file=log)
                print(f"  Corrupted row: {result['control_first_prediction_scores_changed']:,} scores changed on first prediction.",file=log)
                if args.suite=="lookup":
                    print(f"  Ground truth {expected}; first answer word {word}; correct {word==expected}.",file=log)
                print("Finished",name,"exact",result["exact_scores"],"of",result["compared_scores"],flush=True)
                if result["byte_mismatches"] or not result["control_first_prediction_scores_changed"] or result["exact_scores"]!=result["compared_scores"]:
                    raise AssertionError(f"Parity/control mismatch on {name}; result preserved")
    finally:
        runner.close()

if __name__=="__main__":
    main()
