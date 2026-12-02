"""Read and verify the live Zybo memory controller over the existing USB/JTAG interface."""
import csv
import hashlib
import json
import struct
import sys
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from paths import HARDWARE, SOFTWARE, RECORDS, RUNS
from board import Board, cmd
from verify_board import reference


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read_checkpoint(path):
    with path.open("rb") as f:
        header_size, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_size))
    header.pop("__metadata__", None)
    data = np.memmap(path, dtype="u1", mode="r", offset=8 + header_size)
    return {k: data[slice(*v["data_offsets"])].view("<u2").reshape(v["shape"])
            for k, v in header.items() if v["dtype"] == "BF16"}


def best_base(tensor):
    counts = np.zeros(256, dtype=np.int64)
    flat = tensor.reshape(-1)
    for pos in range(0, flat.size, 1 << 19):
        counts += np.bincount((flat[pos:pos+(1<<19)] >> 7) & 255, minlength=256)
    return int(np.argmax(np.convolve(counts, np.ones(15, dtype=np.int64), "valid")))


@contextmanager
def preserved_board(serial, folder):
    with Board(serial) as board:
        initial = board.commands([cmd(6)])[0]
        if initial & 1 << 18:
            raise RuntimeError(f"Prior board run left an active error, status {initial:#x}")
        groups = []
        for slot in range(initial >> 11):
            descriptor = board.commands([cmd(8, slot)])[0]
            raw, _ = board.get(slot)
            groups.append(dict(base=(descriptor >> 17) & 255, data=raw.hex(),
                               descriptor=descriptor))
        save(folder / "prior_volatile_bank.json", dict(status=initial, groups=groups))
        try:
            yield board
        finally:
            board.commands([cmd(7)])
            for i, group in enumerate(groups):
                board.put(bytes.fromhex(group["data"]), group["base"])
                if board.commands([cmd(8, i)])[0] != group["descriptor"]:
                    raise RuntimeError("Prior volatile bank restoration failed")
            if board.commands([cmd(6)])[0] != initial or any(
                board.get(i)[0].hex() != g["data"] for i, g in enumerate(groups)
            ):
                raise RuntimeError("Prior board contents did not verify after restoration")


def raw_control_base(raw):
    # Three nonoverlapping windows suffice: at most two could hold 16 of 32 exponents.
    return next(base for base in (0, 32, 64) if reference(raw, base)[1])


def check_bank(board, items):
    """Items contain 64 source bytes and one exponent base each. Returns the actual board data."""
    board.commands([cmd(7)])
    offset = 0
    expected = bytearray()
    results = []
    for slot, (raw, base) in enumerate(items):
        payload, raw_mode = reference(raw, base)
        board.put(raw, base)
        desc, write_cycles = board.commands([cmd(8, slot), cmd(9)])
        length, start = (desc >> 10) & 127, desc & 1023
        if desc != (offset | (len(payload) << 10) | (base << 17) | (raw_mode << 25)):
            raise AssertionError(f"Slot {slot} descriptor: {desc:#010x}")
        aligned = (length + 3) // 4 * 4
        expected.extend(payload.ljust(aligned, b"\0"))
        results.append(dict(descriptor=f"{desc:08x}", start_word=start, payload_bytes=length,
                            aligned_bytes=aligned, directory_bytes=4, raw_mode=(desc>>25)&1,
                            write_cycles=write_cycles))
        offset += aligned // 4
    status = board.commands([cmd(6)])[0]
    if status != ((len(items) << 11) | offset):
        raise AssertionError(f"Bank status {status:#x}")
    words = board.commands([cmd(5, index) for index in range(offset)])
    if struct.pack(f"<{offset}I", *words) != expected:
        raise AssertionError("Direct physical payload RAM differs from byte oracle")
    for index in reversed(range(len(items))):
        back, ticks = board.get(index)
        if back != items[index][0]:
            raise AssertionError(f"Incorrect decoded BF16 weight, slot {index}")
        results[index].update(read_cycles=ticks, restored=back)
    if board.commands([cmd(6)])[0] != status:
        raise AssertionError("Controller error after readback")
    return results


def run(checkpoint, repo, revision, serial, per_tensor, out, base_file=None):
    out.mkdir(parents=True, exist_ok=True)
    tensors = read_checkpoint(checkpoint)
    sample = []
    bases = json.loads(base_file.read_text()) if base_file else {}
    for name, tensor in sorted(tensors.items()):
        flat = tensor.reshape(-1)
        count = flat.size // 32
        if not count:
            continue
        base = int(bases[name]) if name in bases else best_base(tensor)
        for i in np.linspace(0, count - 1, min(per_tensor, count), dtype=np.int64):
            sample.append((name, int(i), flat[i*32:(i+1)*32].tobytes(), base))
    if not sample:
        raise ValueError("No complete BF16 groups")
    sampled_tensors = len({name for name, *_ in sample})
    print(f"{len(sample)} groups drawn from {sampled_tensors} BF16 tensors", flush=True)
    with checkpoint.open("rb") as source:
        checkpoint_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    summary = dict(model=repo, revision=revision, checkpoint=checkpoint.name,
                   checkpoint_sha256=checkpoint_sha256,
                   physical_device="Digilent Zybo Z7-20, XC7Z020, USB/JTAG USER1",
                   utc=datetime.now(timezone.utc).isoformat(), 
                   sampling=f"Up to {per_tensor} equally spaced complete groups per BF16 tensor, including both ends",
                   base_selection="Per tensor, maximize the weight count in 15 consecutive exponent values. Smallest tied base wins.",
                   compared_bits_per_condition=len(sample)*512, tensors=sampled_tensors,
                   checkpoint_bf16_tensors=len(tensors), excluded_tensors_smaller_than_32=len(tensors)-sampled_tensors,
                   groups=len(sample), weights=len(sample)*32, ordinary_bytes=len(sample)*64,
                   directory_bytes_per_group=4, physical_bank_payload_capacity=4096,
                   reuse="Independent batches of up to 64 groups, with the payload bank reused.",
                   modes={})
    records = []
    with preserved_board(serial, out) as b:
        summary["project_signature"] = f"{b.commands([cmd(11)])[0]:#010x}"
        for mode in ("packed", "same_controller_raw"):
            rows = []
            counts = Counter()
            source_hash, received_hash = hashlib.sha256(), hashlib.sha256()
            elapsed = perf_counter()
            for start in range(0, len(sample), 64):
                batch = sample[start:start+64]
                items = [(raw, base if mode=="packed" else raw_control_base(raw))
                         for _, _, raw, base in batch]
                results = check_bank(b, items)
                for i, row in enumerate(results):
                    name, idx, raw, _ = batch[i]
                    back = row.pop("restored")
                    source_hash.update(raw)
                    received_hash.update(back)
                    counts.update({field:row[field] for field in
                                   ("payload_bytes","aligned_bytes","directory_bytes","raw_mode")})
                    label = dict(mode=mode, tensor=name, checkpoint_group=idx, bank_batch=start//64,
                                 slot=i, exponent_base=items[i][1])
                    rows.append({**label, **row})
            total = counts["aligned_bytes"] + counts["directory_bytes"]
            summary["modes"][mode] = dict(
                **counts, stored_bytes=total, bytes_saved_vs_ordinary=len(sample)*64-total,
                decoded_mismatched_bits=0, source_sha256=source_hash.hexdigest(),
                readback_sha256=received_hash.hexdigest(), duration_seconds=round(perf_counter()-elapsed,3),
                measured_write_cycles=dict(sorted(Counter(r["write_cycles"] for r in rows).items())),
                measured_read_cycles=dict(sorted(Counter(r["read_cycles"] for r in rows).items())))
            records.extend(rows)
            print(mode, summary["modes"][mode], flush=True)
    summary["prior_bank_restored_and_verified"] = True
    with (out / "physical_groups.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    save(out / "physical_results.json", summary)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--per-tensor", type=int, default=8)
    parser.add_argument("--bases", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    run(a.checkpoint, a.repo, a.revision, a.serial, a.per_tensor, a.out, a.bases)
