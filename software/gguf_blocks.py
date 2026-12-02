"""Read GGUF metadata and packed blocks, including pinned runner type Q2_0=42."""

from pathlib import Path
import struct, math, json
import numpy as np

TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    8: ("Q8_0", 32, 34),
    30: ("BF16", 1, 2),
    42: ("Q2_0", 64, 18),
}


class Model:
    def __init__(self, path):
        self.path = Path(path)
        self.f = self.path.open("rb")
        assert self.f.read(4) == b"GGUF"
        assert self.num("I") == 3
        nt, nkv = self.num("Q"), self.num("Q")
        self.meta = {}
        for _ in range(nkv):
            key = self.string()
            t = self.num("I")
            self.meta[key] = self.value(t)
        self.tensors = {}
        for _ in range(nt):
            name = self.string()
            dims = [self.num("Q") for _ in range(self.num("I"))]
            typ = self.num("I")
            offset = self.num("Q")
            count = math.prod(dims)
            if typ not in TYPES:
                raise ValueError(f"Unsupported type {typ}: {name}")
            label, bs, bbytes = TYPES[typ]
            assert count % bs == 0
            self.tensors[name] = {
                "name": name,
                "dims": dims,
                "type": typ,
                "type_name": label,
                "count": count,
                "offset": offset,
                "bytes": count // bs * bbytes,
            }
        align = self.meta.get("general.alignment", 32)
        self.data_start = (self.f.tell() + align - 1) // align * align
        self.mapping = np.memmap(self.path, mode="r", dtype=np.uint8)
        for t in self.tensors.values():
            assert self.data_start + t["offset"] + t["bytes"] <= len(self.mapping)

    def num(self, fmt):
        return struct.unpack("<" + fmt, self.f.read(struct.calcsize("<" + fmt)))[0]

    def string(self):
        return self.f.read(self.num("Q")).decode("utf8")

    def value(self, t):
        formats = {
            0: "B",
            1: "b",
            2: "H",
            3: "h",
            4: "I",
            5: "i",
            6: "f",
            7: "?",
            10: "Q",
            11: "q",
            12: "d",
        }
        if t in formats:
            return self.num(formats[t])
        if t == 8:
            return self.string()
        if t == 9:
            subtype = self.num("I")
            count = self.num("Q")
            return [self.value(subtype) for _ in range(count)]
        raise ValueError(t)

    def data(self, name):
        t = self.tensors[name]
        start = self.data_start + t["offset"]
        return self.mapping[start : start + t["bytes"]]

    def blocks(self, name):
        t = self.tensors[name]
        return self.data(name).reshape(-1, TYPES[t["type"]][2])


def decode(raw, typ):
    d = float(np.frombuffer(bytes(raw[:2]), dtype="<f2")[0])
    b = np.frombuffer(bytes(raw[2:]), dtype=np.uint8)
    if typ == 8:
        q = b.view(np.int8).astype(np.int32)
    elif typ == 2:
        q = np.concatenate([b & 15, b >> 4]).astype(np.int32) - 8
    elif typ == 42:
        q = ((b[:, None] >> np.array([0, 2, 4, 6])) & 3).reshape(-1).astype(
            np.int32
        ) - 1
    else:
        raise ValueError(typ)
    return q, d


def inventory():
    root = Path(__file__).resolve().parent / "early"
    (root / "results").mkdir(exist_ok=True)
    source = (
        Path.home()
        / ".ollama/models/blobs/sha256-b709d81508a078a686961de6ca07a953b895d9b286c46e17f00fb267f4f2d297"
    )
    result = {}
    for label, path in [("original", source)] + [
        (p.stem, p) for p in sorted((root / "models").glob("*.gguf"))
    ]:
        m = Model(path)
        types = {}
        active = 0
        for t in m.tensors.values():
            types[t["type_name"]] = types.get(t["type_name"], 0) + t["bytes"]
            if (
                not t["name"].startswith("v.")
                and not t["name"].startswith("mm.")
                and not t["name"].startswith("blk.24.")
            ):
                active += t["bytes"]
        result[label] = {
            "file_bytes": path.stat().st_size,
            "tensor_bytes": sum(t["bytes"] for t in m.tensors.values()),
            "active_text_tensor_bytes": active,
            "tensor_count": len(m.tensors),
            "types": types,
            "tensors": list(m.tensors.values()),
        }
        print(label, path.stat().st_size, types, len(m.tensors))
    orig = {t["name"] for t in result["original"]["tensors"]}
    copy = {t["name"] for t in result["qwen3.5-2b-q8-copy"]["tensors"]}
    result["copy_omitted_tensors"] = sorted(orig - copy)
    (root / "results/model_inventory.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    inventory()
