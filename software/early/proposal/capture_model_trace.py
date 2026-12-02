"""Download pinned public checkpoint and capture fixed prompt traces.

Run separately with research_requirements.txt. Offline replay uses only NumPy.
No custom repository code is trusted or executed.
"""

from pathlib import Path
import hashlib
import json
import urllib.request
import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from token_head import nibble_pack

ROOT = Path(__file__).resolve().parent
REVISION = "cf967c0a9a04383db6f7b1108d86b2962634b4ac"
MODEL = "EleutherAI/pythia-14m"
PROMPTS = [
    "A computer stores instructions and data in RAM. The processor",
    "To make a cup of tea, first heat the water. Then",
    "The student checked the circuit and found a loose wire. She",
    "A solar panel converts light into electrical power. At night",
    "Write a short explanation of how a cache helps a processor.",
    "The bus arrived late, so Sam decided to walk to school.",
    "A large language model predicts the next token from its input.",
    "The recipe calls for two cups of flour and one cup of milk.",
    "In a binary number, each bit represents a power of two.",
    "The doctor asked the patient to describe the pain and when it started.",
    "A robot needs sensors to detect obstacles before it moves.",
    "The meeting starts at ten. Please bring the revised budget.",
    "If a program repeatedly reads the same data, a cache can",
    "The children planted seeds and watered the soil each morning.",
    "Explain the difference between voltage and current in a simple circuit.",
    "The team compared the measured result with the expected result.",
]


def main():
    torch.set_num_threads(4)
    cache = ROOT / "research_model"
    cache.mkdir(exist_ok=True)
    names = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "model.safetensors",
        "README.md",
    ]
    hashes = {}
    for name in names:
        path = cache / name
        if not path.exists():
            print("Download", name, flush=True)
            urllib.request.urlretrieve(
                f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", path
            )
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    model = AutoModelForCausalLM.from_pretrained(
        cache, torch_dtype=torch.float32, trust_remote_code=False
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(cache, trust_remote_code=False)
    weights = model.get_output_embeddings().weight.detach().numpy().astype(np.float64)
    wg = weights.reshape(-1, 4, 32)
    ideal = np.maximum(np.max(np.abs(wg), axis=-1), 1e-20) / 127
    # Shared power-of-two unit; a positive uint16 multiplier per group.
    exponent = int(np.ceil(np.log2(ideal.max() / 65535)))
    unit = 2.0**exponent
    scales = np.maximum(1, np.ceil(ideal / unit)).astype(np.uint16)
    q = (
        np.rint(wg / (scales.astype(np.float64)[..., None] * unit))
        .clip(-127, 127)
        .astype(np.int16)
        .reshape(-1, 128)
    )
    traces = []
    float_tokens = []
    descriptions = []
    with torch.inference_mode():
        for pi, prompt in enumerate(PROMPTS):
            tokens = tokenizer(prompt, return_tensors="pt")
            states = model.gpt_neox(**tokens).last_hidden_state[0]
            # Four late teacher-forced positions per prompt: 64 total cases.
            for pos in range(len(states) - 4, len(states)):
                hidden = states[pos].numpy().astype(np.float64)
                input_scale = max(np.max(np.abs(hidden)) / 127, 1e-20)
                x = np.rint(hidden / input_scale).clip(-127, 127).astype(np.int8)
                traces.append(x)
                float_tokens.append(int(np.argmax(weights @ hidden)))
                descriptions.append(
                    {"prompt": pi, "position": pos, "input_scale": input_scale}
                )
    np.savez_compressed(
        ROOT / "head_fixture.npz",
        base=nibble_pack(q >> 4),
        corrections=nibble_pack(q & 15),
        scales=scales,
        sums=(q & 15).reshape(len(q), 8, 16).sum(axis=-1).astype(np.uint8),
        inputs=np.array(traces),
        floating_tokens=np.array(float_tokens, dtype=np.int32),
    )
    info = {
        "model": MODEL,
        "revision": REVISION,
        "license": "Apache-2.0",
        "files_sha256": hashes,
        "prompts": PROMPTS,
        "cases": descriptions,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "scale_unit_exponent": exponent,
        "scope": "64 teacher-forced output-head inputs, no generated sequence or task benchmark",
        "fixture_sha256": hashlib.sha256(
            (ROOT / "head_fixture.npz").read_bytes()
        ).hexdigest(),
    }
    (ROOT / "model_trace_manifest.json").write_text(json.dumps(info, indent=2))
    print("Saved 64 trained-model head inputs and packed head weights.", flush=True)


if __name__ == "__main__":
    main()
