# Software

`exponent_codec.py` gives each common exponent a four-bit code. `prepare_exponent_archive.py` packs model weights before loading and records where each row begins. When the CPU requests a row, `rqc.cpp` restores its original bits. `llama-runtime.patch` connects the decoder to the model loader, row lookup and matrix multiplication in llama.cpp.

[The earlier experiments](early/README.md) explain why we switched from our first Q8 weight code to BF16 exponents.

## Test the Python codec

From this folder with Python 3.12 or newer:

```powershell
python -m pip install -r requirements.txt
python test_exponent_codec.py
```

The tests include every possible 16-bit input and rows that stay raw. They work without a model or board.

## Build the CPU version

We used Windows x64, an AVX2 CPU, Git, CMake, Ninja and MinGW g++ (w64devkit 2.10.1). Put the compiler tools on PATH, or pass `-CompilerBin` with their directory.

```powershell
.\build_cpu.ps1
```

The script downloads [llama.cpp revision 391fac164](https://github.com/ggml-org/llama.cpp/tree/391fac16460f15233a7740550d858ac96df3419d), checks the source ZIP against its recorded SHA-256, applies our patch, and compiles the CPU libraries and two native tests. It runs `test_native.exe` and records the new library hashes in `build/manifest.json`. Keep the compiler tools on PATH while running the programs.

## Convert and pack Qwen

Use the [pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc). The fetcher verifies the publisher's weight hash. The converter comes with the source fetched above. It produces the text model used in both runs, omitting vision and extra prediction components. The model files take several GB. `runner-version.json` lists the expected GGUF and archive hashes from the experiment.

```powershell
python -m pip install torch==2.14.1 transformers==4.57.1 gguf==0.19.0 sentencepiece
python fetch_checkpoint.py
python source/llama.cpp-391fac164/convert_hf_to_gguf.py official_bf16 --outfile qwen3.5-2b-bf16.gguf --outtype bf16 --no-nextn
python prepare_exponent_archive.py
.\build\bin\validate_native.exe qwen3.5-2b-bf16.gguf weights.rqr
```

The packer writes `weights.rqr` and `archive_manifest.json`. The native validator reads each row back and compares every byte against the original GGUF. The same packer accepts `--model path/to/model.gguf --out output-folder` for another model.

## Compare raw and packed inference

```powershell
python bench_runtime.py --mode raw --threads 12 --steps 32 --tag raw
python bench_runtime.py --mode compressed --threads 12 --steps 32 --tag packed
python -c "import numpy as np; a=np.load('raw-logits.npz')['logits']; b=np.load('packed-logits.npz')['logits']; assert np.array_equal(a.view('u4'), b.view('u4')); print(a.size, 'scores matched')"
```

Each command starts a new process and writes its timing, Windows RAM counters, inputs and outputs to a tagged JSON file. To change the model or supply a prompt, use `--model`, `--out` and `--prompt`. Put the matching `weights.rqr` in that output folder. For the Windows allocation-cap test, add `--memory-limit 4500000000` to each command. The cap applies to private committed allocations; the reported peak working set measures resident RAM.

`run_final_evidence.py` runs the original three paired trials, longer prompt, thread-count comparisons and cap test. Its cap check expects the outcome on the measured machine. `--with-stock` adds the optional original Ollama baseline and checks its installed library hashes. The byte-exact comparison uses the two modes in the same patched runtime.

## Other checks

- `python test_archive_loader.py` checks rollback on incomplete or malformed archives after the Qwen model and archive exist.
- `python make_native_fixture.py` creates a GGUF and packed archive covering all 65,536 16-bit patterns. Compare them with `.\build\bin\validate_native.exe patterns.gguf patterns.rqr`.
- `python make_rtl_vectors.py` reads `qwen3.5-2b-bf16.gguf` and `archive_manifest.json` in this folder. It writes `vectors.txt` for the FPGA simulation and `rtl_vector_manifest.json` with its counts and hash.
