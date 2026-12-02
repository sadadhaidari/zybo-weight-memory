# What we tried first

We first tried fetching extra weight bits only when a prediction needed them. Then we tried packing weights that had already been reduced to eight bits (Q8). Our Q8/Rice code restored every bit, but its live CPU test saved only about 1.3% of peak RAM and ran much slower. That led us to pack the exponents in the original BF16 weights. The final implementation is [one folder up](../README.md).

## Test the Q8 code without a model

After installing the Python dependencies from `../requirements.txt`, run this from this folder:

```powershell
python lossless_codec.py --self-test
```

`lossless_codec.py` implements the bitstream written and read by the original Q8 circuit. The self-test encodes and decodes random and repeated values, then checks that it rejects a truncated stream. `make_lossless_vectors.py` generates comparison inputs for the early RTL. `make_vectors.py` generates reference outputs for the earlier packed multiply circuit using the Q8, Q4, Q2 and mixed GGUFs and the activation trace described below.

## Run the older model comparisons

The source model was the Qwen Q8 model blob with SHA-256 `b709d81508a078a686961de6ca07a953b895d9b286c46e17f00fb267f4f2d297`. Our scripts look in the normal Ollama blob folder under your home directory. If that file is missing, [download this exact blob](https://registry.ollama.ai/v2/library/qwen3.5/blobs/sha256:b709d81508a078a686961de6ca07a953b895d9b286c46e17f00fb267f4f2d297) and give it the filename `sha256-` followed by its hash.

- Running `python lossless_codec.py` also compresses the full model and verifies the restored file. `standard_baseline.py` compares its size with Zstandard level 3. Install `zstandard` for that comparison.
- The Q8 inference experiment uses a text-only copy of the model. Under `models/`, name it `qwen3.5-2b-q8-copy.gguf`. We made this using the pinned runner's `llama-quantize.exe INPUT OUTPUT COPY 8`. Tests on Q4 and Q2 used `--allow-requantize` and types `Q4_0` or `Q2_0`. The mixed test used Q4 with Q2 overrides for the feed-forward down, gate and up weights. `bench_model.py` compares their model outputs and `diagnose_redundancy.py` samples the Q8 codes before choosing a new format.
- `runtime_test/` holds the Q8 CPU implementation. In that folder, run `.\build_runtime.ps1`, then `python prepare_archive.py`, and then `python bench_runtime.py --mode raw --tag raw-final --steps 3` and `python bench_runtime.py --mode compressed --tag compressed-final --steps 3`. The build script fetches the original pinned llama.cpp and Windows compiler, applies `patch_runtime.py` and builds our `rqc.cpp`. Its archive format differs from the later BF16 implementation. `compare_results.py` aggregates the historical run tags and `plot_results.py` plots the results with Matplotlib.

## Before the Q8 codec

`proposal/` contains the original adaptive-precision microbenchmark, seed sweep, trained-head capture, replay, and checks on when the lower weight bits could be skipped. Start with `python proposal/adaptive_precision_microbenchmark.py`. `proposal/capture_model_trace.py` downloads the pinned Pythia checkpoint and generates `head_fixture.npz` for the replay scripts.

`diagnostics/` contains the larger Qwen version of that experiment. `capture.py` uses the pinned Ollama libraries to record hidden states and prediction scores, `evaluate.py` replays them and `context_scale.py` times different prompt lengths. The plotting scripts read the saved results. Their weights and runtime are separate from the final project’s BF16 CPU and Zybo tests.
