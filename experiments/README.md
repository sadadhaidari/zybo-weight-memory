# Run the experiments

Run these commands from the repository root. Install the [software dependencies](../software/README.md) first.

## Check the saved results

```shell
python experiments/verify_results.py
```

This reads [the original measurements](records/) and writes new summaries in `experiments/runs/analysis/`. It checks the bytes in slot 64, the RAM capacity, the USB timings, the Qwen outputs and the storage totals for both models. The [midterm desktop measurements](records/desktop/) include the raw and packed memory counters.

## Run Qwen on the PC with input weights from the Zybo

Build and program the [FPGA](../hardware/README.md), then build the [CPU runtime and Qwen archive](../software/README.md). Set `BOARD_CHANNEL` to the serial number of your board’s FTDI channel A. The following commands use PowerShell:

```powershell
$env:BOARD_CHANNEL = Read-Host 'FTDI channel A serial'
python experiments/stress_qwen.py software $env:BOARD_CHANNEL experiments/runs/measurements
python experiments/stress_qwen.py software $env:BOARD_CHANNEL experiments/runs/lookup --suite lookup
python experiments/queue_demo.py --serial $env:BOARD_CHANNEL
```

The PC runs Qwen twice. It first uses local input weights, then writes and reads the corresponding weights through FPGA RAM over USB. The scripts compare the bits of every next-token score. [stress_qwen.py](stress_qwen.py) contains the prompts. [queue_demo.py](queue_demo.py) prints both replies and times each path. To capture the demo as a video on Windows, install Pillow and FFmpeg and run [record_demo.py](record_demo.py).

## Run SmolLM2 and compare both models

```powershell
python experiments/fetch_smol.py
python experiments/verify_checkpoint.py
New-Item -ItemType Directory -Force experiments/runs/smol-cpu | Out-Null
python software/source/llama.cpp-391fac164/convert_hf_to_gguf.py experiments/runs/checkpoint --outfile experiments/runs/smol-cpu/SmolLM2-135M-BF16.gguf --outtype bf16
python experiments/smol_cpu.py experiments/runs/smol-cpu/SmolLM2-135M-BF16.gguf
python experiments/live_inference.py experiments/runs/smol-cpu --serial $env:BOARD_CHANNEL
```

For the storage comparison, write groups of 32 real weights into board RAM, read them back and count the bytes. The two commands below use the original checkpoints:

```powershell
python experiments/physical.py experiments/runs/checkpoint/model.safetensors --repo HuggingFaceTB/SmolLM2-135M --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --serial $env:BOARD_CHANNEL --out experiments/runs/smol
python experiments/physical.py software/official_bf16/model.safetensors-00001-of-00001.safetensors --repo Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --serial $env:BOARD_CHANNEL --out experiments/runs/qwen
python experiments/compare_models.py --smol experiments/runs/smol --qwen experiments/runs/qwen --cpu experiments/runs/smol-cpu --board-results experiments/runs/smol-board/live_results.json
```

The sampling script takes the first and last complete group in each eligible table and six groups spread between them when eight are available. The report uses Qwen’s language-model tables. The comparison script also gives the count when its vision tables are included.
