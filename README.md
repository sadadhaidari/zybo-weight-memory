# Smaller RAM for the same AI model

A language model uses numbers called weights to predict the next piece of text. We changed how the computer stores those numbers. A circuit on a Zybo Z7-20 packs them when they enter memory and restores their original bits when they leave. The PC still runs the model.

## Code

| Folder | Start here |
| --- | --- |
| [software](software/) | [Python packs the weights](software/exponent_codec.py). [C++ restores them](software/rqc.cpp). The [runtime patch](software/llama-runtime.patch) connects this code to llama.cpp. |
| [hardware](hardware/) | The [encoder and decoder](hardware/bf16_codec.sv) connect to the [RAM controller](hardware/top.v). [Build it in Vivado](hardware/README.md) or [simulate it](hardware/sim/run.py). |
| [experiments](experiments/) | [Sample weights from both models](experiments/physical.py), [run Qwen with the board](experiments/stress_qwen.py), or [read the saved measurements](experiments/records/). |
| [screenshots](screenshots/) | See the circuit, RAM readback and model outputs from the presentation. |

To check the software from the repository root, run:

```shell
python -m pip install -r software/requirements.txt
python software/test_exponent_codec.py
python experiments/verify_results.py
```

The first test packs and unpacks weights. The second recalculates the results from saved board measurements. Both run without the FPGA or a model download. Each code folder includes instructions for running the original experiment.

## Why the weights fit

Each weight uses 16 bits. Eight of those bits hold its exponent, which sets its scale. In one Qwen input-table sample, 262,092 of 262,144 exponents (99.9802%) were between 109 and 123. Subtracting 109 turned them into numbers from 0 to 14. Two of those numbers fit in one byte. Code 15 means the original exponent follows. The sign and fraction stay unchanged. [Python packing code](screenshots/python-pack.png)

We first packed weights in Python and restored them in C++ on the PC. Then we built the same operation in Verilog and ran it in the board’s programmable hardware. [Vivado chip placement](screenshots/vivado-placement.png) · [Complete controller](screenshots/controller.png)

## Follow one group

**1. Python makes one byte.** A group is 32 neighboring weights. Each weight starts at two bytes, so one group starts at 64 bytes. We later wrote this group to slot number 64 on the Zybo. Count weight positions from zero. Weight 4 has exponent 121, so its code is `121 - 109 = 12` (hexadecimal `C`). Weight 20 gives `120 - 109 = 11` (hexadecimal `B`). For `j = 4`, the encoder puts 11 in the high four bits and 12 in the low four. The result is `12 | (11 << 4) = 188`, written `0xBC`. [Python source](software/exponent_codec.py#L34)

```python
out[pos + 32 + j] = codes[j] | (codes[j + 16] << 4)
```

**2. C++ reads it on the PC.** The loader copies the packed archive bytes into PC RAM. When the model asks for a row, `p` points to the current group. The first 32 bytes hold signs and fractions. C++ loads the next 16 code bytes starting at `p + 32`. The fifth byte in that load (lane 4) is `p[36]`, our `0xBC`. These are offsets from the start of this group.

| C++ operation on lane 4 | Result |
| --- | --- |
| Keep the low four bits: `0xBC & 15` | `12 + 109 = 121` for weight 4 |
| Shift right four bits and keep the low four: `(0xBC >> 4) & 15` | `11 + 109 = 120` for weight 20 |

**3. Follow the same byte in hardware.** In the board test, the group began at RAM word 768. Each word holds four bytes, so group byte 36 was the first byte of word `768 + 36 / 4 = 777`. The group used 48 data bytes plus four lookup bytes, down from 64 ordinary bytes. On read, the decoder put exponent 121 between weight 4’s saved sign (0) and fraction (92), producing `(0 << 15) | (121 << 7) | 92 = 0x3CDC`. All 64 original bytes came back. [Write path](screenshots/write-path.png) · [Encoder](screenshots/encoder.png) · [RAM circuit](screenshots/ram.png) · [Board addresses](screenshots/ram-addresses.png) · [Read path](screenshots/read-path.png) · [Decoder](screenshots/decoder.png) · [Matching readback fingerprints](screenshots/readback.png)

## What changed

| Experiment | Ordinary | Packed |
| --- | ---: | ---: |
| [Qwen peak physical RAM on the PC](screenshots/pc-memory.png) | 3.991 GB | 3.056 GB |
| [Qwen weight sample on the board](screenshots/qwen-batches.png) | 136,192 bytes | 110,768 bytes |
| [SmolLM2 weight sample on the board](screenshots/smollm-batches.png) | 139,264 bytes | 113,228 bytes |

The PC figures are medians from three uncapped runs. In each eligible table we picked the first and last groups and six groups spread between them. That gave us 8 × 32 = 256 weights per table. We reused the same bank in batches. Packed totals include padding and lookup entries.

Qwen gave the same wrong queue answer both times. All 3,973,120 next-token scores matched. The PC took 1.92 seconds with local weights and 8.05 seconds fetching weights over USB. SmolLM2 continued “January, February, March, April,” with “May, June,” in both runs. [Qwen output](screenshots/qwen-output.png) · [Qwen timing](screenshots/qwen-timing.png) · [SmolLM2 output](screenshots/smollm-output.png)

In a separate capacity test, we built groups whose exponents were all 120. The same 4,096-byte data bank held 2,048 ordinary weights or 2,720 packed weights. Their lookup entries occupied 256 or 340 bytes in separate RAM. Running an entire larger model within one total memory budget remains an open experiment. [Bank-fill record](screenshots/capacity.png)

<details>
<summary>More timing results</summary>

The PC ran Qwen in both cases. We timed each prompt twice, with ordinary input weights in PC memory and with restored weights supplied by the Zybo over USB.

| Prompt | PC memory | USB and Zybo | Next-token scores that matched exactly |
| --- | ---: | ---: | ---: |
| Ticket-desk queue | 1.917 s | 8.051 s | 3,973,120 |
| Python loop | 1.852 s | 11.896 s | 4,966,400 |
| Shipment ledger | 3.782 s | 42.039 s | 5,959,680 |

Inside the FPGA, ordinary groups took a median of 18 clock cycles to write and 33 to read. Packed groups took 14 and 27. A separate host test timed 64 addressed group reads returning 4,096 bytes over USB. Both median times rounded to 40.7 ms across five paired runs. Loading and checking the returned data were outside that interval.

</details>

## External references

<details>
<summary>Open the papers, model documentation and tool references</summary>

Huff-LLM and ZipServ directly informed the BF16 design. The earlier proposal studied ways to change precision and fetch fewer bits. Its papers explain that earlier direction.

### Direct prior work

- Patrick Yubeaton, Tareq Mahmoud, Shehab Naga, Pooria Taheri, Tianhua Xia, Arun George, Yasmein Khalil, Sai Qian Zhang, Siddharth Joshi, Chinmay Hegde, Siddharth Garg. *[Huff-LLM: End-to-End Lossless Compression for Efficient LLM Inference](https://arxiv.org/abs/2502.00922)*. arXiv:2502.00922, 2025. The accelerator keeps weights compressed until they reach the units that do arithmetic. This inspired our question about where to restore weights.

- Ruibo Fan, Xiangrui Yu, Xinglin Pan, Zeyu Li, Weile Luo, Qiang Wang, Wei Wang, Xiaowen Chu. *[ZipServ: Fast and Memory-Efficient LLM Inference with Hardware-Aware Lossless Compression](https://arxiv.org/abs/2603.17435)*. ASPLOS 2026, 2026. The GPU reconstructs weights while it multiplies them. Its placement of decoding helped frame our alternative placement beside RAM.

### Earlier proposal

- Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, Song Han. *[AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration](https://proceedings.mlsys.org/paper_files/paper/2024/file/42a452cbafa9dd64e9ba4aa95cc1ef21-Paper-Conference.pdf)*. MLSys 2024, 2024. Uses information about model inputs to protect important weights when rounding numbers to lower precision.

- Hanrui Wang, Zhekai Zhang, Song Han. *[SpAtten: Efficient Sparse Attention Architecture with Cascade Token and Head Pruning](https://hanlab.mit.edu/projects/spatten)*. IEEE HPCA 2021, 2021. Fetches more bits when its attention calculation needs them. This was a precedent for fetching precision in stages.

- Gunho Park, Jeongin Bae, Beomseok Kwon, Byeongwook Kim, Se Jung Kwon, Dongsoo Lee. *[AnyBCQ: Hardware Efficient Flexible Binary-Coded Quantization for Multi-Precision LLMs](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ca9eaef07eca2a50fc626cb929617b1c-Abstract-Conference.html)*. ICLR 2026, 2026. Uses a flexible binary encoding to support several weight precisions on the same hardware.

- Yu Luo, Bo Dong, Wenhua Cheng, Haihao Shen. *[Recurrent Residual Quantization: A Progressive Multi-Precision Representation for LLMs](https://arxiv.org/abs/2608.04048)*. arXiv:2608.04048, 2026. Represents weights with successive corrections so different numbers of bits can be used.

- Fangxin Liu, Zongwu Wang, Jinhong Xia, Junping Zhao, Shouren Zhao, Jinjin Li, Jian Liu, Li Jiang, Haibing Guan. *[FlexQuant: A Flexible and Efficient Dynamic Precision Switching Framework for LLM Quantization](https://aclanthology.org/2025.findings-emnlp.221/)*. Findings of EMNLP 2025, 2025. Studies changing the weight precision of an LLM while it runs.

- Rui Xie, Asad Ul Haq, Linsen Ma, Yunhua Fang, Zirak Burzin Engineer, Liu Liu, Tong Zhang. *[Reimagining Memory Access for LLM Inference: Compression-Aware Memory Controller Design](https://arxiv.org/abs/2503.18869)*. arXiv:2503.18869, 2025. Places compression support in the memory controller. The earlier proposal cited it when discussing physical memory traffic.

- Dean Calver. *[Runtime-Certified Bounded-Error Quantized Attention](https://arxiv.org/abs/2605.20868)*. arXiv:2605.20868, 2026. Studies bounding the error of a quantized attention calculation while it runs.

- Wenjie Li, Aokun Hu, Ningyi Xu, Guanghui He. *[Quantization and Hardware Architecture Co-Design for Matrix-Vector Multiplications of Large Language Models](https://doi.org/10.1109/TCSI.2024.3350661)*. IEEE Transactions on Circuits and Systems I, 2024. Designs low-precision arithmetic together with the hardware that multiplies matrices by vectors.

- Yu Zhang, Mingzi Wang, Lancheng Zou, Wulong Liu, Hui-Ling Zhen, Mingxuan Yuan, Bei Yu. *[MixPE: Quantization and Hardware Co-design for Efficient LLM Inference](https://arxiv.org/abs/2411.16158)*. arXiv:2411.16158, 2024. Moves rescaling out of a repeated multiplication step in a mixed-precision processing unit.

- Xilong Xie, Liang Wang, Limin Xiao, Meng Han, Lin Sun, Shuai Zheng, Xiangrong Xu. *[FineQ: Software-Hardware Co-Design for Low-Bit Fine-Grained Mixed-Precision Quantization of LLMs](https://arxiv.org/abs/2504.19746)*. arXiv:2504.19746, 2025. Studies the format and hardware layout of weight groups stored at different precisions.

- Byeori Kim, Changhun Lee, Gwangsun Kim, Eunhyeok Park. *[Cost-Effective Extension of DRAM-PIM for Group-Wise LLM Quantization](https://doi.org/10.1109/LCA.2025.3532682)*. IEEE Computer Architecture Letters, 2025. Studies how group scaling changes hardware that computes inside memory.

- Shulin Zeng, Jun Liu, Guohao Dai, Xinhao Yang, Tianyu Fu, Hongyi Wang, Wenheng Ma, Hanbo Sun, Shiyao Li, Zixiao Huang, Yadong Dai, Jintao Li, Zehao Wang, Ruoyu Zhang, Kairui Wen, Xuefei Ning, Yu Wang. *[FlightLLM: Efficient Large Language Model Inference with a Complete Mapping Flow on FPGAs](https://arxiv.org/abs/2401.03868)*. ACM/SIGDA FPGA 2024, 2024. Maps language-model inference to FPGAs. It gave the earlier proposal a hardware mapping comparison.

- Tianqi Zhang, Flavio Ponzina, Tajana Rosing. *[FaTRQ: Tiered Residual Quantization for LLM Vector Search in Far-Memory-Aware ANNS Systems](https://arxiv.org/abs/2601.09985)*. arXiv:2601.09985, 2026. Reads extra precision for selected vector-search candidates, an example of staged refinement outside the final weight codec.

- Yaman Umuroglu, Lahiru Rasnayake, Magnus Själander. *[BISMO: A Scalable Bit-Serial Matrix Multiplication Overlay for Reconfigurable Computing](https://arxiv.org/abs/1806.08862)*. FPL 2018, 2018. Implements bit-serial matrix multiplication on an FPGA. The earlier proposal cited it for arithmetic that can use fewer bits.

### Models, CPU runtime and measurement

- Qwen Team. *[Qwen3.5-2B, revision 15852e8](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)*. First BF16 model and tokenizer.

- Hugging Face / HuggingFaceTB. *[SmolLM2-135M, revision 93efa2f](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)*. Second BF16 model and tokenizer.

- ggml-org and contributors. *[llama.cpp, revision 391fac164](https://github.com/ggml-org/llama.cpp/tree/391fac16460f15233a7740550d858ac96df3419d)*. Provides the CPU inference engine, model file converter and numerical operations.

- ggml-org and contributors. *[llama.h](https://github.com/ggml-org/llama.cpp/blob/391fac16460f15233a7740550d858ac96df3419d/include/llama.h)*. Source for the native model interface.

- ggml-org and contributors. *[gguf-py](https://github.com/ggml-org/llama.cpp/tree/391fac16460f15233a7740550d858ac96df3419d/gguf-py)*. GGUF file format implementation and conversion.

- ggml-org and contributors. *[ggml.h](https://github.com/ggml-org/llama.cpp/blob/391fac16460f15233a7740550d858ac96df3419d/ggml/include/ggml.h)*. Tensor types and their interfaces.

- ggml-org and contributors. *[ggml-common.h](https://github.com/ggml-org/llama.cpp/blob/391fac16460f15233a7740550d858ac96df3419d/ggml/src/ggml-common.h)*. Layout of weight blocks.

- Microsoft. *[JOBOBJECT_EXTENDED_LIMIT_INFORMATION](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information)*. Extended job structure used in the chosen process memory limit.

- Microsoft. *[JOBOBJECT_BASIC_LIMIT_INFORMATION](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_basic_limit_information)*. Defines the flags for a process memory limit.

- Microsoft. *[IO_COUNTERS](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-io_counters)*. Counter fields needed for the Windows structure layout.

- Intel. *[Intrinsics Guide](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html)*. AVX2 CPU instructions used for vector row decoding.

### FPGA board, HDL and build tools

- Digilent. *[Zybo Z7 Board Reference Manual, rev. B (2018)](https://digilent.com/reference/_media/reference/programmable-logic/zybo-z7/zybo-z7_rm.pdf)*. Board specifications and system clock.

- Digilent. *[Zybo Z7 product page and board photograph](https://digilent.com/shop/zybo-z7-zynq-7000-arm-fpga-soc-development-board/)*. Source of the board photograph.

- Digilent. *[Zybo-Z7-Master.xdc](https://github.com/Digilent/digilent-xdc/blob/master/Zybo-Z7-Master.xdc)*. Pin and board clock constraints.

- AMD. *[Vivado Design Suite User Guide: Implementation (UG904)](https://docs.amd.com/r/en-US/ug904-vivado-implementation)*. Place-and-route documentation. The final project used Vivado 2026.2.

- AMD. *[BSCANE2, 7 Series Libraries Guide (UG953)](https://docs.amd.com/r/2023.1-English/ug953-vivado-7series-libraries/BSCANE2)*. Documents the FPGA boundary-scan component used for the USB/JTAG interface.

- openXC7 toolchain release maintainers. *[Windows openXC7 release, November 19, 2026](https://github.com/cavearr/toolchain-openxc7-releases/releases/tag/2026-11-19)*. Toolchain used for the earlier board build.

- YosysHQ. *[OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build)*. Open-source suite used in earlier circuit tests.

- YosysHQ. *[synth_xilinx](https://yosyshq.readthedocs.io/projects/yosys/en/latest/cmd/synth_xilinx.html)*. Maps RTL onto Xilinx FPGA resources.

- Icarus Verilog contributors. *[Icarus Verilog](https://steveicarus.github.io/iverilog/)*. Verilog simulation used for the midterm circuit.

- Kitware. *[CMake documentation](https://cmake.org/documentation/)*. Build system for the CPU implementation.

### Earlier proposal, test artifacts and illustrative chip layout

- EleutherAI. *[Pythia-14m](https://huggingface.co/EleutherAI/pythia-14m)*. Test weights in the earlier staged-precision investigation.

- Brian Naughton. *[Certified Inference](https://github.com/brian-naughton/certified-inference)*. Related code about certifying next-token decisions, cited in the earlier proposal.

- Ollama and Qwen. *[Qwen3.5:2b, Q8 model listing](https://ollama.com/library/qwen3.5:2b)*. Q8 weights used in an earlier precision experiment.

- ggml-org and contributors. *[Qwen3.5 model graph](https://github.com/ggml-org/llama.cpp/blob/391fac16460f15233a7740550d858ac96df3419d/src/models/qwen35.cpp)*. Earlier native test used this model graph.

- ggml-org and contributors. *[llama.cpp quantize](https://github.com/ggml-org/llama.cpp/blob/391fac16460f15233a7740550d858ac96df3419d/tools/quantize/README.md)*. Earlier reference for file formats and quantization.

- The OpenROAD Project. *[Sky130HD platform for OpenROAD Flow Scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/2ad285f9e2d80d1ead74e5ac90c0c4c018e2924f/flow/platforms/sky130hd)*. Platform for the earlier illustrative silicon placement.

- Berkeley Substrate. *[SRAM22 Sky130 macros, 1024 by 32](https://github.com/ucb-substrate/sram22_sky130_macros/tree/de0a9a7cdabf941c807a5ab35864f80d97fccfea/sram22_1024x32m8w8)*. Memory macro for the earlier illustrative chip layout.

- SkyWater PDK contributors. *[Sky130 high-density NAND2 cell](https://github.com/google/skywater-pdk-libs-sky130_fd_sc_hd/tree/main/cells/nand2)*. Standard-cell drawing shown in earlier presentation figures.

### Presentation review method

- Joanna K. Garner and Michael Alley. *[How the Design of Presentation Slides Affects Audience Comprehension: A Case for the Assertion–Evidence Approach (2013)](https://pure.psu.edu/en/publications/how-the-design-of-presentation-slides-affects-audience-comprehens/)*. Used for the audience-comprehension review of the slides.

- Penn State Engineering. *[Guidelines for Assertion–Evidence Slides](https://writing.engr.psu.edu/guidelines_AE_slides.pdf)*. Used for reviewing headlines, visual evidence and projection readability.

</details>
