# Smaller RAM for the same AI model

A language model uses numbers called weights to predict the next piece of text. We changed how the computer stores those numbers. A circuit on a Zybo Z7-20 packs them when they enter memory and restores their original bits when they leave. The PC still runs the model.

## Why the weights fit

Each weight uses 16 bits. Eight of those bits hold its exponent, which sets its scale. In one Qwen input-table sample, 262,092 of 262,144 exponents (99.9802%) were between 109 and 123. Subtracting 109 turned them into numbers from 0 to 14. Two of those numbers fit in one byte. Code 15 means the original exponent follows. The sign and fraction stay unchanged. [Python packing code](screenshots/python-pack.png)

We first packed weights in Python and restored them in C++ on the PC. Then we built the same operation in Verilog and ran it in the board’s programmable hardware. [Vivado chip placement](screenshots/vivado-placement.png) · [Complete controller](screenshots/controller.png)

## Follow one group

1. **Write.** For group 64, exponents 121 and 120 became 12 and 11. Together their codes formed the byte `BC`. [Write path](screenshots/write-path.png) · [Encoder](screenshots/encoder.png)
2. **Store.** The group’s 32 weights needed 48 data bytes plus a four-byte lookup entry, down from 64 ordinary bytes. Its data occupied four-byte words 768 through 779. [RAM circuit](screenshots/ram.png) · [Board addresses](screenshots/ram-addresses.png)
3. **Read.** The decoder took the right half of `BC`, added 109 to 12 and restored exponent 121. All 64 original bytes came back. [Read path](screenshots/read-path.png) · [Decoder](screenshots/decoder.png) · [Matching readback fingerprints](screenshots/readback.png)

## What changed

| Experiment | Ordinary | Packed |
| --- | ---: | ---: |
| [Qwen peak physical RAM on the PC](screenshots/pc-memory.png) | 3.991 GB | 3.056 GB |
| [Qwen weight sample on the board](screenshots/qwen-batches.png) | 136,192 bytes | 110,768 bytes |
| [SmolLM2 weight sample on the board](screenshots/smollm-batches.png) | 139,264 bytes | 113,228 bytes |

The PC figures are medians from three uncapped runs. The board samples used eight evenly spaced groups per eligible weight table. We reused the same bank in batches. Packed totals include padding and lookup entries.

Qwen gave the same wrong queue answer both times. All 3,973,120 next-token scores matched. The PC took 1.92 seconds with local weights and 8.05 seconds fetching weights over USB. SmolLM2 continued “January, February, March, April,” with “May, June,” in both runs. [Qwen output](screenshots/qwen-output.png) · [Qwen timing](screenshots/qwen-timing.png) · [SmolLM2 output](screenshots/smollm-output.png)

In a separate capacity test, we built groups whose exponents were all 120. The same 4,096-byte data bank held 2,048 ordinary weights or 2,720 packed weights. Their lookup entries occupied 256 or 340 bytes in separate RAM. Running an entire larger model within one total memory budget remains an open experiment. [Bank-fill record](screenshots/capacity.png)
