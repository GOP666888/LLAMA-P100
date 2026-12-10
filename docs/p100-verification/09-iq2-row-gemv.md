# IQ2 row-layout MMVQ for small-K expert down projections

Date: 2026-12-09, single Tesla P100-PCIE-16GB (cc 6.0), CUDA 12.9.86, `CMAKE_CUDA_ARCHITECTURES=60`.

Model: `Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`, `-sm layer -fa on -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd.weight=CPU -b 512 -ub 512 -t 4 -ngl 99`.

## Problem

Batch-1 MoE decode uses `mul_mat_vec_q` with `ids` (the dedicated `mul_mat_vec_q_moe` kernel only runs for more than one column). The kernel maps eight threads to one 256-value weight block, each thread taking one 32-value group (`kqs = 0,2,...,14`), and splits the K blocks over `nwarps*32` threads.

On P100 there is no DP4A table entry (`cc 6.0 < GGML_CUDA_CC_DP4A`), so the generic table is used with `nwarps = 4`. For the expert down projections `K = 512`, a row has only two 256-value blocks, so only 2 of the 8 K groups have work: 48 of 64 threads per row idle, and the block reads 148 bytes per row (`block_iq2_xs`).

Tensor mix of this GGUF (from GGUF metadata):

| type | shape | tensors | role |
|---|---|---|---|
| IQ2_XXS | 2048 x 512 x 256 | 48 | gate/up, 24 layers |
| IQ2_XS | 512 x 2048 x 256 | 24 | down, 24 layers |
| IQ2_XS | 2048 x 512 x 256 | 16 | gate/up, 8 layers |
| IQ2_S | 2048 x 512 x 256 | 16 | gate/up, 8 layers |
| IQ2_S | 512 x 2048 x 256 | 8 | down, 8 layers |
| IQ3_XXS | 512 x 2048 x 256 | 8 | down, 8 layers |

## Microbench

`D:\llama\microbench-iq2\iq2_gemv_bench.cu`. It uses the real block layouts and grid tables and the real `vec_dot_iq2_*`, with 256 experts so each launch streams about 70 MB (above the 4 MB L2), plus a sparse mode: `grid.y = 8` like one token, 32 launches with rotating expert ids so each launch sees cold weights. Outputs of every layout are compared against the split-K reference; the tested row/split variants match exactly.

Sparse mode, ms per launch, IQ2_XS down (M=2048, K=512):

| layout | ms/launch | GB/s |
|---|---:|---:|
| split-K, 2 warps (reference) | 0.054 | 44.5 |
| split-K, 4 warps (P100 generic geometry) | 0.069 | 35.3 |
| row, 8 threads/row, 64-thread block | 0.028 | 87.8 |
| row, 8 threads/row, 128-thread block | 0.028 | 85.4 |

IQ2_XXS down is the same shape: 0.065 (4 warps) to 0.025 ms.

Gate/up (K=2048) gains much less: XXS 0.028 to 0.024 ms, XS 0.029 to 0.027 ms. The current split-K already fills its K groups there.

The earlier single-dot microbench over-reported absolute Gweight/s by counting 256 weights per call, while one call covers one 32-value group. Its relative ranking (signed-LUT, sign-mask, half2 all lose to current) is still valid: the dot primitive is not the limiter, the thread mapping is.

## Kernel

`mul_mat_vec_q_row` in `ggml/src/ggml-cuda/mmvq.cu`, selected in `mul_mat_vec_q_switch_ncols_dst` case 1 when:

- `ids` is present (MoE), one column, no fusion
- NVIDIA Pascal or older
- IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S
- at most 8 K blocks per row (K <= 2048)

Eight consecutive threads own one output row, `kqs = 2*lane`, and walk all K blocks. A 64-thread block covers 8 rows. The output offset uses contiguous rows (`dst + channel_dst*stride_channel_dst + row`), matching the generic kernel; do not multiply the row by `stride_col_dst`.

Patch: `D:\llama\patches\iq2-row-gemv.diff` (77 added lines, uncommitted).

## In-situ results

`llama-bench`, interleaved ABBA, `-p 0 -n 128 -r 3`:

```text
base  48.383058 t/s
final 53.550833 t/s
final 53.769987 t/s
base  48.480153 t/s
```

Mean 48.43 to 53.66 t/s, **+10.8%** end-to-end decode.

`nvprof --print-gpu-trace`, 8 decode tokens, kernel time excluding memcpy:

| | baseline | row kernel |
|---|---:|---:|
| IQ2 family (IQ2_XS + XXS + S + IQ3_XXS) | 50.94 ms | 27.33 ms |
| all decode kernels | 189.98 ms | 168.00 ms |

IQ2 family kernel time drops 46%, total kernel time drops 11.6%. The other kernels are unchanged.

## Correctness

`llama-perplexity`, `README.md`, `-c 512 --chunks 8`, 4 chunks:

```text
base : [1]2.1603,[2]3.3515,[3]3.2674,[4]3.2211,  PPL = 3.2211 +/- 0.24099
row  : [1]2.1603,[2]3.3515,[3]3.2674,[4]3.2211,  PPL = 3.2211 +/- 0.24099
```

Every chunk matches to the printed precision. Greedy text is not a parity test here: the same binary produces different text across runs (MTP/speculative path), so only PPL and kernel-level checks are meaningful.

`test-backend-ops` was not run: this tree has a pre-existing compile error in `tests/test-backend-ops.cpp` around line 13963.

## What this means for 100 t/s

At 53.7 t/s the wall time is 18.6 ms/token. IQ2 family is now about 3.4 ms/token; the remaining 17.5 ms is spread over the gp100 Q4_K/Q6_K/Q8_0 kernels, activation prep and quantize, attention, GDN, norms, top-k, and other small kernels. Removing IQ2 entirely would reach about 71 t/s, so 100 t/s still requires roughly halving the rest. This result removes the IQ2 GEMV question, it does not get to 100.

## Status

Numerically gated by PPL on one file, speed gated by interleaved ABBA. Not committed, not pushed, not run through full `test-backend-ops` or KLD. The kernel is gated to Pascal and to IQ2/IQ3 small-K single-column MoE, so other devices and paths are unaffected.
