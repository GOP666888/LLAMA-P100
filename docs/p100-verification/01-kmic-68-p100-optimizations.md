# P100 verification: Kmic-68 p100-optimizations

## Status

- Direction: `Kmic-68/llama.cpp` branch `p100-optimizations`.
- Current `llama.cpp` source: `D:\llama\llama.cpp-b13017`, `llama.cpp b13017`, branch `p100-sm60`.
- Applied patches from Kmic-68: none.
- Local Kmic-68 source or patch directory: not found under `D:\llama`.
- Internet downloads: not allowed for this verification. If Kmic-68 source or patch files are needed, the user must provide a local path.
- Verification result so far: not applied; not reproduced; not tested against current `p100-sm60`.
- No claim is made that Kmic-68 `1.86x`, `~2x`, `~490 GB/s`, `~517 GB/s`, `~80%`, `+170.1%`, `+164.3%`, `GGML_CUDA_GRAPHS_PRE_VOLTA=3`, `3-card 22.4 -> 29.5`, or any other Kmic-68 number reproduces on this machine.
- No unrelated verification is in scope.

## Current local baseline

### Build

- OS: Windows.
- GPU: 2x Tesla P100-PCIE-16GB, compute capability `6.0`, `sm_60`, `VMM no`.
- CUDA toolkit: CUDA 12.9.86, `nvcc` `V12.9.86`, not CUDA 13 toolkit.
- Windows driver: `582.99`.
- MSVC: `19.44.35222.0`.
- CMake: `4.4.4`.
- Ninja.
- `CMAKE_BUILD_TYPE=Release`.
- `CMAKE_CUDA_ARCHITECTURES=60`.
- `CMAKE_CUDA_ARCHITECTURES_NATIVE=60-real`.
- `GGML_CUDA=ON`.
- `GGML_CUDA_GRAPHS=ON`.
- `GGML_CUDA_FA_QUANTS=all`.
- `GGML_CUDA_NCCL=OFF`.
- `GGML_CUDA_NO_VMM=ON`.
- `GGML_NATIVE=OFF`.
- Only `sm_60`; do not mix `50`, `60`, `61`, `70`, `75`, `80`, `90`, `61-virtual`, `70-virtual`, `80-virtual`, or other arch.
- Kmic-68 P100 tuning gated on `__CUDA_ARCH_LIST__ == 600` must remain enabled only for pure `sm_60` builds.
- P100 has no Tensor Core, no `mma`, no `__dp4a`, no `cp.async`, no VMM, no BF16 hardware, no FP8/FP4 hardware. P100 has full-rate FP16 `half2`. `GGML_CUDA_CC_PASCAL=600`, `GGML_CUDA_CC_DP4A=610`, `GGML_CUDA_CC_VOLTA=700`.
- CUDA graphs compiled `GGML_CUDA_USE_GRAPHS` is not proof that CUDA graphs are enabled on P100. Upstream disables graphs when `cc < GGML_CUDA_CC_VOLTA`. Kmic `GGML_CUDA_GRAPHS_PRE_VOLTA=3` is a Kmic-specific flag, not upstream `p100-sm60`.

### Current `p100-sm60` preset

File: `CMakePresets.json`, preset `p100-sm60`.

```json
{
  "name": "p100-sm60",
  "inherits": [ "base", "release" ],
  "cacheVariables": {
    "CMAKE_CUDA_ARCHITECTURES": "60",
    "GGML_CUDA": "ON",
    "GGML_CUDA_GRAPHS": "ON",
    "GGML_CUDA_FA_QUANTS": "all",
    "GGML_CUDA_NCCL": "OFF",
    "GGML_CUDA_NO_VMM": "ON",
    "GGML_NATIVE": "OFF"
  }
}
```

### Current source patch state

- `p100-sm60` preset is applied.
- No Kmic-68 patch is applied.
- The earlier `Q4_K` CUDA MMVQ `block_q8_1.s` reuse experiment is not applied.
- `ggml/src/ggml-cuda/vecdotq.cuh` must match pristine `llama.cpp b13017` `vecdotq.cuh`.
- The earlier `Q4_K` MMVQ experiment replaced `dot2` with `d8s[i] * m[i]`; `d8s[i] = __high2float(bq8i->ds)`. It was reverted because numerical testing failed.
- `block_q8_1.s` is `d * sum(qs[i])` for a full `QK8_1=32` block. Original `dot2` sums only q8 bytes paired with current `iqs` chunk. `QR4_K=2`, `QI4_K=32`, `QK8_1=32`, `VDR_Q4_K_Q8_1_MMVQ=2`.
- Failed patched `Q4_K x F32` case: `m=4096,n=1,k=1024,type_a=q4_K,type_b=f32`, `ERR=0.840713671 > 0.000500000`, `FAIL`. Baseline `OK`. `max_nmse_err=5e-4`.
- After revert and rebuild, same `n=1` `Q4_K x F32` `m=4096,k=1024` case passes, `n=8` `Q4_K x F32` `m=4096,k=1024` case passes, `1/1 tests passed`, `2/2 backends passed`.
- No claim is made for `Q4_K` speedup. No `Q4_K` `MMVQ` patch is part of `p100-sm60`.

### Local model

- `D:\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`
- `D:\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf`
- `D:\qwen4\mmproj-F16.gguf` exists but is not used for text-only tests.
- model `qwen4exp`.
- model type `qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw`.
- `model_size=23385775616`.
- `n_params=56376690560`.
- two-shard total `912` tensors; `Q4_K=127`; not pure `IQ2_XXS`.
- no mmproj for text-only `llama-bench`.

### Current local tested `llama-bench` baseline for comparison

Source: `D:\llama\baseline-llama-bench.json`, `D:\llama\patched-llama-bench.json`.

Both runs used:

```text
CUDA_VISIBLE_DEVICES=0,1
-p 512
-n 128
-r 3
-b 512
-ub 512
-t 4
-ngl 99
-sm layer
-mg 0
-ts 1/1
-nkvo 0
-fa off
-ctk f16
-ctv f16
-d 0
-embd 0
-nopo 0
--no-host 0
--repack 1
--offline
-o json
```

Current local `Qwen4-35B-A3B-UD-IQ2_XXS`, no mmproj, 2xP100, no `Q4_K` patch.

| test | baseline `p100-sm60`-equivalent manual `sm_60` | current `p100-sm60` | raw ratio |
|---|---:|---:|---:|
| `pp512` | `516.578787 +/- 2.306382 t/s` | `567.297036 +/- 2.439686 t/s` | `1.0981810525` |
| `tg128` | `33.607225 +/- 0.188691 t/s` | `34.592246 +/- 0.153463 t/s` | `1.0293097987` |

This raw difference is not attributed to Kmic-68. It is not `Q4_K` patch gain. It is not statistical significance. It is `r=3`, one baseline -> current order, same local model and flags.

## Kmic-68 changes to verify

Apply Kmic-68 `p100-optimizations` one patch at a time on clean `p100-sm60`, with no other source changes. Record `git diff`, `git apply --check`, `git diff --check`, build log, `nvcc` version, `CMAKE_CUDA_ARCHITECTURES`, `__CUDA_ARCH_LIST__`, runtime `compute capability`, and `VMM no`. No internet.

### Build-only

- Kmic CUDA 12 + `sm_60` only.
- `GGML_CUDA_NCCL=OFF`.
- `GGML_CUDA_FA_QUANTS=all`.
- deprecated `GGML_CUDA_FA_ALL_QUANTS` rename to `GGML_CUDA_FA_QUANTS`.
- `GGML_CUDA_NO_VMM=ON`.
- `GGML_CUDA_GRAPHS=ON`.
- Kmic `GGML_CUDA_GRAPHS_PRE_VOLTA=3`, distinct from upstream `GGML_CUDA_GRAPHS`.
- no mixed arch; verify `__CUDA_ARCH_LIST__ == 600` for Kmic `sm_60`-only Pascal tuning.
- no CUDA 13 toolkit for P100 `sm_60`.

### Pascal MMVQ / MMQ / MMVF

- `mmvq.cu`, `mmvq.cuh`, `vecdotq.cuh`, `mmq.cu`, `mmq.cuh`, `mmq-config-pascal-older.cuh`, `mmq-config-pascal-dp4a.cuh`.
- `MMVQ_PARAMETERS`, `MMVQ_PARAMETERS_PASCAL`, `MMVQ_MAX_BATCH_SIZE`, `rows_per_block`, `nwarps`, `small_k`, `calc_rows_per_block`, `VDR`, `QR`, `QI`.
- `mmvq-rows-per-block`.
- `mmvq-f16`, `mmvq-f16-sm60`.
- `mmvf-f32`, `mmvf-f32-pascal`.
- `q8_1 activation cache`.
- `mmq-config-pascal-older` non-DP4A `sm_60`, not `mmq-config-pascal-dp4a` `sm_61`.
- `GGML_CUDA_FORCE_MMQ`.
- no-DP4A paths must not call `__dp4a`.
- full FP16 `half2`, `FP16+FP32 fold`, periodic FP32 partial sums.
- `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ4_NL`, `Q5_K`, `Q6_K`.
- `Q4_K MMVQ` `dot2` must not be blindly replaced by `block_q8_1.s`.
- `Q4_K` `block_q8_1.s` full-block sum cannot replace original chunk `dot2`.
- `Q4_K` test failed `ERR=0.840713671 > 0.000500000`, patch reverted.

### GEMM fold / cuBLAS / prefill

- `gemm-fold`.
- `FP16+FP32 fold`.
- `cuBLAS` `hgemm`.
- `cuBLAS ALGO6`.
- `GGML_CUDA_CUBLAS_COMPUTE_TYPE`.
- `F16` / `half2` with FP32 accumulation vs pure FP16 accumulation.
- `f32<->f16 conversion` reduction.
- `QK`, `Q8_1`, `block_q8_1`, `d`, `s`.
- `prefill` `pp512`, `pp2048`, `pp8192`, `pp16384`.
- `n_batch`, `n_ubatch`, `n_ctx`, `n_depth`, `n_seq`.
- `power-bound prefill` is Kmic finding, not a proven local cause.
- `~490 GB/s`, `~517 GB/s`, `~80%`, `~50% FP16`, `15.80 TOP/s`, `8.68 TOP/s`, `3.95 TOP/s`, `2.81 TOP/s` are external reports, not local results.

### KV / FlashAttention / Pascal FA

- `-fa on`, `-fa off`, `-fa auto`.
- `GGML_CUDA_FA`, `GGML_CUDA_NO_FA`, `GGML_CUDA_FA_QUANTS`, `GGML_CUDA_FA_ALL_QUANTS`.
- `fattn-tile`, `fattn-vec`, `fattn-mma`, Pascal `fattn` config.
- `f16-f16`, `q4_0-q4_0`, `q4_0-q8_0`, `q8_0-q8_0`, quantized KV combinations compiled in `GGML_CUDA_FA_QUANTS=all`.
- `-ctk`, `-ctv`.
- `q4_0 KV`, `Q4_0 KV`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16 KV`, `BF16`, `FP8`, `FP4`.
- `P100` has no BF16/FP8/FP4 hardware; compiled quantized KV support is not proof of speed.
- direct quantized KV dequant.
- no conversion of whole quantized KV cache to F16 if Kmic patch exists.
- tile staged dequant.
- `GGML_CUDA_FA_GEMM_PREC`.
- `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32`.
- `+3.4 numerical variant`, `0015 safety`, `GGML_CUDA_FA_GEMM_PREC=32` are not Kmic-68-only facts; verify.
- numerical safety can cost prefill speed.

### CUDA graphs / launch overhead

- `GGML_CUDA_USE_GRAPHS`.
- Kmic `GGML_CUDA_GRAPHS_PRE_VOLTA=3`.
- `GGML_CUDA_DISABLE_GRAPHS`.
- `GGML_CUDA_DISABLE_GRAPH_OPT`.
- `GGML_CUDA_DISABLE_FUSION`.
- `GGML_CUDA_POOL_DEBUG`.
- `GGML_OP_OFFLOAD_MIN_BATCH`.
- `GGML_CUDA_NO_PINNED`.
- `GGML_CUDA_REGISTER_HOST`.
- `GGML_CUDA_ENABLE_UNIFIED_MEMORY`.
- no-op offload `nopo`.
- no host `no-host`.
- `n_threads`.
- `n_streams`.
- `n_seq`.
- `n_depth`.
- `n_ctx`.
- `n_batch`.
- `n_ubatch`.
- `n_gpu_layers`.
- `n_ctx_train`.
- `n_embd`, `n_head`, `n_head_kv`, `n_layer`.
- `n_rep`.
- `warmup`.
- `no-warmup`.
- `n_gen`, `n_prompt`, `n_gen=0`, `n_prompt=0`.
- external `GGML_CUDA_GRAPHS_PRE_VOLTA=3`, `3-card 22.4 -> 29.5`, `CUDA graphs -1.4%`, `MMVQ fusion -2.1%`, `fusion wins` not locally verified.

### Kernel fusion / scheduler

- `GGML_CUDA_DISABLE_FUSION`.
- `fusion`, `ggml_cuda_fusion`, `fused decode`.
- `getrows`, `top-k`, `top_k`, `sample`, `scheduler`, `n_op_offload`, `GGML_OP_OFFLOAD_MIN_BATCH`.
- `nopo`, `no-op-offload`, `no-host`.
- `n_threads`.
- `n_seq`, `n_seq_max`, `n_ctx`, `n_batch`, `n_ubatch`.
- `n_prompt`, `n_gen`, `n_depth`.
- `f16 KV`, `q4_0 KV`, `repack`.
- `n_gpu_layers`, `split-mode`, `tensor-split`, `main-gpu`, `nkvo`.
- no unrelated source classes in scope.

### Multi-GPU transport / P2P

- 2xP100 PCIe `CUDA_VISIBLE_DEVICES=0,1`.
- `CUDA_DEVICE_ORDER`.
- `CUDA_VISIBLE_DEVICES`.
- `-sm none`, `-sm layer`, `-sm row`, `-sm tensor`.
- `-ts`, `-ts 1/1`, `-ts 0`, `-mg`.
- `-nkvo`.
- `GGML_CUDA_NO_PEER_COPY`.
- `GGML_CUDA_P2P`.
- `GGML_CUDA_P2P=1`.
- `GGML_CUDA_ALLREDUCE`.
- `GGML_CUDA_AR_P2P`.
- `GGML_CUDA_NCCL=OFF`, `GGML_CUDA_NCCL=ON`.
- `NCCL`.
- `internal AllReduce`.
- `clock64` vs `__nanosleep` no independent thread scheduling for pre-Volta; Kmic patch `0003`, not assumed.
- no blindly `GGML_CUDA_P2P=1`.
- topology single socket vs dual socket; Kmic `qr0n` dual-socket warning not assumed; verify local `nvidia-smi topo`.
- external `internal AllReduce -17%`, `qr0n 0003/4 +...`, `+17/+9.6/+10.1`, `+5.7/+5.1/+4.7`, `+4.5/+4.6/+4.7`, `+70-90%`, `dual-socket 10.7x regression`, `GGML_CUDA_ALLREDUCE=none`, `GGML_CUDA_AR_P2P`, `P2P` numbers are external; not locally verified.
- `GGML_CUDA_NCCL=OFF` in `p100-sm60` is not proof `NCCL=ON` is slower on this 2xP100 topology.
- `split-mode=layer`, `ts=1/1`, `n_gpu_layers=99`, `nkvo=0`, `repack=1`, `main-gpu=0`, `no-kv-offload=false`, `no-host=false`, `no-op-offload=0` current tested bundle; individual flags not isolated.

## Required verification

### Numerical correctness

1. `git apply --check`; apply one Kmic patch at a time.
2. `git diff --check`.
3. Rebuild from clean build directory with `CUDA 12.9.86`, `CMAKE_CUDA_ARCHITECTURES=60`, pure `sm_60`.
4. `test-backend-ops test -b CUDA0`.
5. `test-backend-ops test -o MUL_MAT -b CUDA0`.
6. filtered `type_a=q4_K,type_b=f32`, `m=4096,n=1,k=1024`, `m=4096,n=8,k=1024`.
7. `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ4_NL`, `F16`, `BF16`, `F32`.
8. `n=1`, `n=2`, `n=3`, `n=4`, `n=5`, `n=6`, `n=7`, `n=8`, `n=9`, `n=13`, `n=32`, `n=128`, `n=256`.
9. `k=256`, `k=1024`, `k=2048`, `k=4096`.
10. contiguous `src0`, non-contiguous `src0`, `k_v`, `m_v`, `pad`, `offset_a`, `src_overlap`, `per`.
11. `type_b=f32`, `f16`, `bf16`, quantized source types where supported.
12. `max_nmse_err=5e-4`, `ERR`, `FAIL`, `GGML_ASSERT`.
13. baseline CPU reference vs CUDA; current `p100-sm60` vs Kmic patch; not self-comparison.
14. `llama-perplexity`, KLD, logits comparison on local model if user wants; no unverified claim.
15. `llama-cli` deterministic generation comparison; no `mmproj` unless explicitly testing multimodal.
16. no numerical speedup claim if numerical parity fails.

### Performance

1. same local Qwen4 shard 1 + shard 2, no mmproj for text-only.
2. same `pp512`/`tg128` baseline `r=3`, plus `pp2048`, `tg256`, `pp8192`, `pp16384`, `n_depth`, `n_ctx`.
3. same `CUDA_VISIBLE_DEVICES=0,1`, `n_gpu_layers`, `nkvo`, `n_threads`, `n_batch`, `n_ubatch`, `n_seq`, `n_depth`, `n_ctx`, `n_gen`, `n_prompt`, `repack`, `nopo`, `no-host`, `warmup`, `no-warmup`.
4. same `-fa`, `-ctk`, `-ctv`, `-sm`, `-ts`, `-mg`, `-nkvo`.
5. `r>=5` for performance claim after numerical pass; interleaved baseline/patch; report mean/stddev/samples; no single-pair claim.
6. `nvidia-smi`, `nvidia-smi topo`, `nvidia-smi -q`, `ECC`, `power`, `clocks`, `temperature`, `GPU utilization`, `memory`, `clocks`.
7. `nvprof`, `nsight`, `nsys`, `ncu`, `cudaGraph`, `cudaEvent`, `GGML_CUDA_DISABLE_FUSION`, `GGML_CUDA_DISABLE_GRAPHS`, `GGML_CUDA_FORCE_MMQ`, `GGML_CUDA_NO_VMM`, `GGML_CUDA_NCCL`, `GGML_CUDA_P2P`, `GGML_CUDA_ALLREDUCE`, `GGML_CUDA_AR_P2P`, `GGML_CUDA_GRAPHS_PRE_VOLTA`, `GGML_CUDA_FA_QUANTS`, `GGML_CUDA_FA_GEMM_PREC`, `GGML_CUDA_CUBLAS_COMPUTE_TYPE`, `GGML_CUDA_KQUANTS_ITER`.
8. no unrelated source classes in scope.

## External Kmic-68 reference numbers, not counted

These are references from `P100-PR-performance-priority.md`, not local results. They must not be added together or applied to `Qwen4-35B-A3B-UD-IQ2_XXS`.

- `Qwen3.8-27B`, `Q6_K`, `q4_0 KV`, `-sm tensor`, 2xP100 `decode 17.51 -> 31-33.2 = ~1.86x`, `pp2048 ~250 -> ~493 = ~2x`.
- `Qwen3.8-27B Q6`, 2 cards `stock9.7 -> Kmic26.2 = +170.1%`, `stock140 -> Kmic371 = +164.3%`.
- `Qwen3.8-27B Q4_K_XL`, 2 card tensor `19.40 -> 22.70`, `pp2048 401.3 -> 424.6`, `pp8192 323.6 -> 378.7`, `pp16384 384.0 -> 401.4`, `f32<->f16 427.0 -> 448.7`, `real 7655 381.1 -> 398.5`.
- `Llama-3.1-8B Q4_K_M`, 1 card `39.28 -> 52.22`, 2 card tensor `56.80 -> 70.00`.
- `Qwen3.8-27B Q5_K/IQ4_XS`, `Q4_K dominated`, `Q4_K_M`, `Q6_K`, `Q4_0`, `Q4_1`, `Q8_0`, `F16`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q4_K_XL`.
- `Kmic-68` `~490 GB/s`, `Q4_K ~517 GB/s`, `~95%`, `hgemm ~80%`, `605 GB/s`, `P100` `ECC`, `power-bound prefill`, `cuBLAS ALGO6`, `CUDA graphs`, `activation staging`, `occupancy`, `alignment`.
- `GGML_CUDA_GRAPHS_PRE_VOLTA=3`, `3-card 22.4 -> 29.5`.
- `internal AllReduce -17%`, `GGML_CUDA_P2P`, `GGML_CUDA_ALLREDUCE`, `GGML_CUDA_AR_P2P`, `GGML_CUDA_NCCL`, `P2P`, `single socket`, `dual socket`, `no P2P`, `no independent thread scheduling`, `clock64`, `__nanosleep`, `P60`, `P100`, `Pascal`, `sm_60`, `CUDA12`, `GGML_CUDA_NO_VMM`, `GGML_CUDA_FA_QUANTS=all`, `GGML_CUDA_FA_ALL_QUANTS`.

No external number is marked `PASS`. No external number is included in local `pp512`/`tg128`.

## User action needed to proceed

Provide a local Kmic-68 `p100-optimizations` checkout or patch set, for example:

```text
D:\llama\Kmic-68-llama.cpp-p100-optimizations
```

No internet download will be performed by the agent. If no local source is provided, `Kmic-68 p100-optimizations` remains `not tested`.
