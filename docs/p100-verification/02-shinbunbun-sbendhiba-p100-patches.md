# P100 verification: shinbunbun / sbendhiba P100 patches

## Status

- Directions: `shinbunbun/llama-cpp-p100-patches` and `sbendhiba/llama-cpp-pascal-patches`.
- Current `llama.cpp` source: `D:\llama\llama.cpp-b13017`, `llama.cpp b13017`, branch `p100-sm60`.
- Applied patches from shinbunbun or sbendhiba: none.
- Local shinbunbun/sbendhiba source or patch directory: not found under `D:\llama`.
- Internet downloads: not allowed. If patch files or source are needed, the user must provide a local path.
- Verification result so far: not applied; not reproduced; not tested against current `p100-sm60`.
- No claim is made that `+23.0%`, `+9.5%`, `+3.7-4.3%`, `+1.17`, `+0.88%`, `+42/+74`, `+133%`, `+137%`, `+76.8/+79.9`, `whole-set`, or any other shinbunbun/sbendhiba number reproduces on this machine.
- Patch count is not performance. Numbers are not additive. Per-patch measured against current stack; order matters; model/workload scoped.
- No unrelated verification is in scope.

## Current local baseline

Same as `01-kmic-68-p100-optimizations.md`.

- `D:\llama\llama.cpp-b13017`.
- `llama.cpp b13017`.
- `p100-sm60`.
- `CMAKE_CUDA_ARCHITECTURES=60`.
- `CUDA 12.9.86`, `nvcc V12.9.86`, not CUDA 13.
- `sm_60`, compute capability `6.0`, `VMM no`.
- 2xTesla P100-PCIE-16GB.
- `GGML_CUDA=ON`, `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_FA_QUANTS=all`, `GGML_CUDA_NCCL=OFF`, `GGML_CUDA_NO_VMM=ON`, `GGML_NATIVE=OFF`, `CMAKE_BUILD_TYPE=Release`.
- `p100-sm60` preset in `CMakePresets.json`.
- `GGML_CUDA_FORCE_MMQ`, `GGML_CUDA_DISABLE_GRAPHS`, `GGML_CUDA_DISABLE_FUSION`, `GGML_CUDA_P2P`, `GGML_CUDA_NCCL`, `GGML_CUDA_FA_QUANTS`, `GGML_CUDA_NO_VMM`, `GGML_CUDA_KQUANTS_ITER` are not added by this document.
- no Kmic-68 patch, no qr0n patch, no shinbunbun patch, no sbendhiba patch applied.

### P100 hardware facts

- no Tensor Core.
- no `mma`.
- no `__dp4a`.
- no `cp.async`.
- no VMM.
- no BF16 hardware.
- no FP8/FP4 hardware.
- full-rate FP16 `half2`.
- `GGML_CUDA_CC_PASCAL=600`.
- `GGML_CUDA_CC_DP4A=610`.
- `GGML_CUDA_CC_VOLTA=700`.
- `sm_60` only for P100 verification.
- no `sm_61`, `sm_50`, `sm_70`, `sm_75`, `sm_80`, `sm_90`, `61-virtual`, `70-virtual`, `80-virtual` mixed builds.
- `GGML_CUDA_FORCE_MMQ` must not be assumed to override non-DP4A `sm_60` early returns; test.

### `Q4_K` failed experiment, not applied

- earlier `Q4_K` `MMVQ` experiment in `vecdotq.cuh` is not applied.
- `block_q8_1.s` `s=d*sum(qs)` full `QK8_1=32` cannot directly replace `dot2`.
- original `dot2` uses `ggml_cuda_dp4a(0x01010101,...)`, only q8 bytes paired with current `iqs`.
- `QR4_K=2`, `QI4_K=32`, `QK8_1=32`, `VDR_Q4_K_Q8_1_MMVQ=2`.
- patched `Q4_K x F32 n=1` `m=4096,k=1024` `ERR=0.840713671 > 0.000500000`, `FAIL`.
- after revert and rebuild `n=1`, `n=8`, `Q4_K x F32` `m=4096,k=1024`, `OK`, `1/1 tests passed`, `2/2 backends passed`.
- no speedup claim.

### Current model

- `Qwen4-35B-A3B-UD-IQ2_XXS`.
- `qwen4exp`.
- `qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw`.
- `D:\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`.
- `D:\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf`.
- no mmproj for text-only.
- `model_size=23385775616`.
- `n_params=56376690560`.
- two-shard `912` tensors.
- `Q4_K=127`.
- `IQ2_XXS=48`, `IQ2_XS=40`, `IQ2_S=24`, `IQ3_XXS=8`, `Q8_0=232`, `Q6_K=70`, `Q5_K=1`, `Q4_K=127`, `IQ4_NL=2`, `BF16=24`, `F16=1`, `F32=335`.
- not pure `IQ2_XXS`.

### Current local raw `llama-bench`, not shinbunbun gain

`D:\llama\baseline-llama-bench.json`, `D:\llama\patched-llama-bench.json`; `pp512/tg128`, `r=3`, 2xP100, `n_gpu_layers=99`, `split-mode=layer`, `ts=1/1`, `nkvo=0`, `fa off`, `f16 KV`, `b=512`, `ub=512`, `t=4`, `n_depth=0`, `nopo=0`, `no-host=0`, `repack=1`, no mmproj, no `Q4_K` patch.

| test | baseline | current `p100-sm60` | raw ratio |
|---|---:|---:|---:|
| `pp512` | `516.578787 +/- 2.306382 t/s` | `567.297036 +/- 2.439686 t/s` | `1.0981810525` |
| `tg128` | `33.607225 +/- 0.188691 t/s` | `34.592246 +/- 0.153463 t/s` | `1.0293097987` |

Not shinbunbun/sbendhiba. Not `Q4_K`. Not statistical proof. `r=3`. `avg_ns`, `stddev_ns`, `samples_ns`, `samples_ts`, `avg_ts`, `stddev_ts`, `n_prompt`, `n_gen`, `n_batch`, `n_ubatch`, `n_threads`, `n_depth`, `n_gpu_layers` listed for reproducibility; raw difference not counted as fork gain.

## Patches to verify

Apply one patch at a time on clean `p100-sm60`. Record `git apply --check`, `git diff`, `git diff --check`, patch order, version tag, source commit, base llama.cpp version `b13017`, `P100` `sm_60`, `CUDA12.9`, numerical result, and performance result. No internet.

### Source names

- `shinbunbun/llama-cpp-p100-patches`.
- `sbendhiba/llama-cpp-pascal-patches`.
- `P60`.
- `Pascal`.
- `sm_60`.
- `CUDA 12`.
- `cudaPackages_12`.
- `cudaCapabilities=["6.0"]`.
- `P100-only`, `hardware-neutral`, `Pascal-gated`, `global`.
- patch count not performance.
- not additive.
- per-patch measured against current stack.
- patch order matters.
- `sbendhiba v0.8.0`, `v0.7.0`, `v0.6.0`, `v0.8.0` version-specific.
- no whole-set number reuse.

### MMVQ / MMQ / MMVF

- `mmvq`.
- `mmvq-rows-per-block`.
- `mmvq-rows-per-block +23%`.
- `mmvq-f16-sm60`.
- `mmvq-f16-sm60 +9.5%`.
- `mmvq-f16`.
- `mmvf-f32-pascal`.
- `mmvf-f32-pascal +3.7-4.3%`.
- `mmvf-f32`.
- `MMVQ_PARAMETERS`, `MMVQ_PARAMETERS_PASCAL`, `MMVQ_MAX_BATCH_SIZE`, `MMVQ_MMID`, `MMVQ_CHUNK_MIN_MIB`.
- `LLAMA_MMVQ_MMID_MAX`.
- `rows_per_block`.
- `nwarps`.
- `small_k`.
- `calc_rows_per_block=1->4`.
- `4 best`, `8 not`.
- `K-quants`.
- `K-quants no-DP4A`.
- `legacy2`.
- `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_K_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`.
- `mmq`, `mmq-config-pascal-older`, `mmq-config-pascal-dp4a`, `GGML_CUDA_FORCE_MMQ`.
- no-DP4A `sm_60`; `sm_61` `mmq-config-pascal-dp4a` not equivalent.
- `Q4_K` `dot2`, `block_q8_1.s`, `__high2float`, `__low2float`.
- `block_q8_1.s` cannot replace `dot2`.
- `Q4_K MMVQ` `n=1`, `n=8` numerical gating.

### `q8_1` activation cache

- `q8_1 activation cache`.
- `q8_1 activation cache +1.17/+0.88%`.
- `block_q8_1`, `QK8_1=32`, `d`, `s`, `ds`.
- `q8_1` `s=d*sum(qs)`.
- `Q8_1`, `Q8_0`.
- `activation staging`.
- `activation reuse`.
- no reuse unless numerical parity is proven.
- current `Q4_K` `block_q8_1.s` reuse failed; do not mark `q8_1 activation cache` `PASS` based on that.

### `mmvq-f16-sm60`

- `mmvq-f16-sm60`.
- `mmvq-f16`.
- `FP16` matrix-vector.
- `half2`.
- `FP16+FP32`.
- `FP16 accumulation` vs `FP32 accumulation`.
- `FP16+FP32 fold`.
- `FP32 partial sums`.
- no `__dp4a`.
- no Tensor Core.
- no `mma`.
- `sm_60`.
- `__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL`, `__CUDA_ARCH__ == 600`, `__CUDA_ARCH_LIST__ == 600`.
- `FAST_FP16_AVAILABLE`, `FP16_AVAILABLE`, `__CUDA_ARCH__ != 610`, `sm_61` excluded.
- `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`, `Q8_0`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ4_NL`.
- numerical `ERR`, `max_nmse_err=5e-4`, `FAIL`, `OK`.
- no `Q4_K` speedup claim.

### `mmvf-f32-pascal`

- `mmvf-f32-pascal`.
- `mmvf-f32`.
- `f32`.
- `FP32`.
- `mmvf`.
- `MMVF`.
- `n=1`, `n=8`, `n=9`, `n=13`, `n=32`.
- `Q4_K`, `Q8_0`, `Q4_0`, `Q5_K`, `Q6_K`.
- `n_ubatch`, `n_batch`, `n_seq`.
- no `sm_61` conclusion transferred to `sm_60`.

### Launch / fusion / scheduler / `getrows` / `top-k`

- `GGML_CUDA_DISABLE_FUSION`.
- `ggml_cuda_fusion_disabled`.
- `kernel fusions`.
- `fused`.
- `getrows`, `GET_ROWS`.
- `top-k`, `top_k`.
- `scheduler`.
- `n_op_offload`, `GGML_OP_OFFLOAD_MIN_BATCH`.
- `nopo`, `no-op-offload`, `no-host`.
- `n_threads`.
- `n_streams`.
- `n_seq`, `n_seq_max`.
- `n_ctx`, `n_batch`, `n_ubatch`, `n_depth`, `n_prompt`, `n_gen`.
- `n_gpu_layers`, `split-mode`, `tensor-split`, `main-gpu`, `nkvo`, `repack`.
- `GGML_CUDA_NO_PINNED`, `GGML_CUDA_REGISTER_HOST`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY`, `GGML_CUDA_NO_PEER_COPY`, `GGML_CUDA_P2P`.
- `GGML_CUDA_DISABLE_GRAPHS`.
- `GGML_CUDA_GRAPHS`.
- `GGML_CUDA_POOL_DEBUG`.
- no unrelated source classes in scope.

### CUDA graphs

- `CUDA graphs`.
- `GGML_CUDA_USE_GRAPHS`.
- `GGML_CUDA_GRAPHS`.
- `GGML_CUDA_DISABLE_GRAPHS`.
- upstream `cc < GGML_CUDA_CC_VOLTA` disables graphs; `sm_60 < sm_70`.
- `GGML_CUDA_GRAPHS=ON` compile-only is not runtime proof.
- shinbunbun `CUDA graphs` patches require own numerical and performance A/B on P100.
- `CUDA graphs -1.4%`, `MMVQ fusion -2.1%`, `fusion wins`, `480 fewer launches` external not local.

### Multi-GPU / transport / scheduler

- 2xP100.
- `CUDA_VISIBLE_DEVICES=0,1`.
- `CUDA_DEVICE_ORDER`.
- `nvidia-smi topo`.
- `P2P`, `GGML_CUDA_P2P`, `GGML_CUDA_NO_PEER_COPY`, `GGML_CUDA_ALLREDUCE`, `GGML_CUDA_NCCL`, `NCCL`, `internal AllReduce`, `GGML_CUDA_AR_P2P`.
- `split-mode`, `tensor-split`, `main-gpu`, `nkvo`.
- `n_gpu_layers`.
- no `GGML_CUDA_P2P=1` blindly.
- no single-socket result transferred to dual-socket without local test.
- no `GGML_CUDA_NCCL=ON` claim; current `p100-sm60` `GGML_CUDA_NCCL=OFF`.

## Required verification

### Numerical

1. clean `p100-sm60`, `CUDA12.9`, `sm_60`, pure `__CUDA_ARCH_LIST__==600`.
2. `git apply --check`, `git diff --check`, `git diff`.
3. `test-backend-ops test -b CUDA0`.
4. `test-backend-ops test -o MUL_MAT -b CUDA0`.
5. `Q4_K`, `Q4_K_M`, `Q4_0`, `Q4_1`, `Q5_K`, `Q6_K`, `Q8_0`, `Q2_K`, `Q3_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ4_NL`, `F16`, `BF16`, `F32`.
6. `type_a`, `type_b`, `m`, `n`, `k`, `n=1`, `n=2`, `n=3`, `n=4`, `n=5`, `n=6`, `n=7`, `n=8`, `n=9`, `n=13`, `n=32`, `n=128`, `n=256`, `k=256`, `k=1024`, `k=2048`, `k=4096`.
7. `max_nmse_err=5e-4`, `ERR`, `FAIL`, `GGML_ASSERT`.
8. contiguous, non-contiguous, `k_v`, `m_v`, `pad`, `offset_a`, `src_overlap`, `per`, `nr`, `bs`.
9. `block_q8_1.s` checks; `dot2` checks; `q8_1` cache checks; no `PASS` from patch presence.
10. `Q4_K n=1`, `Q4_K n=8`, `Q4_K m=4096,k=1024`.
11. local model numerical check `llama-perplexity`, KLD, logits if requested; no unverified claim.
12. no unrelated source classes in scope.

### Performance

1. `llama-bench`.
2. `Qwen4-35B-A3B-UD-IQ2_XXS` two shards; no mmproj text-only.
3. `pp512`, `tg128`, `pp2048`, `tg256`.
4. `r>=5`, interleaved baseline/patch, after numerical `PASS`.
5. `n_prompt`, `n_gen`, `n_depth`, `n_ctx`, `n_batch`, `n_ubatch`, `n_threads`, `n_seq`.
6. `n_gpu_layers`, `split-mode`, `tensor-split`, `main-gpu`, `nkvo`, `nopo`, `no-host`, `repack`.
7. `fa`, `ctk`, `ctv`, `f16 KV`, `q4_0 KV`, `Q4_0 KV`, `Q8_0 KV`, `Q4_K KV`, `Q5_K KV`, `Q6_K KV`, `F16 KV`, `BF16`, `FP8`, `FP4`.
8. `GGML_CUDA_DISABLE_FUSION`, `GGML_CUDA_DISABLE_GRAPHS`, `GGML_CUDA_FORCE_MMQ`, `GGML_CUDA_NO_VMM`, `GGML_CUDA_NCCL`, `GGML_CUDA_P2P`, `GGML_CUDA_ALLREDUCE`, `GGML_CUDA_NO_PEER_COPY`, `GGML_CUDA_KQUANTS_ITER`, `GGML_OP_OFFLOAD_MIN_BATCH`, `GGML_CUDA_NO_PINNED`, `GGML_CUDA_REGISTER_HOST`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY`.
9. `nvidia-smi`, `nvidia-smi topo`, `ECC`, `power`, `clocks`, `temperature`, `memory`, `GPU utilization`, `nsys`, `ncu`, `nvprof`.
10. `avg_ts`, `stddev_ts`, `avg_ns`, `stddev_ns`, `samples_ns`, `samples_ts`.
11. no `+23/+9.5/+3.7/+4.3/+1.17/+0.88/+42/+74/+133/+137/+76.8/+79.9` local claim.
12. no unrelated source classes in scope.

## External shinbunbun/sbendhiba reference numbers, not counted

From `P100-PR-performance-priority.md`, not local results.

- `mmvq-rows-per-block +23.0%`.
- `mmvq-f16-sm60 +9.5% decode`.
- `mmvf-f32-pascal +3.7-4.3%`.
- `q8_1 activation cache +1.17/+0.88%`.
- `getrows`, `top-k`, `scheduler`, `kernel fusions`.
- `+76.8%`, `+79.9%`, `+137%`, `prefill +133%`.
- `sbendhiba +42/+74` on `2xP100 tensor split`.
- `sbendhiba v0.8.0`, `v0.7.0`, `v0.6.0`, `v0.8.0`.
- `P60 block`.
- `n_p`, `n_g`, `n_rep`, `n_threads`, `n_gpu_layers`, `n_ctx`, `n_batch`, `n_ubatch`, `n_seq`, `n_seq_max`, `n_ctx_train`, `n_embd`, `n_head`, `n_head_kv`, `n_layer`, `n_rep`, `n_ubatch`, `n_batch`, `n_prompt`, `n_gen`, `n_depth`, `n_kv`, `n_ctx`, `n_seq`, `n_seq_max`, `n_gpu_layers` listed for reproducibility.

## User action needed to proceed

Provide local shinbunbun `llama-cpp-p100-patches` and/or sbendhiba `llama-cpp-pascal-patches` source or patch files, for example:

```text
D:\llama\shinbunbun-llama-cpp-p100-patches
D:\llama\sbendhiba-llama-cpp-pascal-patches
```

No internet download will be performed. Without local source, remain `not tested`.
