# P100 verification: qr0n p100-llama-cpp

## Status

- Direction: `qr0n/p100-llama-cpp`.
- Current `llama.cpp` source: `D:\llama\llama.cpp-b13017`, `llama.cpp b13017`, branch `p100-sm60`.
- Applied patches from qr0n: none.
- Local qr0n source or `0001`-`0018` patch directory: not found under `D:\llama`.
- Internet downloads: not allowed. If source or patches are needed, the user must provide a local path.
- Verification result so far: not applied; not reproduced; not tested against current `p100-sm60`.
- No claim is made that `0001+0002 +33%/+23%`, `0001-5`, `0007+0008 2.03x`, `Q4_K +33%`, `Q4_K +22.9%`, `Q4_K +18.9%`, `Q4_K +15.9%`, `+17/+9.6/+10.1`, `+5.7/+5.1/+4.7`, `+4.5/+4.6/+4.7`, `+70-90%`, `+9.1%`, `+23.6%`, `+3.4`, `+26.9`, `+24.2`, `+1.7`, `FP16 MMVQ ~15.80 TOP/s`, `FP32 ~8.68 TOP/s`, `Q4_K ~517 GB/s`, `hgemm ~80%`, `Q4_K ~490 GB/s`, or any other qr0n number reproduces on this machine.
- No unrelated verification is in scope.

## Current local baseline

Same as `01-kmic-68-p100-optimizations.md`.

- `D:\llama\llama.cpp-b13017`.
- `llama.cpp b13017`.
- qr0n upstream base `b10660` cannot be assumed compatible with current `b13017`; patch version compatibility must be tested.
- `p100-sm60`.
- `CMAKE_CUDA_ARCHITECTURES=60`.
- `CUDA 12.9.86`, `nvcc V12.9.86`, not CUDA 13.
- `sm_60`, compute capability `6.0`, `VMM no`.
- 2xTesla P100-PCIE-16GB.
- `GGML_CUDA=ON`, `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_FA_QUANTS=all`, `GGML_CUDA_NCCL=OFF`, `GGML_CUDA_NO_VMM=ON`, `GGML_NATIVE=OFF`, `CMAKE_BUILD_TYPE=Release`.
- no Kmic-68 patch, no shinbunbun patch, no sbendhiba patch, no qr0n patch applied.
- only `sm_60`; no mixed arch.

### P100 facts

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
- `sm_60`, `__CUDA_ARCH__ == 600`, `__CUDA_ARCH_LIST__ == 600`.
- `sm_61` `__dp4a` is not `sm_60`.
- `GGML_CUDA_FORCE_MMQ` on `sm_60` must be tested; do not assume it overrides non-DP4A early return.
- `P100` CUDA graphs require runtime proof; `GGML_CUDA_GRAPHS=ON` compile-only not enough; upstream disables graphs when `cc < GGML_CUDA_CC_VOLTA`.
- `nvidia-smi CUDA Version=13.0` driver capability not CUDA13 toolkit.

### `Q4_K` failed experiment, not applied

- `vecdotq.cuh` currently pristine `b13017`.
- earlier `Q4_K MMVQ` `block_q8_1.s` reuse not applied.
- `d8s[i]=__high2float(bq8i->ds)`.
- `sumf_m += d8s[i] * m[i]`.
- replaced `dot2` `ggml_cuda_dp4a(0x01010101,...)`.
- `block_q8_1.s=d*sum(qs)` full `QK8_1=32`; `dot2` current `iqs` chunk.
- `QR4_K=2`, `QI4_K=32`, `QK8_1=32`, `VDR_Q4_K_Q8_1_MMVQ=2`.
- `Q4_K x F32 n=1 m=4096,k=1024` `ERR=0.840713671 > 0.000500000`, `FAIL`.
- after revert `Q4_K x F32 n=1`, `n=8`, `m=4096,k=1024`, `OK`, `1/1 tests passed`, `2/2 backends passed`.
- no `Q4_K` speedup claim.
- `Q4_K` qr0n external numbers not counted.

### Current local model

- `Qwen4-35B-A3B-UD-IQ2_XXS`.
- `qwen4exp`.
- `qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw`.
- `D:\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`.
- `D:\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf`.
- no mmproj text-only.
- `model_size=23385775616`.
- `n_params=56376690560`.
- `912` tensors; `Q4_K=127`; not pure `IQ2_XXS`.
- `IQ2_XXS=48`, `IQ2_XS=40`, `IQ2_S=24`, `IQ3_XXS=8`, `Q8_0=232`, `Q6_K=70`, `Q5_K=1`, `Q4_K=127`, `IQ4_NL=2`, `BF16=24`, `F16=1`, `F32=335`.

### Current raw `llama-bench`, not qr0n gain

`D:\llama\baseline-llama-bench.json`, `D:\llama\patched-llama-bench.json`; `pp512/tg128`, `r=3`, 2xP100, `n_gpu_layers=99`, `split-mode=layer`, `ts=1/1`, `nkvo=0`, `fa off`, `f16 KV`, `b=512`, `ub=512`, `t=4`, `n_depth=0`, `nopo=0`, `no-host=0`, `repack=1`, no mmproj, no `Q4_K` patch.

| test | baseline | current `p100-sm60` | raw ratio |
|---|---:|---:|---:|
| `pp512` | `516.578787 +/- 2.306382 t/s` | `567.297036 +/- 2.439686 t/s` | `1.0981810525` |
| `tg128` | `33.607225 +/- 0.188691 t/s` | `34.592246 +/- 0.153463 t/s` | `1.0293097987` |

Not qr0n. Not `Q4_K`. Not statistical proof. `r=3`. `avg_ns`, `stddev_ns`, `samples_ns`, `samples_ts`, `avg_ts`, `stddev_ts`, `n_prompt`, `n_gen`, `n_batch`, `n_ubatch`, `n_threads`, `n_depth`, `n_gpu_layers` listed for reproducibility.

## qr0n patches to verify

Apply `0001`, `0002`, `0003`, `0004`, `0005`, `0006`, `0007`, `0008`, `0009`, `0010`, `0011`, `0012`, `0013`, `0014`, `0015`, `0016`, `0017`, `0018` one patch at a time on clean `p100-sm60`. No internet. Record `git apply --check`, `git diff`, `git diff --check`, `b10660` vs `b13017`, source commit, `sm_60`, `CUDA12.9`, `__CUDA_ARCH_LIST__`, numerical result, performance result, and notes. Do not add numbers across patches.

### `0001` no-DP4A MMVQ

- `0001`.
- no-DP4A `sm_60`.
- `MMVQ`.
- `K-quants`.
- `Q4_K +33%`.
- `+33%` one P100, `+23%` two P100 external not local.
- no `__dp4a`.
- `mmvq`.
- `mmvq.cu`, `vecdotq.cuh`.
- `Q4_0`, `Q4_1`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q2_K`, `Q3_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`.
- `dot2`, `block_q8_1.s`, `Q4_K` `n=1`, `n=8`.
- `Q4_K block_q8_1.s` replacement failed `ERR=0.840713671`, reverted.
- numerical `max_nmse_err=5e-4`, `ERR`, `FAIL`, `GGML_ASSERT`.
- not `MMVH` half2 unless separately patched/tested.

### `0002` rows per block

- `0002`.
- `rows_per_block`.
- `calc_rows_per_block=1->4`.
- `4` best, `8 not`.
- `mmvq-rows-per-block`.
- `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `K-quants`.
- `Q4_K +33%`, `K-quants +23%`, `Q4_K B6-B8 +22.9%`, `+18.9%`, `+15.9%`, `+23.0%` external.
- `nwarps`, `small_k`, `MMVQ_MAX_BATCH_SIZE`, `MMVQ_PARAMETERS`, `MMVQ_PARAMETERS_PASCAL`.
- no local claim.

### `0001+0002`

- `0001+0002`.
- `0001-0005`.
- `Q4_K_M`, `Llama-3.1-8B`, `Qwen3.8`, `Qwen3.8-27B`, `Q4_K_XL`, `Q4_K dominated`.
- external `39.26 -> 52.11`, `52.11 -> 79.57`, `39.26 -> 79.57 = 2.03x`, `+33/+23`.
- no local `Q4_K` patch.
- `n_batch`, `n_ubatch`, `n_depth`, `n_ctx`, `n_seq`, `n_threads`, `n_gpu_layers`, `nkvo`, `fa`, `ctk`, `ctv`, `repack`, `split-mode`, `ts`.
- no unrelated source classes in scope.

### `0003/0004` tensor transport

- `0003`, `0004`.
- `tensor transport`.
- `tensor split`.
- `allreduce`.
- `P2P`.
- `GGML_CUDA_P2P`.
- `GGML_CUDA_P2P=1`.
- `GGML_CUDA_NO_PEER_COPY`.
- `GGML_CUDA_ALLREDUCE`.
- `GGML_CUDA_ALLREDUCE=none`.
- `GGML_CUDA_AR_P2P`.
- `GGML_CUDA_NCCL`, `GGML_CUDA_NCCL=OFF`, `GGML_CUDA_NCCL=ON`, `NCCL`.
- `internal AllReduce`.
- `clock64` no independent thread scheduling pre-Volta.
- `__nanosleep`.
- `P100 no independent thread scheduling`.
- `2x/4x P100`, `pp8192`, `pp2048`, `tg128`, `n_ctx`, `n_ubatch`, `n_seq`, `n_gpu_layers`, `nkvo`, `split-mode`.
- `single socket`, `dual socket`, `no P2P`, `nvidia-smi topo`.
- external `+17/+9.6/+10.1`, `+5.7/+5.1/+4.7`, `+4.5/+4.6/+4.7`, `+70-90%`, `dual-socket 10.7x regression`, `GGML_CUDA_P2P=1`, `no P2P`, `P60`, `P100`.
- no `GGML_CUDA_P2P=1` blindly.
- `GGML_CUDA_NCCL=OFF` current not proof `NCCL=ON` slower.

### `0005/0006` conversion reduction

- `0005`, `0006`.
- `f32<->f16 conversion`.
- `f32`, `f16`.
- `FP16+FP32`.
- `convert`, `ggml_cuda_convert`, `ggml_cuda_pool_alloc`.
- `n_batch`, `n_ubatch`, `n_seq`, `n_depth`, `n_ctx`, `n_threads`.
- `pp2048`, `pp16384`, `tg128`.
- external `427.0 -> 448.7`, `427.0 -> 448.7 +5.1`, `384.0 -> 401.4 +4.5`, `381.1 -> 398.5 +4.6`, `pp2048`, `pp16384`, `real 7655`.
- `0006 +70-90%` external not local.
- `GGML_CUDA_CUBLAS_COMPUTE_TYPE`, `GGML_CUDA_FA_GEMM_PREC`, `GGML_CUDA_FA_QUANTS`.
- no local claim.
- `FP16+FP32 fold`, `half2`, `FP32 partial sums`, `numerical safety can cost prefill speed`.

### `0007/0008` FP16 matrix-vector

- `0007`, `0008`, `0007+0008`.
- `FP16 matrix-vector`.
- `mmvq-f16`.
- `mmvq-f16-sm60`.
- `full-FP16`.
- `no-DP4A`.
- `half2`.
- `FP32 accumulation` vs `FP16 accumulation`.
- `Q4_K_M`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`, `Q8_0`, `K-quants`, `legacy2`, `Q4_K dominated`.
- `Llama-3.1-8B`, `Qwen3.8-27B`.
- `tg128`, `n=1`, `n=8`.
- external `39.26 -> 79.57`, `2.03x`, `+33`, `+23`, `52.11 -> 79.57`.
- `not MMVH half2`, `0005/6 in Frostbite regression` external.
- `Q4_K` `dot2`; `block_q8_1.s`; `__high2float`; `__low2float`.
- `Q4_K n=1/n=8` local numerical checks.
- no `Q4_K` patch applied.

### `0009` gated-delta-net fusion

- `0009`.
- `GDN`.
- `gated-delta-net`.
- `fusion`.
- `kernel fusion`.
- `n_launches`.
- `n_seq`, `n_depth`, `n_ctx`, `n_threads`, `n_ubatch`, `n_batch`, `n_gpu_layers`.
- `Qwen3.8`, `Qwen3.8-27B`, `Qwen4`, `Qwen4-35B-A3B-UD-IQ2_XXS`, `qwen4exp`.
- `qwen4exp` `gated-delta-net` support must be checked in current `b13017`.
- no unrelated source classes in scope.
- external `+9.1%`, `480 fewer launches`, `480 launches/token`, `CUDA graphs -1.4%`, `MMVQ fusion -2.1%`, `fusion wins` not local.
- `GGML_CUDA_DISABLE_FUSION`, `GGML_CUDA_DISABLE_GRAPHS`, `GGML_OP_OFFLOAD_MIN_BATCH`.
- no local claim; no `Qwen3.8` number transferred to `Qwen4`.

### `0010` long-context FA

- `0010`.
- long-context attention.
- `fattn`.
- `FlashAttention`.
- `Pascal FA`.
- `fattn-tile`, `fattn-vec`, `fattn-mma`.
- `fa`, `-fa on`, `-fa off`, `-fa auto`.
- `ctk`, `ctv`, `f16 KV`, `q4_0 KV`, `q8_0 KV`, `q4_K KV`, `q5_K KV`, `q6_K KV`, `f16`, `bf16`, `fp8`, `fp4`.
- `n_ctx`, `n_depth`, `n_ctx_train`, `n_batch`, `n_ubatch`, `n_seq`, `n_threads`, `n_gpu_layers`, `nkvo`.
- `pp2048`, `pp2048 at32k`, `n_depth=32k`, `n_ctx`.
- `GGML_CUDA_FA`, `GGML_CUDA_NO_FA`, `GGML_CUDA_FA_QUANTS`, `GGML_CUDA_FA_ALL_QUANTS`, `GGML_CUDA_FA_GEMM_PREC`, `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32`, `GGML_CUDA_FA_GEMM_PREC=32`.
- external `+23.6% pp2048 at32k`, `+3.4 numerical variant`, `0015 safety`.
- no `P100` BF16/FP8 hardware; compiled FA quant not speed proof.
- numerical `ERR`, `FAIL`, `max_nmse_err=5e-4`.
- no local claim.

### `0011/0016` concurrent execution

- `0011`, `0016`.
- `concurrent`.
- `multi-sequence`.
- `n_seq`, `n_seq_max`, `n_streams`, `n_ctx`, `n_batch`, `n_ubatch`, `n_threads`, `n_gpu_layers`, `nkvo`, `n_depth`, `n_prompt`, `n_gen`, `n_rep`.
- `n_p`, `n_g`.
- `tg`, `pp`, `n_ctx`.
- `n_ctx_per_seq`, `n_seq_max`, `n_seq`.
- no unrelated source classes in scope.
- external `+26.9 each`, `+24.2 aggregate`, `+1.7`, `multi-sequence`, `n_seq`, `n_seq_max`, `n_slots`, `n_streams`.
- no local claim.

### `0018` prefill

- `0018`.
- prefill.
- `pp`, `n_prompt`, `n_batch`, `n_ubatch`, `n_ctx`, `n_depth`, `n_seq`, `n_threads`, `n_gpu_layers`, `nkvo`, `fa`, `ctk`, `ctv`, `repack`, `split-mode`, `ts`.
- `pp512`, `pp2048`, `pp8192`, `pp16384`.
- no local claim.

### `0015` numerical safety

- `0015`.
- numerical safety.
- `GGML_CUDA_FA_GEMM_PREC=32`.
- `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32`.
- `FP16+FP32`.
- `FP32 accumulation`.
- `+3.4 numerical variant`.
- numerical safety can cost prefill speed.
- `ERR`, `max_nmse_err=5e-4`, `FAIL`, `GGML_ASSERT`.
- `Q4_K` `dot2`, `block_q8_1.s`, `Q4_K n=1`, `Q4_K n=8`.
- no numerical speedup claim without `PASS`.

### Graphs / fusion / transport controls to verify

- `GGML_CUDA_GRAPHS`.
- `GGML_CUDA_USE_GRAPHS`.
- `GGML_CUDA_DISABLE_GRAPHS`.
- `GGML_CUDA_DISABLE_GRAPH_OPT`.
- `GGML_CUDA_DISABLE_FUSION`.
- `GGML_CUDA_POOL_DEBUG`.
- `GGML_CUDA_NO_VMM`.
- `GGML_CUDA_NCCL`.
- `GGML_CUDA_P2P`.
- `GGML_CUDA_NO_PEER_COPY`.
- `GGML_CUDA_ALLREDUCE`.
- `GGML_CUDA_AR_P2P`.
- `GGML_CUDA_FORCE_MMQ`.
- `GGML_CUDA_FA_QUANTS`.
- `GGML_CUDA_KQUANTS_ITER`.
- `GGML_OP_OFFLOAD_MIN_BATCH`.
- `GGML_CUDA_NO_PINNED`.
- `GGML_CUDA_REGISTER_HOST`.
- `GGML_CUDA_ENABLE_UNIFIED_MEMORY`.
- `nopo`, `no-host`, `nkvo`, `repack`, `n_threads`, `n_seq`, `n_ctx`, `n_batch`, `n_ubatch`, `n_depth`, `n_gpu_layers`, `split-mode`, `ts`, `mg`.
- no unrelated source classes in scope.

## Required verification

### Numerical

1. `git apply --check`, `git diff`, `git diff --check`.
2. `qr0n b10660 patch` vs `llama.cpp b13017`; patch order.
3. pure `sm_60`, `CUDA12.9`, `CMAKE_CUDA_ARCHITECTURES=60`, `__CUDA_ARCH_LIST__==600`.
4. `test-backend-ops test -b CUDA0`.
5. `test-backend-ops test -o MUL_MAT -b CUDA0`.
6. `Q4_K`, `Q4_K_M`, `Q4_0`, `Q4_1`, `Q5_K`, `Q6_K`, `Q8_0`, `Q2_K`, `Q3_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`, `F16`, `BF16`, `F32`.
7. `type_a`, `type_b`, `m`, `n`, `k`, `n=1`, `n=2`, `n=3`, `n=4`, `n=5`, `n=6`, `n=7`, `n=8`, `n=9`, `n=13`, `n=32`, `n=128`, `n=256`, `k=256`, `k=1024`, `k=2048`, `k=4096`.
8. `max_nmse_err=5e-4`, `ERR`, `FAIL`, `GGML_ASSERT`, `OK`.
9. `Q4_K n=1`, `Q4_K n=8`, `Q4_K m=4096,k=1024`.
10. `block_q8_1.s`, `dot2`, `d`, `s`, `QK8_1=32`, `QR4_K=2`, `QI4_K=32`, `VDR_Q4_K_Q8_1_MMVQ=2`.
11. contiguous/non-contiguous `src0`, `k_v`, `m_v`, `pad`, `offset_a`, `src_overlap`, `per`, `nr`, `bs`.
12. baseline CPU vs CUDA; current `p100-sm60` vs qr0n; no self-comparison.
13. `llama-perplexity`, KLD, logits if requested.
14. `llama-cli` deterministic output if requested.
15. `fa` numerical safety `GGML_CUDA_FA_GEMM_PREC=32`, `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32`.
16. no unrelated source classes in scope.

### Performance

1. `llama-bench`.
2. `Qwen4-35B-A3B-UD-IQ2_XXS` shard1+shard2; no mmproj text-only.
3. `pp512`, `tg128`, `pp2048`, `tg256`, `pp8192`, `pp16384`, `n_depth`, `n_ctx`.
4. `r>=5`, interleaved baseline/qr0n, after numerical `PASS`, `avg_ts`, `stddev_ts`, `avg_ns`, `stddev_ns`, `samples_ns`, `samples_ts`.
5. `n_prompt`, `n_gen`, `n_batch`, `n_ubatch`, `n_threads`, `n_seq`, `n_ctx`, `n_depth`, `n_gpu_layers`, `nkvo`, `nopo`, `no-host`, `repack`, `nopo`, `no-kv-offload`, `no-host`.
6. `fa`, `ctk`, `ctv`, `f16 KV`, `q4_0 KV`, `q8_0 KV`, `q4_K KV`, `q5_K KV`, `q6_K KV`, `split-mode`, `ts`, `mg`.
7. `CUDA_VISIBLE_DEVICES=0,1`, `CUDA_DEVICE_ORDER`, `nvidia-smi`, `nvidia-smi topo`, `nvidia-smi -q`, `ECC`, `power`, `clocks`, `temperature`, `memory`, `GPU utilization`.
8. `GGML_CUDA_DISABLE_FUSION`, `GGML_CUDA_DISABLE_GRAPHS`, `GGML_CUDA_FORCE_MMQ`, `GGML_CUDA_NO_VMM`, `GGML_CUDA_NCCL`, `GGML_CUDA_P2P`, `GGML_CUDA_ALLREDUCE`, `GGML_CUDA_NO_PEER_COPY`, `GGML_CUDA_AR_P2P`, `GGML_CUDA_FA_GEMM_PREC`, `GGML_CUDA_CUBLAS_COMPUTE_TYPE`, `GGML_CUDA_KQUANTS_ITER`, `GGML_OP_OFFLOAD_MIN_BATCH`.
9. `nsys`, `ncu`, `nvprof`.
10. no external `qr0n` number counted.
11. no unrelated classes in scope.

## External qr0n reference numbers, not counted

From `P100-PR-performance-priority.md`, not local results.

- `qr0n b10660 + 0001-0018`, `CUDA12 + sm_60`, `not submitted upstream`.
- `0001`, `0002`, `0003`, `0004`, `0005`, `0006`, `0007`, `0008`, `0009`, `0010`, `0011`, `0012`, `0013`, `0014`, `0015`, `0016`, `0017`, `0018`.
- `0001+0002 +33/+23`, `Q4_K +33`, `Q4_K +33%`.
- `0001-0005`, `0007+0008`, `FP16 MMVQ 2.03x`, `39.26 -> 79.57`, `39.26 -> 52.11`, `52.11 -> 79.57`, `Llama-3.1-8B Q4_K_M`, `Q4_K_M`, `Q4_K`, `Q5_K`, `Q4_K_XL`, `IQ4_XS`, `Q4_K dominated`.
- `0003+0004`, `+17/+9.6/+10.1`, `pp8192`, `tg128`, `pp2048`, `n_ctx`, `n_ubatch`, `n_seq`, `n_gpu_layers`, `nkvo`.
- `0005`, `f32<->f16`, `+5.1`, `+4.5`, `+4.6`, `pp16384`, `pp2048`, `real 7655`, `GGML_CUDA_CUBLAS_COMPUTE_TYPE`, `GGML_CUDA_FA_GEMM_PREC`.
- `0006 +70-90%`.
- `0009`, `+9.1`, `480 fewer launches`, `gated-delta-net`, `Qwen3.8`, `Qwen3.8-27B`, `n_ctx`, `n_seq`, `n_threads`, `n_ubatch`.
- `0010`, `+23.6% pp2048 at32k`, `+3.4`, `n_ctx`, `n_depth`, `n_ctx_train`, `n_threads`, `n_ubatch`, `f16 KV`, `GGML_CUDA_FA_GEMM_PREC=32`, `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32`, `GGML_CUDA_FA_QUANTS`.
- `0011`, `0016`, `+26.9`, `+24.2`, `+1.7`, `n_seq`, `n_seq_max`, `n_slots`, `n_streams`, `multi-sequence`.
- `0018`, `prefill`, `n_batch`, `n_ubatch`, `n_ctx`, `n_depth`, `n_seq`, `n_threads`.
- `Q4_K in situ ~517 GB/s`, `~95%`, `hgemm ~80%`, `~490 GB/s`, `FP16 ~15.80 TOP/s`, `FP32 ~8.68 TOP/s`, `INT8 ~3.95 TOP/s`, `INT32 ~2.81 TOP/s`.
- `CUDA graphs -1.4%`, `MMVQ fusion -2.1%`, `fusion wins`, `negative-results`.
- `GGML_CUDA_P2P`, `dual-socket 10.7x regression`, `single socket`, `dual socket`, `no P2P`, `GGML_CUDA_ALLREDUCE=none`, `GGML_CUDA_AR_P2P`, `GGML_CUDA_NCCL`, `P60`, `P100`, `Pascal`, `sm_60`, `CUDA12`, `GGML_CUDA_NO_VMM`, `GGML_CUDA_FA_QUANTS=all`, `GGML_CUDA_FA_ALL_QUANTS`, `GGML_CUDA_DISABLE_GRAPHS`, `GGML_CUDA_GRAPHS`, `GGML_CUDA_DISABLE_FUSION`, `GGML_CUDA_FORCE_MMQ`, `GGML_CUDA_KQUANTS_ITER`, `GGML_OP_OFFLOAD_MIN_BATCH`.
- no unrelated source classes in scope.

## User action needed to proceed

Provide local `qr0n/p100-llama-cpp` source or `0001`-`0018` patch files, for example:

```text
D:\llama\qr0n-p100-llama-cpp
```

No internet download will be performed. Without local source, remain `not tested`.
