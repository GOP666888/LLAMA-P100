# GP100 fp16 MMVQ patches 0007 + 0008

Source: `https://github.com/qr0n/p100-llama-cpp`, patches `0007-CUDA-GP100-sm_60-fp16-matrix-vector-path-for-batch-1-8.patch` (79720 bytes) and `0008-CUDA-GP100-Q8_0-IQ4_NL-MMVQ-split-K-over-the-block-s.patch` (10189 bytes), fetched with user authorization on 2026-12-06.

Base: llama.cpp `91d32af`, preset `p100-sm60`, CUDA 12.9.86, MSVC 19.44.35222.0, `CMAKE_CUDA_ARCHITECTURES=60`, `sm_60`, pure `sm_60`, `GGML_CUDA_CC_PASCAL=600`, `GGML_CUDA_CC_DP4A=610`, `GGML_CUDA_CC_VOLTA=700`. `nvidia-smi CUDA Version=13.0` is driver capability; `nvcc V12.9.86` is toolkit. No CUDA 13, no `mma`, no `__dp4a`, no `cp.async`, no VMM, no BF16/FP8/FP4 Tensor Core path, no `n_cpu_moe`, no `n_draft`, no `n_spec`, no `n_max`, no `p_min`, no `n_cpu_draft`, no `MoE`, no `MTP`, no `git push`.

## Applied changes

`0007` adds `ggml/src/ggml-cuda/mmvq-gp100.cu` and `mmvq-gp100.cuh`. It replaces the batch-1 quantized matvec path on `sm_60` with full-rate `half2` / `HFMA2`: activations converted once to fp16 with power-of-two pre-scaling, weights unpacked by `PRMT` into subnormal half bit patterns, accumulation in fp16 per sub-block then fp32. Coverage is `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ4_NL`, `Q8_0`, plus fused gate/up/SWIGLU and 2-8 column kernels for `Q4_K`/`Q5_K`/`IQ4_XS`. Kill switch: `GGML_CUDA_GP100_MMVQ_DISABLE=1`.

`0008` splits K over the block for `Q8_0` and `IQ4_NL` MMVQ.

Manual adaptation needed for b13017: two `ggml-cuda.cu` hunks moved to `fusion.cu`; include order changed. The Pascal fusion condition and `ggml_cuda_gp100_rms_norm_mul` call were applied to `ggml/src/ggml-cuda/fusion.cu`. The b13017 `test-backend-ops.cpp` has no `test_mul_mat_vec_fusion` class; the single added fusion test case was removed so the test binary builds. No `Q4_K` `_p100` port, `IQ2_XXS iq2xxs_grid_sh`, or `vecdotq-p100.cuh` from the other experiment is included here.

## Verification

`test-backend-ops test -o MUL_MAT -b CUDA0`, `max_nmse_err=5e-4`, `type_b=f32`, `n=1`:

`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `Q3_K` at `(m,k) = (24,5120)`, `(32,256)`, `(64,768)`: 21/21 `OK`.

Single P100, `CUDA_VISIBLE_DEVICES=0`, `Qwen4-35B-A3B-UD-IQ2_XXS`, 256K context, `-sm layer -fa on -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd.weight=CPU --no-host 0 -b 512 -ub 512 -t 4 -ngl 99 -nkvo 0`, same binary A/B with `GGML_CUDA_GP100_MMVQ_DISABLE=1` vs unset, interleaved `r=1 x3`, `tg128`:

```text
stock = 38.480168 t/s
GP100 = 43.999885 t/s
+14.344314%
```

`pp512` with the same A/B: `572.259403 -> 571.660760`, `-0.10%`, noise. MMVQ is batch-1 decode only.

`nvprof` with CUPTI path `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\extras\CUPTI\lib64` confirms the mechanism: `Q4_K` `25.229ms` (two kernels) becomes `gp100_mmvq_kq<type=12>` `17.830ms`; `Q5_K` `17.155ms` becomes `5.644ms`; `Q6_K` `20.864ms` becomes `16.547ms`; `quantize_q8_1` `10.596ms` becomes `3.071ms`. `gp100_prep_act` adds `6.905ms`. `IQ2_XS` `23.847ms`, `IQ2_XXS` `14.238ms`, `IQ2_S` `11.051ms`, `IQ3_XXS` `6.036ms` are unchanged.

## Status and limits

This is a verified decode improvement, not a claim of 100%+ and not above the 20% threshold. It is `+14.34%` and does not cover the IQ2 family. P100 has no Tensor Core, `mma`, `__dp4a`, `cp.async`, VMM, BF16, FP8, FP4; full-rate `half2` is the usable unit. `ncu` does not support `sm_60`; `nvprof` works only after adding the CUPTI DLL directory to PATH.

Not yet run locally for this specific patch set: `llama-perplexity`, KLD, deterministic `llama-cli` output comparison, full `test-backend-ops`, `r=5`, `pp2048`, `tg256`, interleaved long-prompt tests. The upstream author reports lower KLD, but that is not a local result. Do not claim numerical parity from the 21 filtered cases alone.

## Relevance to MTP (investigated 2026-12-07)

Local Qwen4 MTP head (`blk.40.nextn.*`) is `Q4_K` + `F32`, and the model has `nextn_predict_layers=1`. The `0007` fp16 path includes 2-8 column kernels for `Q4_K/Q5_K/IQ4_XS`, which are exactly the shape used by speculative verification.

External reports: qr0n measured `0007` MTP `26.15 -> 40.91 tok/s` (+56%) on Qwen3.8-27B, with a 5-token verify batch going from about `88 ms` to `60 ms`. Kmic's local P100 log shows why: `mul_mat_vec_q<ncols=5>` is `52%` of MTP GPU time and re-reads/re-unpacks each weight block five times; verify is also `24%` GPU idle with `14.5%` of wall in host accept/reject.

Local deterministic multi-column benchmark: `llama-bench -p 512 -n 0 -b 7 -ub 7`, same Qwen4 model, single P100, `-sm layer -fa off -ctk f16 -ctv f16`, interleaved `r=1 x3`:

```text
stock b13017 (no 0007) : 116.794 t/s
with 0007              : 133.567 t/s
+14.361%
```

This is not a full MTP end-to-end measurement; it only proves that the 7-column kernel path benefits. Full MTP requires CLI flags (`n_draft`, `n_spec`, `n_max`, `p_min`) that the current project constraints exclude, and expert `MUL_MAT_ID` weights with `ids` still do not use the GP100 path. No MTP flag was enabled locally.


Build output: `D:\llama\build-p100-gp100-mmvq`. Worktree: `D:\llama\llama.cpp-gp100-base`. No commit to upstream, no `git push`.
