# Pascal internal AllReduce patches 0003 + 0004

Source: `https://github.com/qr0n/p100-llama-cpp`, fetched with user authorization on 2026-12-07.

- `0003-CUDA-enable-the-internal-AllReduce-on-Pascal.patch` (4307 bytes)
- `0004-CUDA-run-the-AllReduce-copy-engine-H2D-on-its-own-st.patch` (8560 bytes)

Base is branch `p100-gp100-mmvq`, HEAD before this change `49a8bb8` (patches 0007+0008 already applied). Target is `ggml/src/ggml-cuda/allreduce.cu`, preset `p100-sm60`, `CMAKE_CUDA_ARCHITECTURES=60`, CUDA 12.9.86, two Tesla P100-PCIE-16GB, `sm_60`, no Tensor Core, no `__dp4a`, no `cp.async`, no VMM, no CUDA 13. Do not set `GGML_CUDA_P2P` on this dual-socket machine.

## Applied changes

`0003`: the internal chunked AllReduce is allowed on `GGML_CUDA_CC_PASCAL` instead of only Volta+. Pascal has no `__nanosleep`; the spin backoff uses `clock64()` with `GGML_CUDA_AR_SPIN_BACKOFF_CYCLES=128`, which was already present in b13017. The device gate is lowered to `GGML_CUDA_CC_PASCAL`. Without this, `-sm tensor` falls back to a generic f32-through-host-RAM copy plus a separate add kernel.

`0004`: the copy-engine H2D direction runs on its own non-blocking stream with explicit events. Two hunk contexts in `ggml_cuda_ar_pipeline_free` did not apply and were manually updated to synchronize and destroy `p->streams_h2d[i]` alongside `p->streams[i]`. Four other hunks applied cleanly.

Only `allreduce.cu` changed. No `Q4_K` `_p100`, `IQ2_XXS iq2xxs_grid_sh`, `vecdotq-p100.cuh`, or custom IQ2 NC kernel is included.

## Verification

`git diff --check` clean. Build `D:\llama\build-p100-gp100-mmvq`, target `llama-bench`, succeeded.

A/B with old binary `D:\llama\gp100-mmvq-old-bin` (same 0007+0008 source, without 0003/0004), interleaved `r=1 x3`, `CUDA_VISIBLE_DEVICES=0,1`, `-sm tensor -fa on -ctk q8_0 -ctv q8_0 -ts 1/1 -nkvo 0 -b 512 -ub 512 -t 4 -ngl 99 -d 0`:

```text
old pp512 avg = 755.685614 t/s
new pp512 avg = 860.438415 t/s   +13.862%
old tg128 avg =  37.853182 t/s
new tg128 avg =  41.129679 t/s    +8.656%
```

Both exceed the 5% threshold. The win is consistent in every interleaved pair.

## Status and limits

Local numerical validation completed on 2026-12-07 against the previous commit `49a8bb8`, using old worktree `D:\llama\llama.cpp-gp100-old` and build `D:\llama\build-p100-gp100-old`.

- `llama-perplexity`, same corpus `README.md`, `-c 512 -b 512 -ub 512 -t 4 -ngl 99 -sm tensor -fa on -ctk q8_0 -ctv q8_0`: old `PPL = 3.2111 +/- 0.24001`, new `PPL = 3.2289 +/- 0.24174`, delta `+0.0178`, far below either error bar.
- `llama-cli`, prompt `The capital of France is`, `-s 42 --temp 0 -n 32`, same tensor/FA/KV flags: output text is identical between old and new. Prompt/generation rates differ only because of the AllReduce perf change.

Still not run locally: KLD, full `test-backend-ops`, `r=5`, long-context real prompts. Upstream qr0n reports perplexity 3.5372 before / 3.5330 after for 0003 and identical results with `GGML_CUDA_AR_BF16_THRESHOLD=0`; that remains an external result, not needed for the local comparison above.

No `GGML_CUDA_P2P`, no `GGML_CUDA_GRAPHS_PRE_VOLTA`, no `n_cpu_moe`, `n_draft`, `n_spec`, `n_max`, `p_min` or `n_cpu_draft` was used. No `git push`.
