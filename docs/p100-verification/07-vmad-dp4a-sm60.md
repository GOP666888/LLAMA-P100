# shinbunbun patch 01: VMAD-based emulated DP4A on sm_60

Source: `https://github.com/shinbunbun/llama-cpp-p100-patches`, patch `01-vmad-dp4a-sm60.patch` (1214 bytes), fetched with user authorization on 2026-12-07. The upstream project reports `+6.5-6.8%` decode on a single Tesla P100.

Applied cleanly to branch `p100-gp100-mmvq` at HEAD `593ffa5` (`common.cuh`). `git diff --check` clean. Pure `sm_60` path; CUDA 12.9.86, `CMAKE_CUDA_ARCHITECTURES=60`, no `__dp4a`, no Tensor Core, no CUDA 13, no VMM, no `n_cpu_moe`/`n_draft`/`n_spec`/`n_max`/`p_min`.

## Verification

Single P100, `CUDA_VISIBLE_DEVICES=0`, Qwen4-35B-A3B-UD-IQ2_XXS, 256K context (`LLAMA_ARG_CTX_SIZE=262144`), `-sm layer -fa on -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd.weight=CPU --no-host 0 -b 512 -ub 512 -t 4 -ngl 99 -nkvo 0`, interleaved `r=1 x3`, same binary arms from `D:\llama\gp100-pre-shin01` vs new build:

```text
old tg128 avg = 42.193205 t/s
new tg128 avg = 44.900104 t/s
+6.415487%
```

All three pairs favored the patched kernel.

`test-backend-ops test -o MUL_MAT -b CUDA0`, `max_nmse_err=5e-4`:

```text
IQ2_XS, IQ2_XXS, IQ2_S, IQ3_XXS, Q4_K, Q5_K, Q6_K, Q8_0 at m=1000,n=8,k=1024: OK
IQ2_XS m=16,n=1,k=256: OK
Q4_K m=4096,n=1,k=1024 and n=8,k=1024: OK
```

## Status

Meets the 5% threshold and has a numerical gate. Still not run locally: full `test-backend-ops`, KLD, `r=5`, deterministic output, PPL. These remain required before final quality sign-off. No `git push`.

Patch 02 (`mmvq-rows-per-block-sm60`, upstream `+23%`) does not apply cleanly against b13017's `mmvq.cu` and was not force-applied.
