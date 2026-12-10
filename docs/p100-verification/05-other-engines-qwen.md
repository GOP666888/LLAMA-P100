# Other Qwen-focused inference engines reviewed

Read-only investigation, 2026-12-07. No code from these projects was fetched or applied. All numbers below are claims from the upstream projects, not local P100 results.

## Haru-neo/qengine

`https://github.com/Haru-neo/qengine`, Apache 2.0. From-scratch CUDA engine for Qwen3.5/3.6 hybrid (GDN + attention), tuned for `sm_70` CMP 100-210 / V100 with throttled Tensor Cores, PCIe Gen1 x1, no P2P. Explicitly does not support `sm_60` or earlier and says no DP4A means no support.

Upstream claims: 9B Q8_0 single GPU prefill `1.22-2.99x` llama.cpp, generation `+51%`; 27B 3-GPU prefill `1.45-2.86x`, generation `+53%`.

Techniques: route GEMM through DP4A int8 instead of throttled Tensor Cores; hand-written Q8_0 GEMM tile for prefill; custom FlashAttention-style layout with `FA_SK=4` split-K at long context (`+1.46x` 9B, `+1.34x` 27B prefill); `MLP_GATEUP_FUSED_KERNEL` shares one Q8_1 SMEM tile between gate and up (`+5-10%` prefill); multi-GPU prefill pipelining with per-GPU compute/D2H/H2D streams and double-buffered hidden chunks (9B dual GPU 18K `259 -> 720 t/s`); 3-bit KV via WHT + Lloyd-Max for 256K, with lower TG at long context; MTP/DFlash speculative paths with distribution-matched drafters. MoE path is explicitly experimental and unvalidated against real MoE weights.

Transferable to P100: split-K FA; cross-GPU prefill pipelining; gate/up fusion (already in local patch 0007); full custom path per hardware. Not transferable: DP4A, Tensor Core, sm_70-only kernels, and its unvalidated MoE path.

## haschka/qe

`https://github.com/haschka/qe`. CPU-only, single-model Qwen3.8-Flash-Next engine, plain C17, no ggml. Upstream claims prompt ingestion `1.7-1.8x`, generation `2.0x` vs llama.cpp on one Core Ultra 7 265.

Techniques: decode input recoded once to int8; dense IQ4_NL copy and routed experts both use `vpdpbssd` AVX-VNNI; load-time requantization to IQ4_NL and Q8_0 output head because the CPU reads those formats faster; atomic row cursor to avoid E-core barrier imbalance.

Transferable idea: load-time repack to a hardware-friendly layout. On P100, enlarging IQ2 weights to Q8_0/IQ4_NL is impossible within 16GB; a bit-width-preserving repack with pre-expanded signed half grid and 16B-aligned blocks is the plausible variant.

## gittensor-ai-lab/SparkInfer

`https://github.com/gittensor-ai-lab/sparkinfer`. Blackwell-native, no Python stack, NVFP4 checkpoints skip GGUF dequant. Upstream claims Qwen3.8-27B decode `+73-92%` and prefill up to `3x` vs llama.cpp, plus DSpark speculative decode `130.4` vs `88.6 tok/s` at 16K.

Transferable idea: skip dequant by using a hardware-native weight format. P100 has no FP4/Tensor Core, so the exact path is not available; the architectural lesson is that removing dequant from the hot path matters more than small instruction tweaks.

## llm.asm

CPU, Qwen3-0.6B. Upstream claims `18-36%` faster decode than llama.cpp across thread counts. Uses end-to-end int8, FP16 scales, huge pages, assembly kernels. Transferable idea only: end-to-end quant path, not partial dequant/requant. Hardware-specific instructions do not apply to P100.

## vLLM / SGLang / TensorRT-LLM

Optimized for Tensor Core GPUs, FlashAttention, paged KV, continuous batching, Marlin/AWQ/GPTQ kernels. Not a target for a single P100 at batch 1; useful only as architectural references.

## Conclusion for local P100 work

The engines above support the same rule found locally: a generic llama.cpp path leaves large gains on the table, but those gains come from rewriting the whole data path for one GPU and one model family. For Qwen4 on P100 the concrete unimplemented candidates are split-K FA, cross-GPU prefill pipelining, MoE fused topk/matvec/reduction, and bit-width-preserving repack of IQ2 blocks. None is a verified local result and no external claim is reused as a local speedup.

## Niko1221/Strata and jesdga95/basalt

Strata is MIT, supports Qwen4-35B-A3B with 11.49/22.64/28.08 GB packs. Its system-level design is the point: VRAM holds attention, DeltaNet mixers, routers, shared experts, output head, MTP draft layer and an adaptive expert cache; pinned RAM holds all experts and the CPU computes non-resident experts in place while the GPU computes resident ones; an SSD n-gram table is read a few rows per token; long prefill uses up to 8192-token chunks and streams the next layer's experts over PCIe while the current layer's attention runs.

Strata MTP: the model's own MTP layer drafts up to 3 tokens and one pass over all layers verifies them, reported `2.4-3.2 tokens/pass`; prompt lookup adds up to 5 tokens where acceptance pays. On an RTX 5070 with Qwen3.8-Flash-Next IQ3_XXS, an external report measured aggregate decode `141.3 tok/s`, acceptance `0.7694`, expert cache hit `94.5%`, experts over PCIe `0.63%`. An issue reports Basalt's self-distilled MTP dense layer improving decode by `+3.7%` at spec 3 and `+4.4%` at 32k versus Strata's default head.

Basalt `https://github.com/jesdga95/basalt` is an MIT fork of Strata retuned for Blackwell `sm_120`, with self-contained packs, DFlash 2 / MTP drafters, int8 KV, resident experts, expert profiles, and a tuned MTP dense layer. External claims are around `224 tok/s` for Qwen3.8 Flash Next. Nothing in either engine targets `sm_60`; both rely on hardware paths absent on P100.

## Why MTP is ineffective on P100

Local Kmic measurements are more relevant than the modern-GPU claims:

- MTP with the built-in head measured `32.94 tok/s` at `88%` acceptance, only `1.11x` over non-speculative decode. After other fixes it reached `~54.5 tok/s`, `1.27-1.30x` over plain decode, with a stated structural ceiling of `~53-55 tok/s` without a new batched-decode kernel.
- The verify step runs at `ncols=5`; `mul_mat_vec_q<ncols=5>` is `52%` of MTP GPU time and re-reads/re-unpacks each weight block five times. The marginal draft column costs about `55 us` against `116 us` for the first, so verification is not cheap on P100.
- MTP is host-sync bound: `24%` GPU idle and `14.5%` of wall in host accept/reject round trips. Pascal CUDA graphs did not help (`54.478` vs `54.028 tok/s`) because the path streams weights.
- qr0n reports A3B MoE prefers `-sm layer` and MTP was slower in every case tried; at roughly `50 tok/s` plain decode is too cheap for drafting to pay.

The modern Strata/Basalt MTP wins happen because their verify batch is cheap on much newer hardware and because the drafter is matched to the quantized model. On P100, IQ2-family weights have no efficient multi-column MMVQ, so a draft batch re-reads weights and destroys the win. The local Qwen4 GGUF contains `nextn_predict_layers=1`, so an MTP head exists, but the project constraints forbid `n_draft`, `n_spec`, `n_max` and `p_min`, and even if enabled there is no evidence it would pay on this GPU.

MTP would only become useful on P100 after a batched-decode kernel that reads and unpacks each weight block once for 2-8 columns, which is the same missing primitive that blocks IQ2 single-column optimization.

## P100 measurements for Strata and Basalt

Strata does have P100/sm_60 measurements; Basalt is Blackwell-only (`sm_120`) and has no P100 result.

Strata P100 facts from upstream docs/issues (external, not local):

- `STRATA_EXPERIMENTAL_SM60=1` with `-DCMAKE_CUDA_ARCHITECTURES=60`, CUDA 12 engine. `docs/OLDER_GPUS.md` and `docs/NVIDIA_V100.md` cover Pascal switches; `STRATA_SM60_PERF=0` turns the default sm_60 decode switch set off.
- Issue #1069: Qwen3.8-Flash-Next Q2_0 low-RAM (`--mmap-experts`, 40K context, 256 greedy tokens, 3 runs) measured `30.5 tok/s` on one Tesla P100 alone and `35.8-38.4 tok/s` with an RTX 2070 SUPER as helper expert cache.
- `docs/DETAILS.md`: engine 0.1.45.3, IQ3_XXS, 8 interleaved pairs, P100 bitwise decode set `36.56 -> 41.76 tok/s (+14.2%)`; with switches off the result was `0.991` of baseline. P100 512-token prompt time with `STRATA_PREFILL_CPU_SHARE` on was `4805 -> 3126 ms` (IQ3_XXS), with 1K tokens `6821 -> 5085 ms`; 2K/4K/16K unchanged.
- `STRATA_STAGE_PIN=1`: P100 with RAM capped at 24 GB `13.9 -> 15.0 tok/s (+8%, 6/6)`.
- Community benchmarks exist for 4x and 5x Tesla P100, and a 3-P100 layer-split report for 0.2.10 with MTP/DFlash2. These are multi-GPU or different-model results and are not transferable to the local single-P100 Qwen4 IQ2_XXS setup.

Basalt (`jesdga95/basalt`) is an MIT fork of Strata for NVIDIA Blackwell `sm_120`, with self-contained packs, NVFP4, resident experts, expert profiles and DFlash2/MTP. Its AGENTS.md says one Blackwell GPU, optionally more; its model packs target Blackwell. No P100/sm_60 support or P100 benchmark was found.

Interpretation: Strata's P100 gains come from a different engine and system-level design (expert cache, low-RAM mode, bitwise decode switch set, CPU-share prefill, Pascal VMAD fix), not from a single GGUF kernel patch. Its ~30-42 tok/s P100 numbers are on different models/quants; they do not prove that replacing the current local llama.cpp path would yield the same speed on Qwen4-35B-A3B-UD-IQ2_XXS. No download or engine swap was performed locally.
