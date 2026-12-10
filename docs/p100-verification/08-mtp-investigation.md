# MTP on Qwen4-35B-A3B-UD-IQ2_XXS, single P100

Investigated 2026-12-07 with user authorization to enable MTP flags. No voltage, clock, fan or other hardware-risk operation was performed. No source changes were made in this investigation; branch remains at `1f49f97`.

## Model facts

From `qwen4-shard1-gguf.json`: `nextn_predict_layers=1`; MTP tensors `blk.40.nextn.*` are `Q4_K` (3 tensors) + `F32` (3 tensors). The model therefore has an inline MTP head. `0007`'s 2-8 column kernels cover `Q4_K/Q5_K/IQ4_XS`, which can be used by speculative verification for dense/MTP projections. MoE expert `MUL_MAT_ID` tensors with `ids` still do not use the GP100 MMVQ path.

## Local measurements

Single P100, `CUDA_VISIBLE_DEVICES=0`, 4K context, `-c 4096 -b 512 -ub 512 -t 4 -ngl 99 -sm layer -nkvo -fa on -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd.weight=CPU --offline -st`, prompt `Write a concise technical explanation of Pascal GP100 and why full-rate half2 matters for quantized LLM decode.`, `-s 42 --temp 0 -n 128`.

```text
plain (no MTP)                  : 15.9, 16.1, 16.1 t/s  avg 16.033
--spec-type draft-mtp
  --spec-draft-n-max 3
  --spec-draft-p-min 0.2        : 23.4, 23.5, 23.4 t/s  avg 23.433  +46.2%
  --spec-draft-n-max 4
  --spec-draft-p-min 0.2        : 22.0, 22.1 t/s       slower than n-max 3
same MTP with
GGML_CUDA_GP100_MMVQ_DISABLE=1  : 21.9 t/s
same MTP with p_min default 0   : 22.4 t/s
```

So most of the MTP gain comes from speculative decoding itself on this workload; `0007` adds roughly another 1-2 t/s in the verify batch. This differs from Kmic's earlier result where MTP was nearly useless on his P100 workload, because model, context, quant types and verify shape differ.

## Quality risk

With fixed seed and temperature 0, generated text is not identical between plain and MTP:

```text
plain len 426, MTP n-max 3 len 449, MTP with 0007 disabled len 397, p_min 0 len 425
plain == disable == mtp == p_min0 : false
first plain/MTP difference near character 325, inside the answer body
```

The divergence is therefore not only from `0007`; the MTP verify/accept path itself changes greedy tokens on this model. Upstream qr0n reports lower KLD with `0007` on Qwen3.8-27B, but that is an external result and does not validate this Qwen4 model. No local PPL/KLD for MTP was run.

## Status

MTP is a large measured performance win (`+46%` at 4K, `+57%` to `+87%` in a 6-case quality sweep) but has an unresolved numerical/output-parity risk. Do not ship it as a lossless speedup. The original project constraints still forbid `n_draft`/`n_spec`/`n_max`/`p_min`; these were enabled only for this investigation.

## Multi-prompt quality sweep

`mtp_quality_check.py` ran 3 prompts x 2 seeds, plain vs MTP `n-max 3 / p-min 0.2`, temp 0, 64 tokens:

```text
plain/MTP identical: 2/6
p0 seed 42/123: first diff at char 108
p1 seed 42/123: identical
p2 seed 42/123: first diff at char 72
MTP tg 23.4-29.4 vs plain 15.5-15.7
```

The same sweep with `GGML_CUDA_GP100_MMVQ_DISABLE=1` also gave `2/6` identical, with MTP tg `20.9-27.0` vs plain `14.4-15.0`. Therefore the output divergence is not caused by patch `0007` or its multi-column fp16 path; it is intrinsic to this model's MTP verify/accept path under greedy decoding. `0007` still adds about `1-3 t/s` on top of MTP.

No KLD/logit comparison or long-context MTP test was run. Expert `MUL_MAT_ID` ids support was not ported; doing so would add speed but would not fix the output-parity issue.

## Root-cause investigation (external evidence and local isolation)

This output drift is a known class of upstream llama.cpp issue, not a Qwen4-MTP-head-specific defect found locally:

- Issue #25618: greedy `draft-mtp` / `draft-dspark` diverges from vanilla on quantized targets (Q4 breaks, bf16 OK); n-gram speculation on the same Q4 target stays lossless. Not Qwen-only (Gemma MTP also fails).
- Issue #23335: Qwen3.6 MTP `draft-mtp` changes deterministic output even with `--spec-draft-n-max 1` and all drafts accepted, so draft quality alone is not the explanation.
- Issue #29168: CUDA MoE weighted-reduction fusion changes floating-point accumulation order across experts; logit differences flip greedy argmax, dropping MTP acceptance `0.823 -> 0.481` and making drafted output differ from greedy output.
- Discussion #26611: fast-math on HIP similarly breaks greedy self-speculation exactness.

Local isolation with the same 6-case sweep:

- `GGML_CUDA_GP100_MMVQ_DISABLE=1`: still `2/6` identical.
- `GGML_CUDA_DISABLE_FUSION=1` on a divergent case: still different.
- Old binary `D:\llama\gp100-pre-shin01\llama-cli.exe` with neither VMAD nor `0007`: still `2/6` identical (`tg_plain 14.1-14.6`, `tg_mtp 20.3-25.9`).

Therefore the divergence is not caused by the local VMAD patch, the fp16 MMVQ patch, or the MTP head quality per se. It is the quantized-target / MoE verify-batch numerical path in llama.cpp's MTP implementation. Speed remains high, but exactness requires upstream fixes or a bf16/higher-precision target, neither available for this 23 GB model on 16 GB P100.

## Practical impact assessment

Two divergent cases re-run for inspection:

- `The capital of France is`: common prefix 108/177 chars (`0.61` of the longer output). Plain thinking says `answer is Paris. I should just answer directly and concisely.`; MTP says `answer is Paris. I should just answer concisely.` Final answer is `Paris.` in both. The drift is in the hidden/thinking wording, not the emitted final answer.
- `Write one sentence about the Tesla P100 GPU.`: common prefix 72/241 chars (`0.30`). At 64 tokens both outputs are cut off mid-sentence. At 128 tokens both give a single factual-looking sentence with incorrect P100 specs (both claim 128 SMs and tensor cores; plain also says 24 TFLOPS FP16 in some configs, MTP says FP64/memory bandwidth). The final wording/numbers differ, but there is no evidence that MTP systematically degrades factual quality; the base model already hallucinates these specs.

Concrete impact:

- Reproducibility/exactness: broken. `2/6` identical, and `n_draft`/`n_spec` configs change the stream.
- Semantic impact on simple factual answers: observed case still ends in the same answer.
- Semantic impact on open-ended/technical prose: wording and details can differ; both variants can be equally wrong.
- Speed: `+46%` at 4K, `+57%` to `+87%` in the 6-case sweep, with `0007` adding roughly `1-3 t/s`.
- No KLD/logit comparison was run, so distribution equivalence is unverified.

Recommendation: use MTP only where non-deterministic wording is acceptable and after a KLD check. Do not use it for reproducible benchmarks, exact-copy/code tasks, or where the hidden thinking/final wording must be stable.

## Corrected server sweep (no `-nkvo`; 384-token long technical prompt)

Earlier CLI/server numbers used `-nkvo` as if it were `-nkvo 0`; that flag disables KV offload on server/CLI and made all those numbers invalid. With the corrected command and `llama-server.exe` + `llama-server-impl.dll` fully rebuilt with embedded UI assets:

```text
config              tg (t/s)   draft acceptance
none                46.11      -
n-max 2, p-min 0.2  50.91      0.53552, mean len 2.05
n-max 3, p-min 0.2  46.42      0.40719, mean len 2.15
n-max 4, p-min 0.2  38.71      0.30149, mean len 2.13
n-max 3, p-min 0.5  47.18      0.69841, mean len 2.18
n-max 3, p-min 0.75 44.63      0.85526, mean len 2.09
```

For long/prose generation, `n-max 2 / p-min 0.2` is the only robust setting here (`+10.4%` over plain server). Higher `p_min` raises acceptance but drafts too rarely; `n-max 4` is worse. Short factual prompts can still favor `n-max 3`, so the win is prompt-dependent. Output parity risk remains as above.
