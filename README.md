# SageAttention-RDNA4

Quantized attention for AMD Radeon RX 9070 / RX 9070 XT (RDNA4, `gfx1201`) on Windows, and on Linux
when built from source. It is a drop-in build of the `sageattention` package: ComfyUI users get it
through the usual `--use-sage-attention` switch, with no node and no code change.

> **v0.8 is faster than ComfyUI's own int8 attention, comfy-kitchen (`--use-ck-attention`), at every
> head size from 32 to 256**, and with an attention mask at the sizes measured (64, 96, 128, 256), with about the same error or less. At head_dim 128 (Krea2, Flux, Wan) a call
> takes 0.81–0.96 of comfy-kitchen's time, at 64 (SDXL, SD3.5) 0.87–0.96, at 40, 80 and 160 (SD1.5) 0.42–0.85,
> at 256 0.69–0.83. Its median error on 18 real captures at head_dim 128 is 0.0043 against 0.0049. It also
> has a causal mode, which comfy-kitchen does not. One kind of call is slower: a mask with a different bias for
> every score, 6 % at 8771 tokens.

Against the gfx12 port in [SageAttention PR #368](https://github.com/thu-ml/SageAttention/pull/368),
which this package builds on and falls back to, it is 1.2–1.4× faster on non-causal attention and
1.6–2.4× faster on causal attention, in fp16 and bf16, measured over the full call, with a third of
its error in fp16 and about half in bf16. Against PyTorch SDPA it is 2.2–2.5× faster non-causal and
2.8–3.4× faster causal with PyTorch 2.13. PyTorch 2.14 and 2.15 have a faster SDPA of their own: against 2.15's it
is 2.1–2.2× faster from 8771 tokens and 1.6× at 4096. Calls too short to gain from int8 are handed to SDPA.

## What's new in v0.8

- **Attention masks.** Calls that carry one (regional prompting nodes, LTX-Video 0.9's text attention, prompts a node
  has padded) used to run PyTorch's attention. They now run the int8 kernels, 2.2–3.7× faster with PyTorch 2.13 and
  1.5–2.5× with 2.15, with no change in ComfyUI. [Masked calls](#calls-with-an-attention-mask).
- **Kernels for every head size up to 256.** SD1.5 (40; its 80- and 160-wide layers are short calls that run SDPA
  except at high resolution), PixArt (72), HunyuanDiT (88) and 256-wide heads now run the int8 kernels instead of PR #368's path. [Every size against comfy-kitchen](#every-head-size).
- **The kernels' output at head_dim 64 and 128 is unchanged** from v0.7.2. Masked calls, and calls that moved between
  the kernels and SDPA (next point), do change.
- **Short calls go to SDPA more accurately**: below 3·2³⁰ multiply-adds at every head size (it was 2³¹, and 2³² at
  head_dim 64), and with few query rows, where SDPA was up to 4× faster. The number of rows depends on the PyTorch
  version, because SDPA got much faster in 2.14.
- **A wheel for Python 3.13** (PyTorch 2.13).

## What's new in v0.7.2

- **The default kernels are faster with the same output bits.** Against v0.7.1 a whole call takes
  0.94 of the time at Krea2's 8771 tokens (fp16 and bf16), 0.97 in NHD and on a 27 280-token fused
  call, 0.91–0.93 at 4096 tokens, and about 0.91 at head_dim 64.
- The output is bit-identical to v0.7.1 on all 18 real captures and every other shape tested.
- The first full release with the head_dim 64 kernels of the v0.7.1 pre-release, described next.

## What's new in v0.7.1 (pre-release)

- **head_dim 64 on the int8 P·V kernels** (SDXL, SD3.5, video models). Relative error 0.010–0.015
  on random inputs, against PR #368's 0.031–0.039. bf16 calls take 0.74–1.01× PR #368's time.
  fp16 calls take 0.78–1.02×, except at exactly 2048, 4096 and 8192 tokens: there PR #368 has an fp16
  fast path, 1.10–1.41× faster than this kernel, with 2.7× its error (0.038).
- head_dim 64 calls below 2³² multiply-adds go to SDPA (2³¹ before): this kernel catches up with
  SDPA later than PR #368's fast path did.

## What's new in v0.7

A robustness release: the default kernels' output and speed are unchanged.

- **NaN and Inf stay visible.** A non-finite element in Q, K or V used to be quantized to a finite
  value, so the output looked plausible where SDPA returns NaN. Now the query row, the head or the
  channel comes out non-finite, as under SDPA.
- **More calls go to SDPA instead of misfiring:** calls that need gradients (the kernels have no
  backward pass), empty calls, and gfx12 cards the PR #368 extension in the wheel was not built for,
  such as the RX 9060 XT without `SAGEATTN_SK1_GFX1200=1`.
- **The fallback kernels are more accurate on small V.** Their fp8 P·V scale now follows the largest
  V row: error 0.015 instead of 0.036 with V scaled by 0.05, and 0.0149 instead of 0.0157 at the
  real captures' own scale.
- `sageattn_varlen` and `qk_quant_gran="per_thread"` no longer fail with a `NameError`.
- Per-device caches, one log line per distinct failure, and a `--no-build-ext` build that checks the
  prebuilt extensions it packages.

## What's new in v0.6

- **int8 for both products.** Q·K and the attention weights times V both run on the int8 matrix
  instructions with exact int32 accumulation, in kernels shaped after comfy-kitchen's.
- **K scaled per tile.** One K scale per 16 keys on 64-key tiles where that costs no key more than
  2 bits, one per token on the tiles with outlier keys.
- **A Hadamard rotation of Q and K** on every head without one dominant K channel. It spreads K's
  outliers over all 128 dimensions before int8 and cut the median error from 0.0072 to 0.0043.
- **Queries and keys may differ in length** (non-causal), as when Qwen Image 2.1 attends over its
  cached text prefix: its sampler runs 12 % faster.
- **Short calls go to PyTorch's SDPA**, which is faster than any int8 path below 2³¹ multiply-adds
  per call, and exact. SDXL's cross-attention, for one, takes 0.33–0.64 of the time it did.
- **Causal attention** has 2.7–3.6× lower error than v0.5's kernel and takes 0.89–0.91 of its time.
- **bf16 uses int8 Q·K too**, so fp16 and bf16 get the same scheme.
- **A ComfyUI node for fp8_scaled checkpoints**, [below](#comfyui-node-for-fp8-checkpoints).
- **`sageattention.fp8_linear`**, an fp8 linear layer with one activation scale per token, for the
  layers fp8_scaled checkpoints keep at full precision ([below](#fp8-linear-layers)).
- `SAGEATTN_CK` is gone: ComfyUI's own `--use-ck-attention` does the same thing.

---

## Results

All timings are ratios measured in one process with the variants interleaved. On this card a
software clock check can confirm that the clock did not move during a block, but it cannot pin the
absolute clock, so absolute milliseconds are not quoted. [docs/METHOD.md](docs/METHOD.md) explains
why and how each cell was measured.

### Against comfy-kitchen (`--use-ck-attention`)

comfy-kitchen's time divided by this package's: **above 1 means this package is faster.** Same
tensors, comfy-kitchen 0.2.43, torch 2.13, B=1, H=48, D=128, non-causal; A/A twins within 0.7 %.

| | N = 4 096 | 8 771 | 16 384 |
|---|---|---|---|
| fp16, contiguous HND | 1.074 | 1.077 | 1.067 |
| bf16, contiguous HND | 1.080 | 1.070 | 1.061 |
| fp16, NHD as ComfyUI passes it | 1.064 | 1.087 | 1.072 |
| MiniMax-H3 fused QKV, bf16, H=56, at N = 27 280 / 31 248 / 61 488 | 1.06 | 1.05 | 1.05 |

For NHD input ComfyUI hands comfy-kitchen transposed views and copies its HND output back into NHD,
and that copy is counted, because it is part of what `--use-ck-attention` costs. comfy-kitchen has no
causal mode. A full Krea2 render takes about 2 % less time per step
with v0.8 than with comfy-kitchen ([below](#in-a-real-render)).

These tables were measured with comfy-kitchen 0.2.43. Version 0.2.45 (22 December 2026) takes 0.99–1.05 of
its time on sixteen call shapes with PyTorch 2.15, and v0.8 is faster than it on all sixteen.

### Every head size

This package's time divided by comfy-kitchen 0.2.43's (**below 1 means this package is faster**), whole calls
of 2048, 4096 and 9000 tokens in fp16 and bf16 on random inputs, lowest to highest of the six; and the median
relative error of each against fp64 attention, on 12 random inputs and on 13 real Krea2 and Klein captures cut
to that width, each in fp16 and bf16 (F193).

| head_dim | time, NHD as ComfyUI passes it | time, contiguous HND | error, random: this / comfy-kitchen | error, real: this / comfy-kitchen |
|---|---|---|---|---|
| 32 | 0.56–0.62 | 0.59–0.66 | 0.0240 / 0.0243 | 0.0086 / 0.0100 |
| 40 | 0.76–0.85 | 0.74–0.83 | 0.0224 / 0.0224 | 0.0093 / 0.0100 |
| 48 | 0.70–0.79 | 0.76–0.80 | 0.0251 / 0.0248 | 0.0060 / 0.0071 |
| 64 | 0.87–0.93 | 0.91–0.96 | 0.0303 / 0.0297 | 0.0077 / 0.0087 |
| 72 | 0.64–0.72 | 0.65–0.71 | 0.0259 / 0.0255 | 0.0051 / 0.0058 |
| 80 | 0.69–0.77 | 0.71–0.76 | 0.0265 / 0.0255 | 0.0055 / 0.0062 |
| 88 | 0.68–0.76 | 0.67–0.76 | 0.0283 / 0.0285 | 0.0045 / 0.0055 |
| 96 | 0.61–0.75 | 0.61–0.78 | 0.0270 / 0.0278 | 0.0052 / 0.0061 |
| 128 | 0.81–0.94 | 0.89–0.95 | 0.0322 / 0.0322 | 0.0050 / 0.0059 |
| 160 | 0.42–0.58 | 0.42–0.58 | 0.0313 / 0.0380 | — |
| 192 | 0.47–0.49 | 0.47–0.51 | 0.0362 / 0.0393 | — |
| 256 | 0.69–0.73 | 0.71–0.83 | 0.0354 / 0.0363 | — |

comfy-kitchen has kernels 64, 128 and 256 wide and pads the other sizes up to them.

### Calls with an attention mask

Times faster than PyTorch 2.13's SDPA, which served these calls before v0.8 (2.15's is faster: against it four masked
calls gain 1.5–2.5×), and than comfy-kitchen 0.2.43. fp16 NHD calls as
ComfyUI passes them, B=1, random inputs (F196).

| call | mask | against SDPA | against comfy-kitchen |
|---|---|---|---|
| head_dim 128, 48 heads, 8771 tokens | padded keys | 2.87× | 1.08× |
| | bool, per query and key | 2.96× | 1.17× |
| | 0 / -inf, per query and key | 2.90× | 1.16× |
| | a bias per score | 2.35× | 0.94× |
| head_dim 256, 18 heads, 4352 tokens | padded keys | 3.75× | 1.43× |
| head_dim 96, 24 heads, 4352 tokens | padded keys | 2.43× | 1.54× |
| head_dim 64, 24 heads, 4352 tokens | padded keys | 2.50× | 1.10× |
| | a bias per score | 1.87× | 1.01× |
| cross-attention, head_dim 128, 8000 queries, 1024 keys | padded keys | 2.33× | 1.15× |
| cross-attention, head_dim 64, 12 000 queries, 512 keys | padded keys | 2.61× | 1.12× |

The error is comfy-kitchen's to within 16 % on every mask tested. Krea2, Z-Image, Flux, Wan, MiniMax-H3, SDXL and LTX-2 pass no
mask in a normal ComfyUI run, and neither do Qwen-Image and Ideogram 4 unless a node pads the prompt, so nothing changes for them.

### Against PR #368 and PyTorch SDPA

Our time divided by PR #368's on the same tensors, full call including quantization. Below 1.0
means faster. B=1, H=48, D=128, contiguous HND, median of 15 interleaved repetitions
(`bench/bench_attention.py`).

| N | fp16 non-causal | fp16 causal | bf16 non-causal | bf16 causal |
|---|---|---|---|---|
| 4096 | 0.73 | 0.64 | 0.72 | 0.61 |
| 8771 | 0.70 | 0.42 | 0.70 | 0.41 |
| 16384 | 0.80 | 0.50 | 0.80 | 0.49 |

MiniMax-H3's fused-QKV views (bf16, H=56): 0.76 / 0.77 / 0.80 at N = 27 280 / 31 248 / 61 488.
Against PyTorch SDPA the full call is 2.2–2.5× faster non-causal, 2.8–3.4× causal and 2.6× on
H3's views (PyTorch 2.13).

### In a real render

Krea2 Turbo (fp8_scaled), 1664×1216, 8 steps, PyTorch 2.15 with ROCm 10.2, no custom nodes; seconds
per sampling step, median of 6 renders after the first of each server:

| | s per step |
|---|---|
| **v0.8** (`--use-sage-attention`) | **2.13** |
| comfy-kitchen 0.2.43 (`--use-ck-attention`) | 2.17 |
| v0.4 (`--use-sage-attention`) | 2.18 |
| PyTorch's attention (`--use-pytorch-cross-attention`) | 2.45 |

Attention is well under half of a step here, so a call that is 9 % faster than comfy-kitchen's makes
the whole step about 2 % faster. On an fp8 checkpoint the [node below](#comfyui-node-for-fp8-checkpoints)
is worth more: with v0.6 and PyTorch 2.13 its per-token fp8 layers saved 11 % of each step
(2.03 instead of 2.28 s at 1672×1256).

### Short calls and the first call

Each call timed on its own (synchronized, median of 40), fp16, B=1, H=48, D=128, non-causal, time
divided by PR #368's. Calls below 3·2³⁰ multiply-adds (B·H·Nq·Nk·D, here up to 512 tokens) run
PyTorch's SDPA, which is faster there than any int8 path, and exact. Measured with v0.6 and PyTorch 2.13; the SDPA of
2.14 and 2.15 is faster than this row (F198). Single calls this short vary by
about ±5 % from run to run (an A/A twin of v0.6 read 0.30 / 0.35 / 0.64 / 0.79 / 0.78 / 0.76).

| N | 130 | 288 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|
| **v0.6** | **0.29** | **0.34** | **0.63** | **0.78** | **0.77** | **0.76** |
| v0.6's int8 kernels (`SAGEATTN_SDPA_SHORT=0`) | 0.63 | 0.65 | 0.83 | 0.77 | 0.77 | 0.76 |
| comfy-kitchen | 0.66 | 0.70 | 0.91 | 0.85 | 0.83 | 0.77 |
| PyTorch SDPA | 0.31 | 0.35 | 0.64 | 0.87 | 1.27 | 1.63 |

Short head_dim 64 calls gain the most: on NHD calls as ComfyUI passes them, SDXL's cross-attention to 77 text tokens takes 0.33–0.64 of PR #368's time
and a 1 024-token self-attention 0.78–0.81.

Nothing is compiled at run time and the default path does not import Triton. In a fresh process in
ComfyUI's environment the first call takes 0.02 s (v0.5: 0.08 s; v0.3.0, which compiled Triton
kernels on first use: 1.9 s; PR #368's path: 0.24 s). There is no 32-bit limit on sequence length.

### Accuracy

Q is quantized to int8 per token. K is quantized to int8 after its per-head mean is subtracted, with
one scale per token, or one per 16 keys on 64-key tiles where that costs no key more than 2 bits. On
heads without one dominant K channel, Q and K are first rotated by the same 128-point Hadamard
transform, which leaves Q·K unchanged and spreads K's outliers. V is int8 with one scale per channel
and one per 64-key tile, and the attention weights are unsigned int8 against each tile's own maximum.

Relative RMS error of the full call against fp64 attention on 18 real captures from Krea2 and
Flux2-Klein (lower is better). These are the int8 kernels' errors (`SAGEATTN_SDPA_SHORT=0`); by
default the six 288-token captures run SDPA and come out exact.

| | v0.6 | v0.5 | PR #368's path | comfy-kitchen |
|---|---|---|---|---|
| all 18, median, fp16 | **0.0043** | 0.0139 | 0.0126 | 0.0049 |
| all 18, median, bf16 | **0.0078** | 0.0226 | 0.0144 | 0.0081 |
| Krea2, 8 771 tokens, median of 8 blocks, fp16 | **0.0034** | 0.0113 | 0.0074 | 0.0040 |
| the same, bf16 | **0.0039** | 0.0157 | 0.0077 | 0.0045 |
| Krea2 block 0 (extreme keys), 3 captures, fp16 | **0.007–0.014** | 0.022–0.025 | 0.025–0.175 | 0.010–0.051 |

- **Against PR #368:** lower error on all 18 captures in fp16 (at most 0.58× of it) and on 17 of
  18 in bf16. The exception is a capture where exact attention computed in bf16 is itself worse
  than PR #368's path: rounding the inputs to bf16 dominates there, and v0.6 matches exact bf16
  attention.
- **Against comfy-kitchen:** lower error on 17 of the 18 captures in fp16 and 16 in bf16, and 1.3–3.7×
  lower on Krea2's first block.
- **Causal:** 2.7–2.8× lower error than v0.5's causal kernel in fp16, 3.5–3.6× in bf16.
- **K is always smoothed.** Stock ComfyUI passes `smooth_k=False`, which is ignored on gfx12.
  Subtracting the per-head key mean before quantizing is exact in real arithmetic, and it is what
  makes int8 K work on layers where most keys share one direction.

A note on comparing images: in an 8-step sampler a change of 3·10⁻⁶ in the text conditioning alone
moves the final latent by 4–58 %, and the same run repeated can land on a different trajectory. So
per-image differences are mostly trajectory divergence, not precision; the per-call errors above
are the measure of precision.

### In a video model (MiniMax-H3, w4a8 int4, 864x480, 124 frames)

Measured with v0.3's kernels; v0.6's are 1.22–1.26× PR #368's speed on these views, against
v0.3's 1.09–1.14×. H3 fuses q, k and v into one projection, so they arrive as views into a single
tensor whose rows are `3*H*D` apart; the kernels read that layout in place. End to end in the same
workflow, the sampling phase took **0.950** of PR #368's time at 4 steps and **0.847** at 8 steps,
same checkpoint and seed.

---

## Install

The prebuilt wheels target exactly this stack:

- Windows 10/11, Python 3.12, or 3.13 with PyTorch 2.13
- AMD Radeon RX 9070 or RX 9070 XT (`gfx1201`); the RX 9060 XT (`gfx1200`) is opt in, see below
- PyTorch `2.13.0+rocm10.0.0`, `2.14.0+rocm10.1.0` or `2.15.0+rocm10.2.0` (the ROCm Python packages
  AMD publishes for gfx120X), installed with its `[device-gfx1201]` extra. There is one wheel for each;
  the ones with `-214-` and `-215-` in their names are for 2.14 and 2.15, the `cp313` one is for Python 3.13

Download the wheel for your PyTorch from [Releases](../../releases) and install it into the Python
environment that runs your models. For ComfyUI that means ComfyUI's own venv. Close ComfyUI first. If you already have
v0.8.0 for another PyTorch, add `--force-reinstall`: the wheels share a version number, and pip skips the install without it.

```
python -m pip install --no-deps sageattention-2.2.0+amd.gfx12.11-cp312-cp312-win_amd64.whl       # PyTorch 2.13
python -m pip install --no-deps sageattention-2.2.0+amd.gfx12.11-214-cp312-cp312-win_amd64.whl   # PyTorch 2.14
python -m pip install --no-deps sageattention-2.2.0+amd.gfx12.11-215-cp312-cp312-win_amd64.whl   # PyTorch 2.15
python -m pip install --no-deps sageattention-2.2.0+amd.gfx12.11-cp313-cp313-win_amd64.whl       # PyTorch 2.13, Python 3.13
```

`python -c "import torch; print(torch.__version__)"` tells you which PyTorch you have. The kernels
in all four wheels compute bit-identical output; calls short enough to run SDPA use PyTorch's own
kernel, which can differ between PyTorch versions. Installed next to the wrong PyTorch, the import
stops and names the version it needs. Without the `amd-torch-device-gfx1201` package that the
`[device-gfx1201]` extra installs, PyTorch's own kernels fail with `hipErrorInvalidKernelFile`. `--no-deps` keeps pip from touching your PyTorch
install.

### Linux

There is no prebuilt Linux wheel, but the kernels load on Linux too, thanks to
[boxwrench](https://github.com/boxwrench) ([#1](https://github.com/IxMxAMAR/SageAttention-RDNA4/pull/1)).
It was tested on a Radeon AI PRO R9700, which is also `gfx1201`, under Ubuntu 24.04 with PyTorch
`2.9.1+rocm7.2.1`. Build from source with `PYTORCH_ROCM_ARCH=gfx1201`;
[docs/LINUX.md](docs/LINUX.md) has the steps. The build records the PyTorch version it was built
against, so a source build against your own PyTorch passes the runtime check without any override.

## Use

```python
from sageattention import sageattn

out = sageattn(q, k, v, tensor_layout="HND", is_causal=False)   # q, k, v: (B, H, N, D)
```

ComfyUI: start it with `--use-sage-attention`.

A model or LoRA file can name the attention its layers run (`<layer>.comfy_attention.config`; in ComfyUI
since v0.38 for models and v0.40 for LoRAs). ComfyUI lets that win over `--use-sage-attention` without a message, so those layers run comfy-kitchen's attention,
not this package.

A call below 3·2³⁰ multiply-adds (B·H·Nq·Nk·D) or with few query rows (fewer than 1024; with PyTorch 2.13 512, or 192
with a mask or causal), without `return_lse`, runs PyTorch's SDPA, and so does
a call that needs gradients, an empty call, or a call on a gfx12 card the PR #368 extension was not
built for. The hand-written kernels take a larger call when **all** of these hold; anything else goes
to the gfx12 kernel from PR #368, with the same results contract:

- the GPU is `gfx1201` (or `gfx1200` with `SAGEATTN_SK1_GFX1200=1`), the HIP runtime resolves,
  and the code object loads;
- fp16 or bf16 inputs and a head_dim up to 256 for the int8 P·V kernels, 128 for the older ones;
- HND or NHD layout, contiguous or any view whose strides the kernel can address: the last axis
  contiguous, strides that are multiples of 8 elements, a 16-byte-aligned start. That covers the
  usual ComfyUI paths and the fused-QKV views MiniMax H3 passes;
- query length equal to key length, causal or not; or, for the int8 P·V kernels, a non-causal call
  with any query length against enough keys: 129 at head_dim 128, 65 at 64 to 96, 257 at 256;
- `return_lse=False`, `smooth_v=False`, and an attention mask only on a non-causal call. A masked call the int8
  P·V kernels do not take runs SDPA with its mask, never a kernel that would ignore it.

A call tries the int8 P·V kernels first (they need a positive `sm_scale`). Then an fp16 call at head_dim 128
tries v0.5's int8 Q·K kernel, then the fp8 kernel, then PR #368's; a bf16 one tries v0.5's bf16 kernel, then
PR #368's. At any other head_dim PR #368's is next.

| environment variable | effect |
|---|---|
| `SAGEATTN_SDPA_SHORT` unset | default: calls below 3·2³⁰ multiply-adds, or with fewer than 1024 query rows, run PyTorch's SDPA (PyTorch 2.13: 512 rows, 192 with a mask or causal) |
| `SAGEATTN_SDPA_SHORT=0` | keep them on the int8 paths |
| `SAGEATTN_SK1_BACKEND` unset | default: use the kernels where they apply, fall back silently elsewhere |
| `SAGEATTN_SK1_BACKEND=0` | never use them |
| `SAGEATTN_SK1_BACKEND=1` | strict: raise instead of falling back when the kernels cannot load or the GPU is not `gfx1201` |
| `SAGEATTN_SK1_I8PV` unset | default: the int8 P·V kernels first, v0.5's kernels for a call they do not take |
| `SAGEATTN_SK1_I8PV=0` | v0.5's kernels only, bit-identical to v0.5.0 for calls with `smooth_k` on |
| `SAGEATTN_SK1_I8PV=1` | strict: raise for a call the int8 P·V kernels cannot serve (too few keys, `sm_scale <= 0`) or when they fail to load |
| `SAGEATTN_SK1_INT8` unset | default: int8 Q·K for fp16 calls |
| `SAGEATTN_SK1_INT8=0` | fp8 Q·K for fp16 calls, bit-identical to v0.1.0 for calls with `smooth_k` on (this also skips the int8 P·V kernels for fp16) |
| `SAGEATTN_SK1_INT8=1` | strict, for a call the int8 P·V kernels do not take: raise instead of falling back when v0.5's int8 kernel is missing or fails to load, or when the head_dim is not 128 |
| `SAGEATTN_SK1_BF16` unset | default: bf16 calls use the hand-written kernel |
| `SAGEATTN_SK1_BF16=0` | bf16 calls go to PR #368's path, as in v0.1.0 |
| `SAGEATTN_SK1_BF16=1` | strict, for a call the int8 P·V kernels do not take: raise instead of falling back when v0.5's bf16 kernel is missing or fails to load, or when the head_dim is not 128 |
| `SAGEATTN_SK1_PROLOGUE` unset | default: quantize K and V with the prebuilt HIP prologue |
| `SAGEATTN_SK1_PROLOGUE=triton` | use v0.3.0's Triton prologue instead |
| `SAGEATTN_SK1_GFX1200=1` | allow the hand-written kernels on an RX 9060 XT (`gfx1200`). Off by default because nobody has run them on that card yet; the device always picks its own builds, so the switch does nothing on a `gfx1201` card |

The variables are read once, when the package is imported. `SAGEATTN_SK1_BACKEND=0` turns all the
`SAGEATTN_SK1_*` ones off; short calls still run SDPA unless `SAGEATTN_SDPA_SHORT=0`, and the
bit-identical rows above hold for short calls only with it. The kernel switches also exist per call:
`sageattn(..., sk1_backend=, sk1_i8pv=, sk1_int8=, sk1_bf16=)`.

Strict mode is about loading the kernels, not about the list above. A call outside it (`return_lse`, an unsupported stride pattern, tensors on a GPU other than the current one) still falls
back silently with a switch set to `1`.
To see whether a call is served, call `sageattention.sk1_backend.try_sk1_t1(q, k, v,
tensor_layout=...)` directly: it returns `(None, reason)` for a call it refuses.

If the kernels cannot be used on a gfx12 card, the package logs one line per reason and carries on with the
fallback. On any other AMD GPU `sageattn` raises an error, and ComfyUI then uses PyTorch's attention.

### ComfyUI node for fp8 checkpoints

[`comfyui/ComfyUI-ROCm-FP8-Fastpath`](comfyui/ComfyUI-ROCm-FP8-Fastpath) is a ComfyUI custom node for
fp8_scaled checkpoints (Krea2 Turbo, for one) on AMD GPUs. It adds no node to place in a workflow:
copy the folder into `ComfyUI/custom_nodes` and restart ComfyUI. On a ROCm build of PyTorch it
patches three things when ComfyUI starts, and on any other build it does nothing.

- **fp8 matmuls through hipBLASLt.** comfy-kitchen's per-tensor fp8 linear layers run on
  `torch._scaled_mm` (hipBLASLt), which takes 0.76–0.97 of the time of comfy-kitchen 0.2.41's own
  HIP kernel at the shapes measured; calls with K of 16384 or more stay on comfy-kitchen's kernel,
  where hipBLASLt is slower. comfy-kitchen before 0.2.25 had no fp8 matmul on HIP at all.
- **No fp8 transpose copy.** Layers that dequantize their weight do it from the contiguous storage
  instead of a transposed copy.
- **Per-token fp8 for the full-precision layers.** The layers an fp8_scaled checkpoint keeps at full
  precision (`full_precision_matrix_mult`, 96 in Krea2 Turbo) run through `sageattention.fp8_linear`
  instead of dequantize + 16-bit matmul. Needs this package, v0.6 or later. A Krea2 Turbo step at
  1672×1256 takes 2.03 s with them against 2.27–2.29 s without, 11 % less.

At startup the log shows what was applied:

```
[ROCm-FP8-Fastpath] ACTIVE: hipblaslt-gemm, stride-aware-dequant, per-token-fp8
```

If a ComfyUI update changes an interface the per-token part relies on, that part is skipped with a
warning naming what changed, and the rest still applies.

| environment variable | effect |
|---|---|
| `COMFYUI_FP8_PERTOKEN=0` | turn the per-token fp8 layers off |
| `COMFYUI_FP8_UNIFORM_QUANT=1` | run the full-precision layers as ordinary per-tensor fp8 instead (faster, less accurate; replaces the per-token part) |

### fp8 linear layers

v0.6 also ships `sageattention.fp8_linear.linear(x, w8, w_scale, bias=None)`: `x @ (w8 * w_scale)^T`
for fp16 or bf16 `x` and an e4m3 weight with one scale, computed in fp8 with one activation scale per
token. It is meant for the layers fp8_scaled checkpoints mark `full_precision_matrix_mult` (96 in
Krea2 Turbo), which ComfyUI otherwise runs as dequantize + fp16 GEMM. At Krea2's shapes it takes
0.61–0.70× the time of that path, with the error of the checkpoint's other fp8 layers. Neither
`sageattn` nor ComfyUI calls it on its own: the node above, or another patch, has to route those
layers to it. A call it does not take (other dtypes, a per-channel scale, K or N not a multiple of
16, K over 32 768, no code object for the GPU, or one autograd needs a gradient through) returns
`None`.

## Build from source

[docs/BUILD.md](docs/BUILD.md) covers the native extensions (`setup.py`, ROCm SDK,
`PYTORCH_ROCM_ARCH=gfx1201`) and rebuilding the kernels' code objects from `kernels/hip/` with
`tools/build_hsaco.py`.

## How this was built

- [docs/JOURNEY.md](docs/JOURNEY.md): the whole path, from a Triton kernel that lost to PR #368
  to hand-written kernels that beat it, including the dead ends.
- [docs/FINDINGS.md](docs/FINDINGS.md): every finding, confirmed or refuted, with its numbers.
  F174 is how v0.6 caught up with comfy-kitchen, F182 the rotation that made it more accurate, F175
  the fp8 linear layer, F176 why K is always smoothed, F185 why short calls go to SDPA, F190 what
  made v0.7.2 faster without changing a bit, F193 the other head sizes.
- [docs/METHOD.md](docs/METHOD.md): how measurements were taken, and the mistakes that shaped
  those rules.

## Limitations

- The prebuilt kernels target `gfx1201`, plus `gfx1200` behind a switch. The `gfx1200` builds have
  the same machine code as the `gfx1201` ones but have not been run on that card yet
  ([docs/GFX1200-TESTING.md](docs/GFX1200-TESTING.md)). Other AMD GPUs are not supported.
- Every speed and accuracy number here was measured on Windows. Linux results from two testers,
  with torch 2.9.1 and a torch 2.14 nightly, are in [docs/LINUX.md](docs/LINUX.md).
- The int8 P·V kernels serve head_dim up to 256. A wider head raises an error, as in
  PR #368, except in calls short enough for SDPA; ComfyUI then uses its own attention. The older fallback kernels
  are head_dim 128 only. The speeds at the sizes added in v0.8 are on random inputs. At head_dim 64, fp16 calls of
  exactly 2048 or 4096 tokens take 1.03–1.32× the time of PR #368's fp16 fast path, which has 2.7× the error (F189).
- A mask with a different bias for every score is up to 6 % slower than comfy-kitchen (head_dim 128, 8771 tokens). The
  masked calls were measured on random inputs. Hidden keys still count in the K mean and the V scales, so padding with
  values far larger than the real ones costs accuracy.
- A causal call with unequal query and key lengths raises an error, as in PR #368.
- comfy-kitchen is still a little more accurate on one of the 18 captures in fp16 and two in bf16.
- The int8 P·V objects are built with ROCm 10.1's compiler, the older objects with ROCm 10.0's; both
  load under all three PyTorch versions.

## A note from me

I've been busy with my day job and haven't had much time for this. I think the kernel itself could
still improve, but the returns are marginal now, and most of what is left is the HIP toolchain
rather than the attention kernel. If I could, I'd ship this with my own build of it -- but testing
and modifying it takes far too long on one GPU.

I've built this with AI coding tools. They wrote most of the kernel code, ran the tests across
the whole matrix and summarized the findings. I chose what to try, read the results and decided
what shipped, and nothing went in without passing the bit-for-bit and timing checks in
docs/METHOD.md. The failures are written up next to the wins in docs/FINDINGS.md.

v0.5 measured this package against comfy-kitchen and found it behind on both speed and accuracy.
v0.6 is the answer: int8 for both products, comfy-kitchen's lazy rescale and kernel shape, one K
scale per 16 keys only where it costs nothing, and a Hadamard rotation on the heads where it helps.
That made it as fast as comfy-kitchen and more accurate, with a third of PR #368's error. v0.7.1
runs the same kernel at head_dim 64, and v0.8 at every size up to 256.

## Credits and license

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

- [SageAttention](https://github.com/thu-ml/SageAttention) by the THU-ML group: the
  quantized-attention method and the package this builds on.
- The gfx12 port in [PR #368](https://github.com/thu-ml/SageAttention/pull/368) by [jammm](https://github.com/jammm) and [0xDELUXA](https://github.com/0xDELUXA), which
  provides the native fallback kernels and the baseline this work is measured against.
- [boxwrench](https://github.com/boxwrench), for Linux support in the kernel loader ([#1](https://github.com/IxMxAMAR/SageAttention-RDNA4/pull/1)).
- [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) by Comfy Org (Apache-2.0), whose int8
  attention kernel showed the lazy output rescale, the 1.5·2²³ accumulator seed and the kernel shape
  that v0.6's kernels use.
