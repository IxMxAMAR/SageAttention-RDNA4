# Changelog

The heading gives the release and the wheel's version string. The `+amd.gfx12.N` part is a local
version identifier, so every wheel can be traced to the release it came from. The numbers below are
summaries; [docs/FINDINGS.md](docs/FINDINGS.md) has the measurements behind them and
[docs/METHOD.md](docs/METHOD.md) how they were taken.

## v0.8.0 — 2.2.0+amd.gfx12.11

**Attention masks, and the int8 P·V kernels at every head dim up to 256, each faster than comfy-kitchen's.
Models that pass a mask no longer run PyTorch's attention, and models with a head dim other than 64 or 128
no longer run PR #368's path.**

- **Attention masks** (F196): `sageattn(..., attn_mask=)` takes a bool mask or one added to the scores,
  anything that broadcasts to (B, H, Nq, Nk). ComfyUI finds the new argument by itself and sends masked
  calls to the kernels: regional prompting nodes, LTX-Video 0.9's text cross-attention, prompts a node has
  padded. Against PyTorch 2.13's attention, which served them before, padding, bool and 0 / -inf masks run
  2.2–3.7× faster (1.5–2.5× against 2.15's on four shapes), and 1.08–1.9× faster than comfy-kitchen; a mask
  with a different bias per score runs 1.9–3.0× faster than PyTorch 2.13 and 0.94–1.36× comfy-kitchen's speed. A mask that hides nothing gives the
  same bits as no mask, a row that may see no key is 0 as under SDPA, and an integer mask is refused. A masked
  call the kernels cannot take runs SDPA with its mask.
- **Kernels for head_dim 32, 40, 48, 72, 80, 88, 96, 160, 192 and 256** beside 64 and 128 (F193). A
  head dim between two of them is zero-padded to the next. Whole calls take 0.42–0.85 of comfy-kitchen
  0.2.43's time at these head dims (2048–9000 tokens, random inputs, NHD and HND, fp16 and bf16), and
  0.81–0.96 at 64 and 128.
  Before, calls at these head dims that were too long for SDPA (SD1.5's 40, PixArt's 72, HunyuanDiT's 88, 256-wide
  heads, SD1.5's 80 and 160 at high resolution) ran PR #368's path,
  which took 2.2–2.4× SDPA's time at 160 and had 0.038 relative error at 256.
- **Error level with comfy-kitchen's or lower** at these head dims. For 40 to 96, Q and K (not V) go to
  64 or 128 channels before the rotation, which spreads each row's rounding error over more channels
  (F194).
- **The kernels' output at head_dim 64 and 128 is unchanged**: those objects have the machine code of v0.7.2.
  Masked calls and the calls rerouted below do change.
- **One limit for short calls: 3·2³⁰ multiply-adds at every head dim** (was 2³¹, and 2³² at head_dim 64).
  Calls below it run SDPA. head_dim 64 calls between 3·2³⁰ and 2³² now use the kernel, head_dim 128 calls
  between 2³¹ and 3·2³⁰ SDPA; measured again after v0.7.2's speed-up (F192).
- **Calls with few query rows run SDPA whatever their size** (F198): fewer than 1024 rows with PyTorch 2.14 or
  newer, whose own attention is up to twice as fast on short calls as 2.13's; before that 512, and 192 with a mask
  or causal. Those calls took up to 4× SDPA's time.
- **head_dim 64 measured on real activations** (F191): H3's video VAE has 0.0020 median error against
  comfy-kitchen's 0.0030 and PR #368's 0.0086; its image VAE and SDPose are level with comfy-kitchen.
- **A wheel for Python 3.13** with PyTorch 2.13 (#4).
- Looked at and not changed: a better rule for which heads to rotate, which lowers the error on average
  and raises it on a known hard Krea2 capture (F195), and 4-bit Q·K for the directions of a head that carry
  little of its scores, whose time saved does not pay for its error (F197), and skipping tiles of keys that
  carry little weight in MiniMax-H3, for want of a cheap way to find them (F199). ROCm 10.2's
  compiler makes the kernels neither faster nor slower (F198).

## v0.7.2 — 2.2.0+amd.gfx12.10

**The int8 P·V kernels and their prologue are 3–9 % faster at head_dim 128 and about 9 % at
head_dim 64, with the same output bits.**

- **The tile loop carries fewer instructions around its matrix multiplies** (F190): K, V and scale
  tiles are loaded at a shared base plus a 32-bit per-thread offset instead of through a 64-bit
  pointer per thread, the WMMA seed and the LDS fragment addresses stay in registers across the loop,
  the row maximum of the seeded scores is an integer max, and the barriers fence LDS only. Each
  object takes whichever of two forms of the loop measured faster, and six head_dim 128 objects are
  built without clang's scheduling pass after register allocation (`tools/build_hsaco.py`).
- **The prologue divides by multiplying**: 96 of a thread's 98 divisions (at head_dim 128) are now
  a product with a reciprocal, corrected once on its exact residual. Rounding and the int8 clamp are
  one instruction each, V's tile is written to LDS already transposed, and the statistics pass keeps
  four rows in flight. The prologue alone takes 0.85–0.96 of its v0.7.1 time, 0.72 at head_dim 64.
- **Whole calls against v0.7.1**: 0.94 at Krea2's 8771 tokens in fp16 and bf16 (11.7 → 11.0 ms), 0.97
  for NHD and for a 27 280-token fused bf16 view (125.5 → 121.4 ms), 0.91–0.93 at 4096 tokens, 0.94
  at 16 384; 0.87–0.94 at head_dim 64, median 0.91 (2048–8192 tokens, random inputs).
- **Output is bit-identical to v0.7.1** on the 18 real captures and on random shapes at both head
  dims (fp16 and bf16, HND, NHD, causal, fused views; the fallback tiers too). The kernels compute
  the same arithmetic in the same order. The prologue's quotients can differ from a true division in
  the last bit in rare cases; none of the 5.7·10⁹ K and V codes compared differs, nor any scale or
  mean, with NaN and Inf in K and V included.
- A call whose keys would overflow the 32-bit offset ((head_dim − 1) · N_pad + 48 ≥ 2³², 33.8
  million keys at head_dim 128) goes to the older objects.
- The first full release with the head_dim 64 kernels of the v0.7.1 pre-release. Their accuracy
  numbers are still on random inputs only. The gfx1200 objects are built from the same sources with
  the same flags and have not been run on that card.
- Tried and not kept (F190): 256-row blocks (4–6 % slower), a ninth wave per execution unit (1–3 %
  slower), two row groups per wave, skipping tiles whose weights all round to zero (0.2–0.6 % for
  different output bits), and a prologue without the residual correction (codes change, no faster).

## v0.7.1 (pre-release) — 2.2.0+amd.gfx12.9

**head_dim 64 on the int8 P·V kernels: a third of PR #368's error at SDXL, SD3.5 and video shapes.**

- **The int8 P·V kernel and its prologue at head_dim 64** (`attn_i8pv_*_d64`, `kv_prologue_i8pv_d64`, built
  from the same sources). Relative error on random inputs is 0.010–0.015 against PR #368's 0.031–0.039.
  bf16 calls take 0.74–1.01× PR #368's time. fp16 calls take 0.78–1.02×, except at exactly 2048, 4096 and
  8192 tokens, where PR #368 has an fp16 fast path that is 1.10–1.41× faster than this kernel and has
  2.7× its error (F189). Calls from 65 keys are served; the head_dim 128 objects' machine code is unchanged.
- **head_dim 64 calls below 2³² multiply-adds go to SDPA** (2³¹ before): the kernel catches up with
  SDPA at about 4.6·10⁹.
- No real head_dim 64 activations were captured: the accuracy numbers are on random inputs, so this is a
  pre-release.

## v0.7.0 — 2.2.0+amd.gfx12.8

**NaN and Inf stay visible, more calls reach SDPA instead of misfiring, and the fallback kernels are
more accurate on small V. The default kernels' output is bit-identical to v0.6.1 on finite input and
their speed is unchanged.**

- **Non-finite input gives non-finite output.** `fmaxf` drops a NaN, so a NaN in Q, K or V (and an Inf
  in K on the default path) was quantized to a finite int8 or fp8 value: on v0.6.1 a NaN in Q or K gave
  finite output on every path, where SDPA gives a NaN query row or head. The amax and scale floors now keep a NaN (an integer
  max on |x|, equal to `fmaxf` on finite input). The int8 P·V kernels cannot carry it through their P
  bytes, so a non-finite Q row starts its row sum as NaN and a non-finite key sets its head's channel
  scales to NaN. Kernel time on Krea2's 8771-token calls: 0.994–1.000× v0.6.1's. The Triton fallback
  prologue (used only when the HIP prologue cannot load) and PR #368's extension still hide a NaN.
- **Calls that need gradients go to SDPA.** The kernels have no backward pass, so their output had no
  `grad_fn`.
- **gfx12 cards the extension was not built for go to SDPA** instead of launching code the extension
  does not have. The release wheels' extension is built for `gfx1201` only, so an RX 9060 XT without
  `SAGEATTN_SK1_GFX1200=1` now gets SDPA. The build stamp records the targets (`BUILD_ARCH`).
- **The fallback kernels' fp8 P·V scale follows the largest V row** instead of a fixed 1, which sent
  small-|V| weights into e4m3 subnormals. On the 18 real captures with V scaled by 0.05, the fp16
  int8 Q·K fallback's error is 0.015 instead of 0.036 and the bf16 one's 0.021 instead of 0.040; at
  the captures' own scale 0.0149 instead of 0.0157. The fallback tier's output bits change; the
  default int8 P·V kernels are not affected.
- **Empty calls go to SDPA**, and the native entry point checks its inputs with exceptions instead of
  `assert`s, which `python -O` strips.
- **`sageattn_varlen` and `qk_quant_gran="per_thread"` work again**: both raised `NameError` because the
  Triton kernels were bound lazily and these paths never bound them.
- **Strict mode re-raises** an `ImportError` from the prebuilt backend instead of falling back.
- **Per-device caches.** Loaded objects and the HIP prologue are kept per (arch, device), a failed
  load is remembered with its reason instead of retried on every call, and each distinct failure is
  logged once (up to 16) instead of only the first message per process.
- **`SK1_HIP_DLL` may not name a HIP runtime other than the one PyTorch loaded.**
- **`--no-build-ext` checks what it packages**: the stamp, both extensions for the running Python, and
  their sha256 when the stamp records it.
- **The gfx1200 probe** keeps its call on the kernels, compares against fp32 SDPA, lists the int8 P·V
  objects it used and checks that their gfx1200 builds are present, and writes its report even when
  the call fails.
- **The fp8 node's `comfy.ops` probe never raises** after its earlier patches are applied.
- **Dead code removed**: about 900 lines of unused Triton kernels, the bf16 Triton prologue and
  helpers with no caller. The Triton fallback quantizes only K and V (it used to quantize Q and drop
  it) and uses relative imports.
- Tried and not kept (F188): a dead-wave guard in the int8 P·V kernel (estimated 2.6 % at 4097
  queries) took 0.98–1.006× the time with an A/A twin as wide; reading the group K scale from LDS was
  neutral to 0.8 % slower; a V tile floor of 1e-30 instead of 1e-4 changed no real tile (none of
  114,304 was within 1000× of it) and made a synthetic 10⁷× outlier worse. The HIP and Triton
  prologues' K means differ by at most 2.3e-4 relative in output, with equal error; a test now holds
  them to 1e-3.

## v0.6.1 — 2.2.0+amd.gfx12.7

**A PyTorch 2.15 wheel, long MiniMax-H3 videos kept on the kernels, and fallbacks where calls could misfire. The
kernels and their output are unchanged.**

- **Wheels for PyTorch 2.13, 2.14 and 2.15** (`2.15.0+rocm10.2.0`, `-215-` in its name; the same build of v0.6.0 was
  added to that release on 2026-12-08). The kernels compute bit-identical output under all three.
- **MiniMax-H3 past about 99,900 tokens stays on the kernels.** Its single-batch q/k/v views into the fused QKV
  buffer have a batch stride past 2³¹ elements, and the stride rule refused that although a size-1 dim's stride
  never moves an address, so those calls fell back to PR #368's path. Size-1 dims are now passed with stride 0. The
  Triton prologue, the one part with 32-bit offsets, refuses calls past that range instead of relying on the old
  rule.
- **Python 3.13 builds from source.** `setup.py` tags the wheel for the interpreter that builds it and accepts
  Python 3.12 and 3.13. SimonSant built v0.6.0 for 3.13 on Windows with these two changes and measured it at the
  speed of the cp312 wheel (#4). The release wheels stay cp312.
- **The tests run from outside the checkout.** The fp8 node's tests skip when the node source is not next to them,
  and the Triton prologue bit-identity test skips when Triton is not installed (#4).
- **Tensors on a GPU other than the current one fall back** (`reason="device"`; `fp8_linear` returns `None`)
  instead of launching on the current device's stream with code objects loaded there. Outputs on one GPU are
  unchanged.
- **`fp8_linear` returns `None` for a weight or bias its launches would misread** (on another device, a bias that
  is not N values, a weight that is not 2-D), and a code object that does not load is tried once and logged, so
  the caller's own path serves the layer instead of every call raising.
- **F164 corrected:** PyTorch 2.14's `hipErrorInvalidKernelFile` on the test machine came from missing
  `amd-torch-device-*` packages, not from the driver (#4).

## v0.6.0 — 2.2.0+amd.gfx12.6

**As fast as ComfyUI's own comfy-kitchen attention and more accurate, with a third of PR #368's error.**

- **New default kernels: int8 Q·K and int8 P·V** (`attn_i8pv_*`, `kv_prologue_i8pv`) for fp16 and bf16, head_dim 128,
  every layout, causal or not. comfy-kitchen's `int8_attention` takes 1.00–1.01× their time on contiguous HND (fp16
  and bf16, 4k to 16k tokens), 1.00–1.05× on NHD (counting the output copy ComfyUI makes for it), 1.02–1.03× on
  MiniMax-H3's fused views, and 1.02× through ComfyUI's own attention functions on Krea2's calls; on Krea2's real
  8771-token activations the two are level. Against PR #368: 1.2–1.4× faster non-causal, 1.5–2.3× causal. Error on
  the 18 real captures: median 0.0043 in fp16 against comfy-kitchen's 0.0049, PR #368's 0.0126 and v0.5's 0.0139,
  lower than PR #368's on all 18. They use comfy-kitchen's lazy rescale and kernel shape, one K scale per 16 keys on
  64-key tiles where that loses at most 2 bits per key (per-token scales on the others, which keeps Krea2's outlier
  layers accurate), one launch per call and a seeded Q·K accumulator (F174, F177), and a 128-point Hadamard rotation
  of Q and K on heads without one dominant K channel (F182). bf16 now uses int8 Q·K too. Their K/V statistics take
  one launch, with the K mean from about 1024 sampled rows.
- **Queries and keys may differ in length** in non-causal calls (any query length against at least 129 keys). Qwen
  Image 2.1 attends over its cached text prefix that way, and those calls fell back to PR #368's path: they now take
  0.63–0.69 of its time with 2.6× lower error, and its sampler runs 12 % faster (F180).
- **Short calls go to PyTorch's SDPA.** Below 2³¹ multiply-adds per call (B·H·Nq·Nk·D) SDPA is faster on gfx12 than
  any int8 path, and exact: SDXL's cross-attention takes 0.33–0.64 of its previous time, head_dim 128 calls of
  130–512 tokens at 48 heads 0.38–0.79, Krea2's text-fusion calls 0.11–0.37 (F185). `SAGEATTN_SDPA_SHORT=0` keeps
  them on the int8 paths.
- **K is always smoothed.** Stock ComfyUI calls `sageattn(..., smooth_k=False)`, and without the key mean
  subtracted int8 K breaks on layers with extreme keys: Krea2's first block went from 0.008–0.015 relative error to
  0.20–0.36, on PR #368's path as well. The subtraction is exact and costs under 1 %, so `smooth_k=False` is now
  ignored on gfx12 (F176).
- **`sageattention.fp8_linear`**: an fp8 e4m3 linear with one activation scale per token (HIP quantize,
  `torch._scaled_mm`, HIP rescale; object `fp8_rowquant`), for the layers fp8_scaled checkpoints keep at full
  precision. 0.61–0.70× the time of dequantize + fp16 GEMM at Krea2's shapes, with the error of the checkpoint's other
  fp8 layers (F175). `sageattn` does not use it.
- **A ComfyUI node for fp8_scaled checkpoints**, `comfyui/ComfyUI-ROCm-FP8-Fastpath`: comfy-kitchen's fp8 matmuls
  through hipBLASLt (0.76–0.97 of the time of comfy-kitchen 0.2.41's own HIP kernel; K of 16384 and up stays on
  comfy-kitchen's), dequantization from the contiguous weight, and the full-precision layers through `fp8_linear`.
  It logs what it applied and skips any part whose ComfyUI interface changed (F179). A Krea2 Turbo step at 1672×1256
  takes 2.03 s with the per-token layers against 2.27–2.29 s without, and the same with this package's attention as
  with comfy-kitchen's (2.03 / 2.03 against 2.03 / 2.02 s).
- The CPU cost of a call drops from about 100 to 72 µs, and the first long call in a Krea2 render takes 4–6 ms
  instead of 93 ms (F178).
- `SAGEATTN_SK1_I8PV=0` (or `sageattn(..., sk1_i8pv=False)`) turns the new kernels off; `SAGEATTN_SK1_INT8=0` does too
  for fp16. head_dim 64, fewer than 129 keys and `sm_scale <= 0` keep the previous objects. With the new kernels
  off and `SAGEATTN_SDPA_SHORT=0`, output is bit-identical to v0.5.0 for calls with `smooth_k` on (the default).
- Short calls: 0.29–0.63 of PR #368's time from 130 to 512 tokens at 48 heads (SDPA), 0.76–0.78 from 1024 to 4096
  (v0.5: 0.77–1.03). The first call takes 0.02 s.
- The unshipped head_dim 64 prologue path and two unused helpers are gone; the loader closes the
  code object file after reading it.
- `tools/gfx1200_probe.py` now shows the object the device would actually load (it always printed
  the gfx1201 name).
- A test guards v0.5's first-call fix: the default path must not import Triton.
- Same two Windows wheels as v0.5.0: PyTorch `2.13.0+rocm10.0.0`, and PyTorch `2.14.0+rocm10.1.0`
  with `-214-` in the name.

## v0.5.0 — 2.2.0+amd.gfx12.5

**A clean-up release, measured against ComfyUI's own int8 attention. The kernels compute the same
bytes as v0.4.0.**

- **The first call no longer imports Triton.** The default path imported the Triton prologue module
  for one helper, and importing Triton runs a `rocm-sdk` subprocess. In ComfyUI's environment the
  first call drops from 0.48 s to 0.08 s, now below PR #368's 0.24 s.
- **Kernels named after what they do.** `sk1_t6i` is now `attn_int8qk_f16`, `h34_prologue` is
  `kv_prologue`, and so on, with one `.gfx1201.hsaco` / `.gfx1200.hsaco` naming scheme. The machine
  code is byte-identical; docs/BUILD.md has the old-to-new table. Environment variables and the
  Python API are unchanged.
- **Dead code removed.** Three objects nothing could route to (`sk1_t4a1`, `sk1_d64`, the unshipped
  `sk1_d64b`), their loaders, research-only kernel sources, and most of the backend's research-diary
  comments.
- **Compared with comfy-kitchen** (`--use-ck-attention`): it is 6–11 % faster per call and its
  full-call error on real activations is 0.35–0.41× this package's (median). The README says so.
- **Accuracy claims corrected.** The README's "more precise than PR #368 on all ten captures" came
  from comparing Q·K schemes in isolation. End to end, the fp8 P·V makes this package's error about
  1.5–2× PR #368's on ordinary layers; PR #368 is still 4–7× worse on layers with extreme keys.
- Same two Windows wheels as v0.4.0: PyTorch `2.13.0+rocm10.0.0`, and PyTorch `2.14.0+rocm10.1.0`
  with `-214-` in the name.

## v0.4.0 — 2.2.0+amd.gfx12.4

**The quantization step before the kernel is now hand-written HIP as well, so short calls are about
even with PR #368's instead of up to 1.6× slower, and nothing is compiled on first use.**

- **A HIP prologue replaces the Triton one.** Every call quantizes K and V before the attention
  kernel runs. That used to be 3–4 Triton launches with a JIT compiler behind them. It is now 1–2
  launches of a prebuilt code object, on every default path (fp16 with int8 Q·K, fp16 with fp8
  Q·K, bf16; contiguous, strided and fused-QKV layouts). What that changes:
  - **Short calls are faster.** Timed one at a time, a call of 288 to 1 024 tokens takes 0.85–1.13
    of PR #368's time, where v0.3.0 took 1.12–1.59. Production sizes are unchanged within noise.
  - **No compile on first use.** In ComfyUI's environment with an empty Triton cache, the first
    call takes 0.48 s instead of 1.9 s, and nothing is compiled.
  - **No 2^31-element limit.** v0.3.0 stopped serving at about 100 000 tokens at H3's layout,
    because the Triton prologue computed offsets in 32 bits. The HIP prologue uses 64-bit offsets.
  - **Same output.** With `smooth_k` off, the quantized bytes and the attention output are
    bit-identical to v0.3.0, including all-zero rows, values past fp8's range, and NaN/Inf. With
    `smooth_k` on, the key mean is now summed in fp64, which is deterministic and more accurate
    than the old fp32 sum. A small share of outputs therefore differ from v0.3.0 by rounding, with
    the same error against exact attention.
  - `SAGEATTN_SK1_PROLOGUE=triton` brings back v0.3.0's Triton prologue.
- **RX 9060 XT (gfx1200), opt in.** The wheel carries gfx1200 builds of every kernel the default
  paths use. Their machine code is byte-identical to the gfx1201 builds, but nobody has run them on
  a 9060 XT yet, so they stay off unless `SAGEATTN_SK1_GFX1200=1` is set. The device always picks
  its own builds. If you have the card, [docs/GFX1200-TESTING.md](docs/GFX1200-TESTING.md) says
  what to run and what to send back.
- **The build records the torch it was built against.** The runtime check compares against that
  stamp instead of a hard-coded `2.13.0+rocm10.0.0`, which is what wheels for other torch versions
  and for Linux need.

Not in this release:
- **head_dim 64** still uses PR #368's kernel. A head_dim 64 kernel on the new prologue was built
  and measured, and it is still 1.03–5.3× slower than PR #368's. That needs its own design.
- **ROCm 10.1 / PyTorch 2.14** came later, on 2026-10-29 (#3): a second Windows wheel,
  `sageattention-2.2.0+amd.gfx12.4-214-cp312-cp312-win_amd64.whl`, built against
  `2.14.0+rocm10.1.0`. Same code; it passes 97 of 97 tests on two machines and its output is
  bit-identical to the 2.13 wheel. PyTorch 2.14 itself needs a recent driver (it failed on
  32.0.31041.1004 and runs on Adrenalin 26.8.1 and 26.10.1).
- **A Linux wheel.** Linux runs from source; Linux testing of this release happens in a pull
  request.

## v0.3.0 — 2.2.0+amd.gfx12.3

- **Fused q/k/v views are served.** MiniMax-H3, and any model that fuses q, k and v into one
  projection, passes them as views of one tensor, so a row's stride is three heads wide. Those
  calls used to fall back to PR #368's path without saying so. The acceptance rule is now the raw
  launch's own requirement, and a refused call carries its reason.
- **Against PR #368 at production sizes** (N = 27 280 to 99 792): 0.87–0.94 of its time. In a real
  MiniMax-H3 w4a8 render at 864x480 and 124 frames, the sampling phase took 0.950 (4 steps) and
  0.847 (8 steps) of PR #368's time.
- **Linux runs from source**, thanks to [boxwrench](https://github.com/boxwrench)
  ([#1](https://github.com/IxMxAMAR/SageAttention-RDNA4/pull/1)). The wheel is Windows-only.
- The version strings in `setup.py`, `sageattention/__init__.py` and `sageattention/_version.py`
  agree again.

Known issue outside this package: with the ROCm-int8 ComfyUI pack's `OTUNetLoaderW8A8`, the first
forward pass of a w4a8 checkpoint hung the driver on the test machine (6 of 6 attempts). ComfyUI's
own `UNETLoader` handled the same checkpoint 5 times out of 5.

## v0.2.0 — 2.2.0+amd.gfx12.2

- **int8 Q·K is the default for fp16**, head_dim 128. Calls it cannot serve fall back to the fp8
  kernel, then to PR #368's path.
- **bf16 runs on the hand-written kernels**, also by default (fp8 Q·K; there is no int8 bf16
  kernel).
- `SAGEATTN_SK1_INT8=0` and `SAGEATTN_SK1_BF16=0` restore v0.1.0's behaviour exactly. `=1` makes
  the switch strict: it raises when its kernel is missing or fails to load.

## v0.1.0 — 2.2.0+amd.gfx12.1

- First release: a hand-written HIP fp8 attention kernel for fp16, head_dim 128, used by default on
  gfx1201, with a silent fallback to PR #368's path everywhere else and on any load failure.
