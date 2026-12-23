# Findings catalogue

This is the record of what was tried, measured and decided while porting SageAttention's quantized attention to AMD RDNA4 (gfx1201, RX 9070 XT) on Windows, with the aim of beating the existing gfx12 port in SageAttention PR #368. It lists every numbered finding and every work track. Refuted and closed results are kept next to the wins: they are what stops the next person from repeating them.

The work went through six phases.

1. **A Triton fp8 kernel.** The gap to PR #368 was diagnosed, levers were tried and closed, accuracy work was done (per-token fp8 scaling, `smooth_k`, `smooth_v`), and correctness bugs were found and fixed.
2. **Attempts to hand-edit Triton's compiled output.**
3. **A hand-written HIP kernel, SK1, and its variants.** `sk1_t1` (one softmax rescale per 64 keys) and `sk1_t4a1` (mask and skip work guarded by one branch) were wins; many other variants were refuted.
4. **Shipping.** Packaging behind a flag, then default-on with fallback; a real-world fp8 overflow found when a render went black, and its fix; end-to-end tests in a diffusion model; widening the input envelope; then int8 Q·K and bf16 kernels, made the defaults in v0.2.0.
5. **Around the kernel.** Fused-QKV views served (v0.3.0), the Triton quantization step replaced by hand-written HIP, RX 9060 XT builds behind a switch (v0.4.0), and two things that did not pay off: a second head_dim 64 kernel and ROCm 10.1.
6. **Measured against comfy-kitchen, and a clean-up.** ComfyUI's own int8 attention turned out faster and more accurate; the full-kernel error was traced to fp8 P·V; the first call stopped importing Triton; the kernels were renamed and dead objects removed (v0.5.0).

## How to read an entry

Each entry gives the question that was asked, the result with its key numbers as the project's records state them, and a status.

| status | meaning |
|---|---|
| confirmed | the claim or measurement stands |
| refuted | the hypothesis or prediction was shown false, or the claim was later retracted or overturned |
| closed | a route judged not worth pursuing, without a cleaner refutation |
| shipped | the change went into the shipped default or the package |
| open | unresolved, never run, or void and not redone |

Where a later result overturned or corrected an earlier one, both entries say so.

**Speed numbers are ratios.** The protocol the project settled on times the candidates inside one process, interleaved, with an A/A twin (the same binary measured as if it were a second candidate) to give the noise floor of each block; the earliest findings predate parts of it, and the entries say where a number was later found to be affected. Absolute milliseconds depend on the GPU's clock state (see F073) and are not quoted. Unless an entry says "speedup" or "faster by", a ratio is candidate time divided by reference time, so below 1 means the candidate is faster. A few early entries use the opposite convention ("speed relative to PR #368") and say so. A ratio is labelled kernel-only (the attention kernel alone) or full-call (the whole call, including quantization); where an entry does not say, the source did not.

**Terms.**

- *PR #368, the incumbent (also "the fork"):* the gfx12 port in SageAttention PR #368 (HIP kernels), which this work set out to beat.
- *SDPA:* PyTorch's `scaled_dot_product_attention`, which runs AOTriton on this stack. *Prologue:* the quantization pass or passes that run before the attention kernel.
- *Shipped:* the project's own kernel in the state it was in at the time of the finding. *Production:* the SageAttention kernel that ComfyUI actually ran on this machine.
- *SK1:* the hand-written HIP kernel.
- *(1,48,8771,128):* batch, heads, sequence length N and head dimension of Krea2's self-attention, the "real" or "production" shape. N is the sequence length throughout.
- *`smooth_k`, `smooth_v`:* subtract the sequence-axis mean of K (or V) before quantizing, and account for it afterwards.
- *Frozen, pre-registered:* the question, the predictions and the decision rule were written down before the run and not edited afterwards; deviations are recorded separately. *Lever, non-lever:* a change that did, or did not, clear its frozen threshold. *Void:* a block or cell whose controls failed, so its numbers are not to be quoted.
- *Bracket:* an identical copy of a kernel carried alongside it in the same block to measure the timing artifact; "bracket-corrected" means corrected by it. *Slots, slots per `wmma`:* instruction-issue slots in the KV loop body, counted per `v_wmma` matrix instruction.

**Numbering.** F-numbers are the project's own finding numbers. Work tracks were numbered separately (H for the hand-edit and hand-kernel tracks, S for "stage" reports); here they have descriptive names with the original code in small text. Where a finding exists only as the pre-registration of a track, its number appears on the track's entry. There is no F048, no F103, and there are no stages S4, S26 or S29. Within a group, entries are in the order the work was done.

## Contents

**Phase 1: the Triton fp8 kernel**

1. [Baseline and early corrections](#1-baseline-and-early-corrections) (17 entries)
2. [Levers on the Triton loop](#2-levers-on-the-triton-loop) (17 entries)
3. [Build, driver and clock environment](#3-build-driver-and-clock-environment) (4 entries)
4. [INT4, sparsity and other routes that were costed first](#4-int4-sparsity-and-other-routes-that-were-costed-first) (7 entries)
5. [The production shape and the gap to PR #368](#5-the-production-shape-and-the-gap-to-pr-368) (19 entries)
6. [Accuracy: per-token fp8, smooth_k and int8 QK](#6-accuracy-per-token-fp8-smooth_k-and-int8-qk) (7 entries)
7. [Odd lengths, the EVEN_N mask and a shipped-kernel bug](#7-odd-lengths-the-even_n-mask-and-a-shipped-kernel-bug) (8 entries)
8. [Causal, long-sequence and end-to-end measurements](#8-causal-long-sequence-and-end-to-end-measurements) (6 entries)
9. [smooth_v: a lever that kept flipping](#9-smooth_v-a-lever-that-kept-flipping) (14 entries)
10. [The sv fold and the per-channel V scale](#10-the-sv-fold-and-the-per-channel-v-scale) (12 entries)
11. [The long-N gap and the last Triton stages](#11-the-long-n-gap-and-the-last-triton-stages) (17 entries)

**Phase 2: hand edits**

12. [Hand-editing Triton's compiled output](#12-hand-editing-tritons-compiled-output) (13 entries)

**Phase 3: the hand-written kernel**

13. [SK1: a hand-written HIP kernel](#13-sk1-a-hand-written-hip-kernel) (15 entries)

**Phase 4: shipping**

14. [Packaging, shipping and end to end](#14-packaging-shipping-and-end-to-end) (6 entries)

## 1. Baseline and early corrections

The first findings set the baseline: whether the incumbent builds and runs, what the hardware can do, where the Triton fp8 kernel stands against PR #368 and SDPA, and which early claims had to be corrected. Several entries here were corrected by findings further down; the correction is marked on both sides.

### F001 — The prebuilt PR #368 wheel does not load

**Question.** Can the prebuilt PR #368 gfx12 wheel be imported and used as the baseline on the current PyTorch/ROCm stack?

**Result.** No. The import fails with "DLL load failed while importing _qattn_gfx12_native". The first diagnosis blamed a PyTorch C++ ABI break and counted 26 of 53 `torch_cpu.dll` symbols and 1 of 65 `c10.dll` symbols as missing. The `torch_cpu` count was a `pefile` false positive (the DLL has 60,175 named exports and `pefile` reported 8,192). The real failure is a single missing `c10` symbol.

**Status:** confirmed (the wheel does not load). Its mechanism was corrected by F027.

### F002 — fp8 WMMA runs at about twice the fp16 rate

**Question.** Does fp8 WMMA on RDNA4 have a compute-rate advantage over fp16, or does quantization buy nothing?

**Result.** A register-resident WMMA loop measured fp16 at 108.3, bf16 at 97.3 and fp8 e4m3 at 195.6 TFLOP/s: an achieved fp8/fp16 ratio of 1.81 against a documented instruction-rate ratio of 2.0. The earlier reading that fp8 gives no advantage (equal instruction counts per kernel) was wrong, and an earlier 2048³ matmul test that showed 1.13× was memory-bound. A dedicated microbenchmark later measured the fp8 WMMA peak at 359.1 TFLOP/s against 199.6 for fp16 (ratio 1.799) with marginal issue costs of 8 and 16 ticks, so 195.6 was an achieved loop rate, not a ceiling (track H15).

**Status:** confirmed (fp8 is about 2× fp16 at the instruction level).

### F003 — Corrections on int8 dot, fp8 rate and the V-permute

**Question.** Which early assumptions were wrong: int8 `tl.dot`, the fp8 rate against peak, and the incumbent's V-permute?

**Result.** int8 `tl.dot` does compile and run when given `out_dtype=tl.int32` (`v_wmma_i32_16x16x16_iu8`, max abs error 0.0 against an integer reference), which corrects F002's statement. The measured 108.3 and 195.6 TFLOP/s are 69% and 62% of the 2400 MHz figure, so 195.6 is an achievable-loop rate, not a spec peak. The hypothesis that the incumbent applies NVIDIA's V-permute is falsified: its source has 0 matches for the permute, so the 1.31× regression reported against it is not a V-layout cost.

**Status:** confirmed. The finding's ranking of pipeline and LDS weak spots was later superseded (see F018).

### F004 — Folding V's scale into P

**Question.** Can per-channel V quantization, a sequence-axis reduction, be replaced by a per-row scale folded into P?

**Result.** The fold is algebraically exact. The per-tensor prologue became about 20–30× faster, and max error fell from 0.00615 to 0.00117 (B=1, H=8, N=8192, D=128). The file's "no accuracy downside" claim was partly falsified by F005 for V with per-channel offsets.

**Status:** confirmed (speed-up), with the accuracy claim limited by F005.

### F005 — Per-token V scaling fails on offset V

**Question.** Does per-token V quantization lose accuracy against per-channel scaling and `smooth_v` when V has a per-channel offset?

**Result.** On benign V, per-token is best (error 2.53e-2 against 2.88e-2 for per-channel and 3.38e-2 for `smooth_v`). With a per-channel offset of 6.0, `smooth_v` is 170× more accurate (4.54e-5 against 7.74e-3), and 29× with offset plus scale spread. With a single ×40 outlier token, per-token is 2.8× worse than per-channel. F086 later found that this last case does not reproduce in the project's kernel (0.936×, `smooth_v` better), because F005's table confounded centring with the change from per-token to per-channel scale; the two offset cases did reproduce.

**Status:** confirmed for the offset cases; the outlier case was overturned by F086. It falsifies the "no downside" claim in F004 and opens the `smooth_v` thread (F085 onward).

### F006 — Can Triton reach the hardware fp8 convert?

**Question.** Can Triton use the gfx1201 hardware fp8 convert instruction, or must the kernel move to HIP?

**Result.** The first version said it was unreachable, which was wrong. Inline asm with the `=v` constraint and an int16 dtype with `pack=2` works and is bit-exact against torch e4m3 (0 mismatches in 2^20 samples). The loop body drops from 2670 to 1108 instructions (BM=64, BN=64), a cut of 48–59%. At N=8192 with the 64/64/4 tile the time ratio against the default cast is 0.780 (default cast = 1.000), the fastest variant in 7 of 8 config/shape sets.

**Status:** refuted for the original conclusion ("Triton cannot reach the fp8 convert"); the corrected result stands and the hardware convert became the default.

### F007 — The incumbent is the fastest fp8 path

**Question.** Is PR #368's kernel really 1.31× slower than plain fp16 at N=8192, as issue #389 reported, once built from source here?

**Result.** Built from source and measured, it is 1.76× faster than SDPA at N=8192 non-causal, not 1.31× slower. Our fp8 kernel-only was 4% behind it at N=2048 and 35% behind at N=4096, with 50% end-to-end overhead at N=2048. Non-causal accuracy was comparable; the incumbent looked about 1.4× better on causal, which F014 later traced to a smoothing confound.

**Status:** confirmed. The premise that beating the incumbent would be easy was falsified.

### F008 — Fusing Q quantization into the kernel; the prologue is memory-bound

**Question.** Does quantizing Q inside the kernel and combining the K and V launches close the prologue deficit, and is the prologue instruction-bound?

**Result.** Fused Q is bit-identical (max difference 0.000e+00) and cuts the full-call time at N=2048 by 13% non-causal and 7% causal. Using the hardware convert in the prologue changed nothing, so the prologue is memory/latency-bound, not instruction-bound. Dropping the V prologue (fp16 P·V) is a net loss at causal=0, though 4.3× more accurate non-causally and 8.3× causally.

**Status:** confirmed.

### F009 — The prologue cost gap

**Question.** Why does the prologue cost far more end to end than its kernel time suggests at N=2048?

**Result.** A launch-geometry sweep found BLOCK_R=16 with 4 warps already optimal at N=2048 and within 3% at N=8192. Reusing buffers was not faster. A cold-L2 test explained the large-N gap (cold/hot 2.09× at N=8192) but not N=2048, where cold ran faster (0.50×) and the gap is host-side.

**Status:** closed (geometry and allocator levers are null). The host-overhead explanation was taken over and confirmed by F013.

### F010 — Our kernel against PR #368 at N=8192 causal

**Question.** At N≥4096, where does the fp8 kernel stand against PR #368, and can Triton pipelining close the non-causal gap?

**Result.** Speed relative to PR #368 (above 1 means ours is faster): at N=8192 causal our kernel-only is 1.05× and our end-to-end call 0.99× (parity); at N=8192 non-causal it is only 0.62× end to end (0.64× kernel-only); N=4096 is 0.68× non-causal and 0.83× causal end to end. A sweep of 12 tile configurations left none within 1.6× of the incumbent at N=8192 non-causal, and a `num_stages` retest closed Triton pipelining.

**Status:** confirmed for the measured numbers. The causal explanation was retracted by F016, and one resource row was a data error (corrected in F018).

### F011 — A 16-wide KV tile is worth about 20%

**Question.** Does a narrower KV tile (BN=16) recover speed at N=8192 non-causal, and is register pressure the lever?

**Result.** The 128×16 (4-warp) tile is 20% faster than 128×32 at N=8192 non-causal, moving speed relative to PR #368 from 0.63× to 0.75× (1.00× is parity). At N=8192 causal it reaches 1.11× of PR #368. The register-pressure hypothesis was refuted: a 64×32 tile with 165 registers and 0 spills was slower.

**Status:** confirmed. F018 later refuted the occupancy/LDS-capacity form of the explanation.

### F012 — A single-process table: an end-to-end win at N=8192 causal

**Question.** With all shapes re-measured in one interleaved process and the auto-selected tile, where do we stand against PR #368?

**Result.** In the first table, at N=8192 causal our end-to-end call takes 0.88× of PR #368's time (a 12% win) and is 1.59× faster than SDPA; the other five shapes lose (for example 1.30× at N=2048 non-causal and 1.32× at N=8192 non-causal, as ours/PR #368 time). A second run in the same file, after the kernel-only timing path was repaired, gives 0.90× end to end and 1.57× against SDPA at N=8192 causal, and adds kernel-only wins at both causal shapes (0.84× at N=2048, 0.83× at N=8192). In that second run the prologue is 23.5% of the end-to-end time at N=2048 causal.

**Status:** confirmed. Superseded by the definitive table in F015; the direction of the results did not change.

### F013 — The short-N prologue cost is host overhead

**Question.** Is the N=2048 prologue gap host-side launch overhead that CUDA-graph capture removes, with no effect at N=8192?

**Result.** Graph replay recovered 51.4 µs at N=2048 causal, 45.6 µs at N=2048 non-causal and 3.6 µs at N=8192 causal, matching the predicted gap of about 49 µs. End to end against PR #368 the ratio is 0.85× at N=2048 causal (a 15% win) and 0.88× at N=8192 causal, but 1.15× at N=2048 non-causal. Graphs need fixed shapes and static input pointers.

**Status:** confirmed. Graphs are not universal: they help at N≤4096 and F015 found them worse at N=8192.

### F014 — Correctness against a chunked fp32 reference

**Question.** Is the fp8 kernel numerically correct against PR #368 and an fp32 reference built from the same fp16 inputs?

**Result.** Non-causal max-abs error ratio ours/PR #368 is 0.99× (N=1024), 1.03×, 1.06× and 0.99× (N=8192): parity. Causal ratios were 1.41×, 1.71× and 1.57×, first read as a real 1.4–1.7× gap caused by `smooth_k`. fp16 SDPA is 50–200× more accurate than either fp8 path. Afterwards the causal comparison was found to be confounded (a smoothed incumbent against an unsmoothed kernel), and a "2.2× better" replacement claim did not reproduce (F021). The current position is parity non-causal and about 1.5× worse causal.

**Status:** confirmed for non-causal parity. The causal claim was corrected.

### F015 — The definitive six-shape table

**Question.** With every adopted change in one process, how do we compare to PR #368 and SDPA at each shape, and do CUDA graphs always help?

**Result.** Kernel-only ours/PR #368 time ratios (below 1 means ours is faster): 0.84 (N=2048 causal), 0.82 (N=8192 causal), 1.03 (N=4096 causal), 1.06 (N=2048 non-causal), 1.23 (N=4096 non-causal), 1.25 (N=8192 non-causal). Graph replay helps at N≤4096 (−16% and −17% at N=2048) and is worse at N=8192 (+1% non-causal, +6% causal). With graph replay the call beats SDPA at five of six shapes, by up to 1.50×.

**Status:** confirmed (reproduced twice). F022 corrected the "15–18% on causal shapes" summary: it covers two shapes, and at N=4096 causal the kernel is 5% slower (1.053×) where this file lists 1.03×.

### F016 — What the incumbent actually does

**Question.** How does PR #368's gfx12 kernel feed LDS, and is software pipelining with an async global-to-LDS copy possible on gfx1201?

**Result.** Assembling with `llvm-mc` shows that both `buffer_load ... lds` and `global_load_lds_dword` are rejected on gfx1201, and the incumbent's source has 0 matches for either. Its mechanism is `global_load_tr_b128` transpose loads plus lane-major LDS staging, with no async copy. The explanation given in F010 for the causal result is withdrawn.

**Status:** confirmed. Corrects F010.

### F022 — Baseline audit

**Question.** Is torch SDPA the strongest reachable attention baseline on gfx1201, and do the reported SDPA wins survive?

**Result.** The four SDPA variants are the same AOTriton `attn_fwd` kernel. At N=8192 non-causal the strongest SDPA moves the ratio from 1.459× quoted to 1.456× (1.478× measured), a correction of 0.2 percentage points. All five SDPA wins survive (1.100×, 1.324×, 1.406×, 1.478×, 1.699×) and the single loss deepens to 0.964× at N=2048 non-causal. N=4096 causal against PR #368 is 1.053× (about 5% slower). Because AOTriton has no fp8 keys, the comparison is fp8 against fp16, which any headline must state.

**Status:** confirmed. Corrects F015's causal summary.

## 2. Levers on the Triton loop

The Triton kernel was then tried against every lever the project could name: instruction counts, LDS layout, loop structure, scheduling hints, inline assembly and compiler settings. Most were closed by measurement or by reading the generated code. The one lever that converted to wall time was splitting the causal loop into two ranges (F025, F029, F030, F038).

### F017 — Removing P-conversion instructions gains nothing

**Question.** Does removing the reshape, split and interleave tail of the fp32-to-fp8 P conversion speed up the Triton kernel?

**Result.** `tl.reshape` and `tl.split` are free (byte-identical loop body); `tl.interleave` costs 66 `v_perm_b32` per iteration against a floor of 64. Extracting bytes before the split (PCAST=2) leaves the loop at 575 instructions and is within noise, at 1.011 / 1.008 / 1.010 against PCAST=1 in three replications (inside the 4–7% spread), and deleting the whole 78-instruction conversion tail (loop 575 → 497, an upper bound) is stated to buy 0% of wall time. A software cast (PCAST=0) is 1.48× slower than the hardware pack.

**Status:** closed (a negative result; instruction count of the P conversion is not the limiter).

### F018 — LDS capacity is not the non-causal limiter

**Question.** Does LDS capacity, through occupancy, explain the non-causal deficit against PR #368 on gfx1201?

**Result.** Taking LDS as a 64 KB per-workgroup limit that caps the kernel at 4 waves/SIMD, doubling occupancy still makes it slower: 4 waves/SIMD beats 8 by 1.1% (128×16 w4 against 64×16 w2), and the 7- and 8-wave configurations reach 0.38–0.64 of PR #368's throughput against 0.79 for the shipped tile. The earlier `num_stages` puzzle is solved: stage 3 loses to spills (256 registers and 48 spills against 235 and 0 at stage 1), and the earlier "ISA-identical" row was a transcription error. Its `v_fma` column is void (a whole-kernel count; the loop body has 18 FMA-family operations).

**Status:** refuted (the LDS-capacity hypothesis). S30 later showed that the premise "LDS binds at 4 waves" was an artifact of a misreported LDS pool: the VGPR file binds at 6 waves/SIMD32 and the effective LDS is 131 072 B per WGP.

### F019 — Non-MMA loop cost

**Question.** Can removing non-MMA loop instructions (`psc`, `adefer`, `qfold`, `vtrans`) beat the incumbent at non-causal shapes?

**Result.** As first written, `psc` gave −48 loop instructions and a 3.7–3.8% wall gain at N=8192, `adefer` removed 96 instructions but gave 1.00× and has a 34744× error, and `vtrans` failed its gate. The `psc` argument was later found to have been accepted and never forwarded, so every `psc` row is a same-binary self-comparison; its gain and its "bit-identical" claim are void. What stands: `vtrans` fails its gate, `adefer` is numerically broken, and instruction count does not order wall time.

**Status:** refuted (the central `psc` result is void). Corrected by F023.

### F020 — The first HIP kernel: correct, but 11.3× slower

**Question.** Once its non-determinism is fixed, is a hand-written HIP fp8 flash-attention kernel competitive with PR #368 or the Triton kernel?

**Result.** Non-determinism was fixed (run-to-run difference exactly 0) and the correctness gate passes, but at N=8192 non-causal the kernel is 11.3× slower than PR #368 and 8.9× slower than the Triton fp8 kernel. The cause is 256 VGPRs, the architectural maximum, with 464 spills. Stopping the PV loop from being fully unrolled (`#pragma unroll 1`) cut spills to 63 and bought 2.81× over its own earlier version, but the kernel still sits at the VGPR ceiling with 54784 B of LDS per workgroup, one workgroup per CU.

**Status:** closed ("a redesign, not a tweak"). The project returned to hand-written HIP with a different design in the SK1 kernel (tracks H6–H9).

### F021 — IEEE division cost, and a scheduling hint

**Question.** Does removing the 1361-instruction IEEE `fdiv` sequence give the ~15% the static count suggests, and are two free compiler levers worth enabling?

**Result.** The division fix is live as a default (`FDIV=1`): text 6392 → 2355 instructions, division sequence 1361 → 171, `s_delay_alu` 1072 → 110. The wall-clock gain is only 0.85–3.3% (0.0% at N=8192 causal) because all 1361 instructions were in the prologue and epilogue. `schedule_hint="attention"` is the larger lever, 0.946 of the time at N=8192 for both causal flags and a gain at five of six shapes (5–11% in the file's body, 5–13% in its summary), but it regresses N=4096 causal by 3.7% on the auto tile and needs a tile guard. A quoted "2.2× better" non-causal accuracy did not reproduce: ours/incumbent (`smooth_k=False`) is 0.85, 0.93 and 0.98 at N=2048, 4096 and 8192.

**Status:** shipped (the division fix); the hint was measured but not made a default. Corrects the replacement claim in F014.

### F023 — `psc` and `schedule_hint`: the gap did not close

**Question.** Do `psc` and `schedule_hint` close the non-causal gap to PR #368, and can an ISA predicate decide when the hint is safe?

**Result.** The best non-causal configuration (`schedule_hint="attention"`, shipped kernel, N=8192) is 1.2169× slower than PR #368 measured in the same process, so the gap did not close. `psc` had never actually been applied in F019; applied correctly it is worth about ±1.5% with an unstable sign. `schedule_hint` gives a real, bit-identical 4.8% at N=8192 non-causal. The best ISA-derived guard predicate scores 4 of 6, and the recommendation is to gate the hint on `BLOCK_N == 16`.

**Status:** confirmed (the gap did not close). Corrects F019.

### F024 — LDS bank conflicts and barriers

**Question.** Are LDS bank conflicts or the barrier structure behind the non-causal gap to PR #368?

**Result.** The conflicts are real and exactly 2.00× on all 64 gathers, but removing them (a transposed V load, 64 → 0 `ds_load_u8`) makes the kernel 7.9% / 9.5% slower: other waves hide the LDS-pipe cost. `psc` in the shipped kernel is worth 1.7%; an earlier 4.7% lead came from a codegen restructuring (1266 → 3025 instructions) and is withdrawn. The barrier structure (4 rounds per iteration against the incumbent's 2) is left as the sole surviving candidate.

**Status:** closed (real, but hidden).

### F025 — `PRE_LOAD_V` and the two-range loop split

**Question.** Does AOTriton's `PRE_LOAD_V`, or splitting the causal loop into two ranges, speed up the fp8 kernel?

**Result.** `PRE_LOAD_V` reaches the ISA but is 1.016×, i.e. 1.6% slower, at N=8192 non-causal (kernel-only). `SPLIT_LOOP=1` is a real causal win: 1.60× / 1.52× / 1.28× speedup at N=2048 / 4096 / 8192, bit-identical at N=8192, taking the causal ratio against PR #368 from 0.83× / 0.87× / 0.86× to 0.57× / 0.76× / 0.65× at those three shapes (below 1 is faster). Non-causally the split changes nothing.

**Status:** confirmed. The split numbers were re-measured in F029, F030 and F038.

### F026 — Reaching the incumbent's mechanisms through inline asm

**Question.** Can the incumbent's `global_load_tr` and its row-distributed rescale be reached from Triton through inline asm?

**Result.** `global_load_tr` is unreachable from Triton 3.7.1: every 64-bit operand variant aborted the compiler, including a control that used the native `global_load_b128`. The row-distributed rescale is a layout trade, not a missing mechanism. A later analysis found the stated reason for the abort was wrong (the aborts were LLVM constraint-count mismatches plus one unknown-constraint error); the conclusion that the instruction is unreachable stands.

**Status:** closed.

### F029 — `SPLIT_LOOP` benchmark

**Question.** How much does splitting the KV loop into two ranges speed up the causal kernel at each shape, and does it affect non-causal?

**Result.** Causal speedup (base time over split time, on the variant skeleton) is 1.60× at N=2048, 1.51× at N=4096 and 1.34× at N=8192. Against PR #368 the ratio moves from 1.62× to 1.01× at N=2048, from 1.58× to 1.03× at N=4096 and from 0.84× to 0.63× at N=8192 (below 1 is faster). Non-causal, `SPLIT_LOOP=0` and `=1` compile to the same AMDGCN, so there is no effect.

**Status:** confirmed. F030 found that the HIP event-pair timer under-reports with batch size, so the N=2048 and N=4096 parity claims here rest on an under-reported incumbent time.

### F030 — Porting `SPLIT_LOOP` into the shipped kernel

**Question.** Does the causal split-loop win survive the port into the shipped kernel?

**Result.** Yes, but smaller than on the variant skeleton at every shape, as pre-registered: 1.32–1.40× at N=2048, 1.35–1.46× at N=4096 and 1.26–1.29× at N=8192. Causally the kernel is now 1.1–1.75× faster than PR #368, where before the port it was 1.25× slower. The finding also showed the HIP event-pair timer under-reports as the batch size grows (wall/event 1–7% at `inner=10`, 1.4–4.1 at `inner=200–500`), which invalidates any table taken at `inner` ≥ 200.

**Status:** shipped. Corrects F029. F038 later re-derived the speedups, and N=4096 shrank to about 1.33×.

### F031 — Swapping the operand order (K·Qᵀ)

**Question.** Does computing S = K·Qᵀ avoid a transpose of P in the PV GEMM?

**Result.** No: it moves the transpose from P (once per KV iteration) to O (once, in the epilogue), as FlyDSL does. A compile-only census at six shapes shows 256 registers at all six (the cap, against 182–240 before), spills of 32–112 at five of six (against 0), twice the shared memory and a loop 22–116% longer. No timing was taken.

**Status:** closed (a loss by construction).

### F032 — The in-thread transpose setting

**Question.** Does `TRITON_HIP_USE_IN_THREAD_TRANSPOSE=1` change the compiled kernel on gfx1201, and what does it do to the PV-operand LDS byte gathers?

**Result.** Compile-only, nothing launched. At 4 of the 6 shipped shapes it drives the PV `ds_load_u8` count to exactly 0; the loop body shrinks 1182 → 701 (−40.7%), 648 → 470 (−27.5%) and 557 → 427 (−23.3%) with no new spills. At the N=8192 tile (128×16, 4 warps, causal and non-causal) the binary is byte-identical, because the pass does not fire.

**Status:** confirmed (the codegen change). The speed question was answered by F035 (null).

### F033 — Barrier census and the global V-load width

**Question.** Does a per-loop barrier-count difference explain the causal/non-causal asymmetry, and is the global V load already full width?

**Result.** The barrier hypothesis is dead: at the shipped default, causal and non-causal both emit exactly 4 × `s_barrier_signal` and 4 × `s_barrier_wait` per loop body at every shape. In the `SPLIT_LOOP=1` build, the faster one, the count is higher (14/14 against 4/4 at N=2048 and N=4096, 8/8 against 4/4 at N=8192). The global V load is `buffer_load_b128` only, 2048 B per iteration, which is exactly the V tile (ratio 1.000×) and coalesced.

**Status:** closed (barriers do not explain the asymmetry; the V load is already optimal).

### F035 — The in-thread transpose, timed

**Question.** Is the in-thread-transpose setting faster at run time, and is it numerically identical?

**Result.** Null. The corrected ITT/baseline time ratios are 0.9925 / 0.9932 / 0.9948 (event) and 0.9869 / 0.9847 / 0.9902 (wall) at three shapes, about 0.65% from 1 and inside the benchmark's own bracket (0.9960–1.0175×); the file's headline calls this "0.65% slower", which does not match the sign of its ratios. Output is bit-identical to the baseline at all four shapes tested. An earlier cross-process design had shown 13% faster; that was a measurement-order artifact, with the same baseline binary measuring differently after 4 s and 22.6 s of warm-up.

**Status:** confirmed (null). F038 did not reproduce this file's stated mechanism for the artifact (a boost decay) and found a queue-state effect instead.

### F037 — Emulated `exp2`

**Question.** What does replacing the hardware `exp2` with an exponent split plus a polynomial do to the emitted code?

**Result.** Codegen census only; nothing was launched or timed. With the emulation (degree 3) at N=8192 non-causal, `v_exp_f32` goes 18 → 0, `v_dual_mul_f32` 26 → 100 and the loop 551 → 561 (+1.8%) with 0 spills; at N=2048 and N=4096 non-causal the loop grows 557 → 764 and 865 (+37…+55%) with 32 spills. The prediction that a pairable split would dual-issue better missed (93 against 100 dual-issue multiplies), so the floor split stayed the default.

**Status:** open (codegen measured, run time never timed).

### F038 — Re-verifying the `SPLIT_LOOP` win

**Question.** Does the shipped causal speedup survive re-measurement with the warm-up defect fixed?

**Result.** Yes at all three causal shapes, and one number shrinks: N=2048 1.37–1.40× → 1.33–1.38×; N=4096 1.38× → 1.30–1.36× (pooled about 1.33×); N=8192 1.27× → 1.29–1.31×. The corrected headline is that `SPLIT_LOOP` is a 1.29–1.38× causal win. PR #368 was not measured here, so the earlier "1.13–1.75× faster than PR #368" is not re-confirmed.

**Status:** confirmed. Corrects F030 (N=4096 down, N=8192 slightly up) and F035's stated mechanism.

## 3. Build, driver and clock environment

Findings about the machine rather than the kernel: the first wheel (F027), GPU crashes and wedges (F028, F034), and a clock-state problem that voided a day of absolute timings but not the ratios (F073). They are the reason this catalogue quotes ratios.

### F027 — Building and verifying the wheel

**Question.** Can the gfx12 SageAttention port be built into a verified wheel that works on gfx1201?

**Result.** The wheel `sageattention-2.2.0+amd.gfx12.1-cp312-cp312-win_amd64.whl` was built and passed 22/22 checks. A real ComfyUI-length call at N=16384 ran with max abs error 3.5554e-03. A static ABI check found the project's own extension compatible (`torch_cpu.dll` 53/53, `c10.dll` 63/63), while the third-party wheel is missing 1 of 65 `c10` symbols, which corrects F001's count of 26.

**Status:** shipped (the wheel). Corrects F001.

### F028 — Driver crash forensics

**Question.** Was the GPU wedge a display crash, and can it be attributed to the project's kernels?

**Result.** The machine had bugchecked with `0x116` VIDEO_TDR_ERROR nine times since 2026-07-08, with zero Display 4101–4104 events: timeout recovery had never succeeded. Attribution to the project's kernels is not established: no Windows-side fault record ties a kernel launch to a wedge. The health probe had returned "ok" on a wedged device (a false pass) and was fixed.

**Status:** confirmed (a display crash, not attributable to the kernels).

### F034 — The gfx1201 wedge reproduces from compiles alone

**Question.** What triggers the device wedge seen even when no kernel is launched?

**Result.** With only Triton meta-tensor compiles, three compiles were fine, the fourth gave HIP error 719, and a second run wedged at the identical point. The trigger is cumulative per-process state, the number of compiles already done, not any particular shape. The mitigation is one compile, or a small batch, per fresh process.

**Status:** confirmed.

### F073 — The clock-state probe: absolutes invalid, ratios validated

**Question.** Were a day's timings affected by a mis-set GPU clock, and which results survive?

**Result.** The GPU had been running underclocked and undervolted. Its effective clock depends on workload duration (a 4096³ fp16 matmul implies 2.817 GHz, a 16384³ one 1.873 GHz). Absolute milliseconds from that day were inflated by about 12–13% and are void; ratios moved by less than 1%: ours/production 0.8600 → 0.8607, ours/PR #368 0.9600 → 0.9540, PR #368/production 0.8959 → 0.9022, and F072's 1.0010 → 0.9974. The comparators were flat against the earlier record while ours moved −22.5%, which turned F071's inference about an arm-specific change into a measurement.

**Status:** confirmed. It voids the absolute times in F070–F072 and confirms their ratios. The rule adopted: probe the clock before and after every block.

## 4. INT4, sparsity and other routes that were costed first

Routes that promised a large step and were tested or costed before being built: INT4 WMMA, a kernel-override route to INT4 instructions, and block-sparse attention. Each ended in a decision, and the INT4 direction was dropped.

### F036 — INT4 WMMA instruction rate on gfx1201

**Question.** Does `v_wmma_i32_16x16x32_iu4` deliver more MACs per second than the fp8 WMMA path?

**Result.** It issues at the same instruction rate as the fp8 WMMA (49.28 against 48.19 G WMMA/s), so it delivers 2.0× the MACs per second (ratio 2.020). The column labelled "TOPS" (372.0 for IU4, 184.2 for the fp8 control) is in tera-MAC/s; in AMD's convention these are 744.0 and 368.4 (F039). The file still carries two statements later shown wrong: that `v_wmma_i32_16x16x16_iu8` is unavailable (it assembles), and an unresolved discrepancy with F002 (resolved in F039).

**Status:** confirmed (the 2.0× rate). Units corrected by F039; the sign-selector detail corrected by F045.

### F039 — INT4 verdict, and SageAttention 3 on gfx1201

**Question.** Is the INT4 WMMA lever worth pursuing given F036's numbers, and can SageAttention 3 (FP4) be expressed on gfx1201?

**Result.** The verdict was PURSUE. F036's "TOPS" column was in tera-MAC/s; in AMD's convention F036 measured IU4 at 744.0 TOPS, 95.6% of the 778.6 line, and the fp8 control at 368.4, 94.6% of AMD's published dense FP8 389.3, while F002's Triton loop reached 195.6 (50.3%). The earlier discrepancy of about 2× is a unit-and-count artefact. gfx1201 has no FP4 or microscaling instruction (0 matches in AMD's RDNA4 ISA XML), so SageAttention 3 (NVFP4) cannot be expressed.

**Status:** closed. F089 later decided to drop the INT4 direction without retracting this finding's ceiling result; the unit correction and the SageAttention 3 conclusion stand.

### F045 — An INT4 QK kernel against fp8: pre-registered

**Question.** Would an INT4 WMMA QK kernel be about 2× faster than a matched fp8 QK kernel at the real shape, and at what accuracy cost?

**Result.** The kernel was never compiled or run. A GPU-free simulation gave softmax total variation of 0.0133 / 0.0640 / 0.2275 for per-row INT4 on uniform, normal and heavy-tailed inputs against 0.0047 / 0.0142 / 0.0267 for fp8, which is 2.80× / 4.51× / 8.52× the fp8 value (2.85× / 4.08× / 7.08× for the best INT4 variant), and a minimum argmax survival of 69.2% against 94.8%. The end-to-end ceiling from a 2× faster QK is about 1.33×.

**Status:** open (never run; F089 later dropped the INT4 direction). Corrects F036's description of the operand sign selectors.

### F049 — Reaching `iu4` through `TRITON_KERNEL_OVERRIDE`

**Question.** Can `TRITON_KERNEL_OVERRIDE` carry the `iu4` WMMA instruction into a gfx1201 binary, via the `.llir` or the `.amdgcn` stage?

**Result.** Reachable through the `.amdgcn` stage: `v_wmma_i32_16x16x32_iu4` assembled and linked into a gfx1201 code object with an encoding byte-identical to F036's. The `.llir` stage is blocked at the IR parser ("expected number in address space"). The binary was never executed, and no speed claim is made.

**Status:** confirmed (the route exists; nothing was run).

### F075 — Block sparsity on real Krea2 attention

**Question.** Is real Krea2 attention sparse enough at L=1056 to justify a block-sparse kernel?

**Result.** No. Layer 26 is dense: at τ=0.99 it needs 97.0% of K/V blocks, and even the per-key oracle needs 70.6%, which fired the pre-registered hard stop (oracle above about 40%). Layer 0 is sparse (18.2% of blocks retain 90% of the mass, 42.4% retain 99%), but 8 of 48 heads are essentially one-hot, and the text-sink explanation was refuted. The average is 69.7%, MARGINAL, so a block-sparse kernel is not to be built.

**Status:** refuted (the sparsity lever). F090 re-ran it at the production length.

### F089 — Build or drop the INT4 QK direction

**Question.** Should INT4 QK be built, or the direction dropped (F039 had said PURSUE)?

**Result.** Drop, with a stated confidence of about 0.7. A build would give only a QK-only ceiling on a kernel with no shippable integration path; the end-to-end ceiling is at most 1.33×; and the accuracy cost is already priced at 2.85× / 4.08× / 7.08× the fp8 softmax total variation for the best INT4 variant, with argmax survival of 69.2% against 94.8%. The INT4 rate itself (2.020× at the instruction) is real, so the decision rests on integration and accuracy.

**Status:** closed. Overturns F039's PURSUE direction (its ceiling finding is not retracted); F045 stays unrun.

### F090 — F075's block-sparsity test at the production length

**Question.** Does F075's block-sparsity falsification hold at L=8771?

**Result.** The aggregate verdict is unchanged, MARGINAL: 64.2% of K/V blocks at τ=0.99, against 69.7% at L=1056. Layer 26 is still a hard stop (95.9%, was 97.0%); layer 0 improves to 32.4% (was 42.4%). Only 2 of 28 layers and one timestep were tested, so the short-N-artifact explanation is falsified for those two layers only.

**Status:** confirmed (the marginal verdict holds; do not build a block-sparse kernel).

## 5. The production shape and the gap to PR #368

Krea2's attention runs at (1,48,8771,128), non-causal, so the project measured the gap to PR #368 at that shape, audited the incumbent's kernel, and tested what might explain the difference. The headline moved several times as the kernel and the measurements improved. Where a later entry reverses an earlier one, both entries say so.

### F040 — Fusing K/V staging: pre-registered, and advised against

**Question.** Would fusing the K/V staging in the non-causal kernel remove barriers and close the roughly 1.20× non-causal deficit?

**Result.** Pre-registered but not recommended: 5 of 6 routes were closed from source, and the estimated probability that the rest fails was 0.85–0.90. Triton places barriers greedily per store site, so a rewrite does not remove them. The file's §9.3 recommended a census and an A/B at the real shape (1,48,8771,128) instead; that was run as F041.

**Status:** open (a frozen design that was never run).

### F041 — The real-shape deficit at Krea2's (1,48,8771,128)

**Question.** Does the roughly 1.20× non-causal deficit against PR #368 exist at the shape Krea2 actually runs?

**Result.** Yes. Kernel-only ours/PR #368 is 1.2241× on the event timer and 1.2160× on wall time (1.2250× and 1.2202× bracket-corrected; above 1 means ours is slower), a signal 24.17× the artifact floor. It is 1.224×, not the 1.05× that would have meant the earlier shape was unrepresentative. Causally at this shape the shipped split-loop arm beats the incumbent by 1.635× and the unshipped default only by 1.066×.

**Status:** confirmed. It executes F040's §9.3. F071 later reversed the headline after the kernel changed.

### F042 — The online-softmax rescale: a GPU-free census

**Question.** Can the output-accumulator rescale be skipped behind a headroom branch, as in the external HIP kernel?

**Result.** A static census of cached binaries finds 60–65 in-place multiplies plus one alpha `exp` per loop iteration, 5.5–11.1% of the loop; at the real shape (1,48,8771,128) non-causal it is 65 + 6 = 71 of 670 instructions, 10.6%. Every measured loop body has a single branch, the back-edge, so the rescale is unconditional. The file recommended running no A/B.

**Status:** closed. S31 later overturned the premise that Triton cannot emit a conditional skip, but confirmed the conclusion that skipping does not pay.

### F043 — Porting another project's int8-attention optimisations

**Question.** Which of four int8-attention optimisations from comfy-kitchen PR #194 carry over to the Triton fp8 kernel, and with what effect?

**Result.** Design and a frozen pre-registration only; no GPU work. The `exp2` builtin is already used (effect exactly 0). The softmax-headroom branch is expressible but structurally inert (predicted null, 0.0 to −0.5%). The int32 bias trick cannot exist here, and 16-byte granularity is already exceeded. A `sched_barrier` hint is already reachable and the most promising, but it was never measured at the real shape.

**Status:** open (frozen, never run). F042 and S31 later addressed the headroom branch.

### F044 — Re-baselining against stock SageAttention 1.0.6

**Question.** How do ours and the PR #368 fork compare with stock SageAttention 1.0.6 at H=48 and N=8771?

**Result.** Frozen but unexecuted. Stock 1.0.6 is pure Python (no extensions), so no compilation is needed. The prediction was that our non-causal deficit against stock would be materially smaller than 1.20× (60%) or at or below parity (40%), and it would be falsified if ours/stock ≥ 1.20×. Nothing was measured here.

**Status:** open. F047 corrected one of its citations, and F051 found that its "fork" arms were actually the production package.

### F046 — Register live-range census against an external study

**Question.** Does the kernel suffer the producer/consumer register pressure reported in an external study of a gfx1201 attention kernel (ROCm/rocm-libraries issue #11055)?

**Result.** No. The non-causal loop uses 232 VGPRs with 0 spills, 0 B private and 16 384 B shared at (1,48,8771,128), against 231 VGPRs for the external combined kernel. The causal real shape needs 256 VGPRs with 16 spills (`SPLIT_LOOP` brings it to 249 and 0), but the file treats the causal path as dead code in production.

**Status:** closed (zero spills at 232 registers).

### F047 — Which incumbent kernel produced the headline?

**Question.** Was the headline comparison measured on the fork's intended HND path, or on a fallback?

**Result.** Cleared. The headline harnesses call the native function with `tensor_layout="HND"`, the dispatch census shows `qk_rawq_int8_sv_f8_scaled_native_attn` ran and `sage_fp8_nhd_short_mha` did not, and the incumbent does not mutate `k`. One residual remains: if the NHD wrapper were faster than the HND path, the honest deficit would be larger than 1.20×.

**Status:** confirmed. Corrects a citation and a premise in F044.

### F050 — Production against the fork against ours, at the real shape

**Question.** Is the roughly 1.22× deficit against the PR #368 fork also the gap to the production SageAttention that ComfyUI actually runs?

**Result.** One process, non-causal (1,48,8771,128), five arms; ours is measured kernel-only while the other arms are full calls, which favours ours. Ours/PR #368 is 1.2303× (event) and 1.2204× (wall), reproducing F041's 1.2241× to 0.5%. Ours/production is 1.1096× and 1.1094× bracket-corrected: production is faster than ours. The pre-registered bar production/PR #368 ≥ 1.15× was missed (1.1089×), so the operand-bound mechanism is attenuated, neither confirmed nor refuted.

**Status:** confirmed for the kernel as it stood then. F071 reversed these ratios after the kernel changed.

### F051 — The first compliant in-process four-arm comparison

**Question.** At the real production shape, in one process, how do our kernel, stock SageAttention 1.0.6, torch SDPA and the production package compare?

**Result.** Non-causal (1,48,8771,128), ours kernel-only against full calls for the other arms (the same design as F050): ours/stock 1.0.6 is 0.7017× (we win 1.425×), ours/SDPA is 0.7164× (we win 1.396×), ours/production is 1.1094× bracket-corrected (we lose 1.11×), and production/stock 1.0.6 is 0.6339× (production wins 1.5775×). An arm first labelled "PR #368 fork" was actually the production package, and the label was corrected the same day.

**Status:** confirmed. Corrects F044's fork arms.

### F052 — Tile-width sweep at the real shape

**Question.** Is `BLOCK_N` the cause of the roughly 1.23× deficit against the fork?

**Result.** No, and the hypothesis fails in the opposite direction: the 128×32 tile is 1.1406× slower and 128×64 is 3.5821× slower than the shipped 128×16 (4 warps). The register census is 232 registers and 0 spills for 128×16, 256 and 40 spills for 128×32, and 256 and 216 spills for 128×64; the slowdown tracks the spills. Predictions P1 to P3 were refuted (P4 was not tested), although the file's header says all four.

**Status:** refuted (the shipped tile is already the best). S28 later confirmed this at long N.

### F053 — What the fork's HIP kernel does that ours does not

**Question.** What does the PR #368 fork's HIP kernel do structurally that the Triton kernel does not?

**Result.** A source-only audit finds three asymmetries: 4× the work per iteration (BC=64 with 128 threads gives 138 iterations at N=8771 against 549 for ours, 128 `wmma` per iteration against 32); no pipelining (no async copy, no `s_waitcnt`); and reuse of the A operand across two query groups. The LDS (about 19 464 B) and a VGPR lower bound (≥141) are source estimates.

**Status:** confirmed (a structural reading; no performance implication was established).

### F054 — The fork kernel's resources, from code-object metadata

**Question.** What are the fork kernel's real VGPR, spill, LDS and occupancy figures?

**Result.** For the 2q instance (BC=64, HD=128, BR=128, VT=1, non-causal) the metadata gives 256 VGPRs, 29 spilled (96 B per lane), 19 456 B of LDS and 128 threads, an occupancy of 3.0 waves/SIMD against 4.0 for ours (232 VGPRs, 0 spills, 16 384 B).

**Status:** refuted. A later census (S27) showed that this finding and F055 examined an instantiation the dispatch does not launch.

### F055 — Instruction census: the fork's loop against ours

**Question.** Does the fork's loop body exceed about 167 instructions per column, the falsifier set in F053?

**Result.** On the instantiation it examined, the fork loop was 3 389 instructions and 128 `v_wmma` over 64 columns, ours 670 and 32 over 16. `v_wmma` per column is 2.00 on both; instructions per `v_wmma` are 26.48 for the fork and 20.94 for ours, i.e. ours 1.26× better. S27 later found this was the wrong instantiation: for the launched one the fork's loop is 19.7 instructions per column against ours at 24.8, so the fork is 1.26× leaner.

**Status:** refuted (the comparison direction reversed; see S27).

### F056 — The production Triton loop taken apart

**Question.** Why is production SageAttention, built with the same compiler, 1.109× faster than ours?

**Result.** Production's loop is 694 instructions against ours at 670; instructions per `v_wmma` are 10.84 against 20.94 (ours 1.93× worse). Both emit 8 `s_barrier` per iteration with the same 16 384 B shared. It concluded that barrier count is not the differentiator and pointed at the fp8 P·V pack and shuffle composition.

**Status:** refuted. Its two central conclusions were normalisation errors (raw per-iteration counts compared across BLOCK_N=32 and 16 tiles), corrected by F057.

### F057 — Per-column recount, and registers

**Question.** After per-column normalisation, are F056's conclusions right, and what do the registers show?

**Result.** Per column both kernels pay equal barriers (0.250 `s_barrier_signal` per column), but ours runs twice the iterations: 4 392 barriers per workgroup against 2 200. At 128×32 with 4 warps, production uses 256 VGPRs with 2 spills and 12 B private; the file gives ours as 256 with 57 spills and 232 B, a figure F059 later corrected to 40 spills. The extra multiplies trace to the per-token-scale outer product, a speed/accuracy trade.

**Status:** confirmed. Corrects F056; its own spill figure for ours was corrected by F059.

### F059 — Full-call timing, and the tile-width trade

**Question.** Does the quantization prologue explain ours losing to PR #368 end to end, and is the tile width limited by per-token scales?

**Result.** Full call with both arms quantizing inside the timed region, N=8771, H=48: non-causal ours/PR #368 is 1.2708× (a loss) against 1.2303× kernel-only, so the prologue adds only +0.04×; causal is 0.6700× (a 1.49× win) full call against a 1.635× win kernel-only for the shipped split-loop arm (ours 8.9026 ms against PR #368's 14.5540 ms), so counting the prologue reduced the causal win. The 0.9401× that the first table gives as kernel-only is the unshipped non-split arm. Spills at the 128×32 tile with 4 warps: production 2, ours 40 (corrected from 57, which came from the wrong kernel), against 0 at 128×16 and 216 at 128×64. That per-token scales cause the spills is a hypothesis; the ablation was not run.

**Status:** confirmed (the prologue is not the main cost). Corrects F057's spill count for ours.

### F070 — `schedule_hint` at the real shape

**Question.** Does `schedule_hint="attention"` speed up the shipped kernel at the real shape (1,48,8771,128), non-causal?

**Result.** Null. The hinted/unhinted ratio is 1.00024 raw and 0.99999 bracket-corrected with bit-identical output, and the hinted kernel's AMDGCN contains no scheduling-barrier instructions at all. An unplanned finding: the shipped kernel measured very differently from the earlier record (a cross-process gap, not a result), so earlier real-shape ratios were of unknown validity; F071 and F073 resolved this.

**Status:** closed (the lever is null at this shape).

### F071 — The real-shape baseline, re-measured

**Question.** With the current kernel in one process, how do ours, PR #368, production SageAttention and SDPA compare at (1,48,8771,128) non-causal?

**Result.** Ours/PR #368 is 0.9600× and ours/production 0.8600× (bracket-corrected), against 1.2303× and 1.1094× recorded earlier in F050. PR #368/production barely moved (0.9017 to 0.8959, bracket-corrected), so the change is specific to our kernel (1.2303 / 0.9600 = 1.2816, ours about 22% faster relative to PR #368). Ours is kernel-only here while PR #368 and production are full calls.

**Status:** confirmed (the ratios, re-validated in F073 as 0.9540 and 0.8607). Overturns F050's loss ratios. F072 showed the kernel-only edge over PR #368 was the prologue.

### F072 — A like-for-like full call at the real shape

**Question.** When every arm pays its own prologue, how do ours and PR #368 compare at (1,48,8771,128) non-causal?

**Result.** Ours/PR #368 is 0.9993 raw and 1.0010 bracket-corrected: a tie. F071's roughly 4% kernel-only edge was the prologue (about 0.754 ms, 4.2% of the call). Bridged ours/production is 0.8968 (about 10% faster) and ours/SDPA 0.5838 (1.71× faster). At default clocks (F073) ours/PR #368 is 0.9974.

**Status:** confirmed. Corrects the framing of F071.

## 6. Accuracy: per-token fp8, `smooth_k` and int8 QK

Accuracy work on real activations captured from Krea2 and Flux2-Klein: how per-token fp8 compares with PR #368's per-block int8 K, what `smooth_k` buys, and what an int8-QK variant costs and gains. The earliest entries score torch re-implementations of the schemes; later ones score the kernel itself.

### F058 — Per-token fp8 against PR #368 on real activations

**Question.** How do per-token fp8 (ours) and PR #368's per-block int8 K compare in softmax error on real Krea2 and Flux2-Klein Q/K/V?

**Result.** The picture is split, not a win. PR #368 is more accurate at Krea2 block 26 by 14–27× at every latent scale, and on Klein (by 59× and 101× at two blocks, which the file says to treat as upper bounds). Ours wins at Krea2 block 0, by up to 55× at one setting, but that win is regime-fragile: PR #368 wins there by 5× at ×0.25 latent scale. Ours is flat across scales (KL 3.7e-3 to 4.7e-3); worst-case KL is 4.7e-3 for ours against 1.8e-1 for PR #368. The schemes are fp32 torch re-implementations, not the shipped kernels, and the text context is a random surrogate of the right width.

**Status:** confirmed, with a correction. F061 later showed the `dlogit` magnitudes were overstated by 1.09–3.17×. F154 later found that PR #368's kernel also quantizes Q to int8 (per 32 rows), which this re-implementation left out. With Q quantized, PR #368's lead on the calm layers shrinks to 3.3–6.4×; its worst case is unchanged.

### F061 — Per-token int8 Q/K against fp8 and PR #368

**Question.** Does per-token int8 QK land near PR #368 on benign captures, and at or below ours on Krea2 block 0?

**Result.** The headline was corrected on 2026-09-27. The arm pre-registered without mean subtraction (`int8tok`) fails on all 10 captures: 2.8–7.1× worse than PR #368 on the 6 benign captures and 39–54× worse than ours at Krea2 block 0. The file's own arm `int8tok_smseq` (the `smooth_k` mean removed first, then per-token int8) beats PR #368 on 7 of 10 (ties 1, loses 3 by 1.1–1.8×) and beats ours on 10 of 10, with worst-case KL 1.51e-3 against 5.18e-3 for ours and 1.81e-1 for PR #368.

**Status:** confirmed (the corrected headline). Corrects F058; it led to the int8-QK work in F081 and F083. Against the corrected PR #368 model of F154, `int8tok_smseq` is more accurate on all 10 captures.

### F063 — `smooth_k` accuracy on real captures

**Question.** Is `smooth_k` (removing K's sequence-axis mean) free accuracy for the per-token fp8 scheme?

**Result.** It improves ours on 10 of 10 real captures, by 1.44× to 20.88× (geometric mean 3.19×); worst-case KL falls from 5.175e-3 to 3.022e-3 (1.71×). In exact arithmetic it changes nothing (KL ≤ 1.86e-6 against the uncentred reference). It does not make ours the best scheme: per-token int8 with `smooth_k` still wins.

**Status:** confirmed. Its end-to-end gain was found to depend on scale in F065 and F066.

### F081 — The shipping decision: quantization split and toolchain

**Question.** Can int8 and fp8 both ship, should the kernel be rewritten in HIP, and is the causal win sellable?

**Result.** The recommendation was to ship int8 QK with fp8 PV as one kernel (int8's relative L1 error is 4.1× lower than e4m3 for QK; int8 PV collapses to a worst-case cosine similarity of 19.52% against 96.70% for e4m3), to adopt `smooth_k`, and not to rewrite in HIP, citing one direct HIP-against-Triton attention comparison on gfx1201 in which Triton was about 32% faster (103.4 against 136.3 ms). The causal claim is narrower than assumed: autoregressive video models are block-causal and their speed-ups come from the KV cache, while Wan, LTX-2 and MiniMax-H3 are non-causal.

**Status:** open (a decision record). The int8 split was built in F083 and kept opt-in, and the cosine-similarity evidence it cited was found invalid there. The project later wrote the hand-written HIP kernel this entry advised against (SK1, tracks H6 onward).

### F082 — `smooth_k` reaches the shipped kernel

**Question.** Can `smooth_k`, implemented earlier but unreachable, be reached from `flash_attn_fp8`, is the shipped path unchanged, and does it help on real captures?

**Result.** It is wired into the fused K/V path, and with it off the compiled kernel is the identical 835-instruction binary. On 8 real Krea2 and Klein captures the output rms improved on 7 of 8: median +18.35%, minimum −6.97%, maximum +24.76%. It is not free: +41.9% to +94.6% of the prologue (ratios only; clock caveat).

**Status:** shipped (as an option in the kernel; off by default at this point).

### F083 — int8 QK built and scored (the 8+8 split)

**Question.** Does an int8-QK with fp8-PV path in `flash_attn_fp8` leave the fp8 path untouched and improve accuracy?

**Result.** The identity gate holds: with the flag off, the 835-instruction prologue and the 2290-instruction attention kernel are identical and outputs are `torch.equal` (verified twice). P2 was falsified: divergence from fp8 is 4.35%, not under 1%. P3 passed exactly at its line (6 of 8, geometric mean 1.109×); the 4.1× seen in simulation does not reproduce in the kernel. P4 was falsified: pre-softmax cosine similarity is 0.999996–1.000000 on all 8 even without `smooth_k`, so it is an invalid metric for softmax-neutral transforms; on the output metric `smooth_k` improves int8 on 7 of 8 captures, with geometric mean 2.08×. A quantizer bug was caught before shipping: `v_cvt_pk_i16_f32` truncates toward zero, differing from `torch.round` on 48.85% of elements, and was replaced with `v_rndne_f32`.

**Status:** confirmed (built and scored; the gate holds, the full accuracy win does not transfer). Corrects the cosine-similarity evidence in F081 (a reference to it as being in F079 was also wrong).

### F084 — What int8 QK and `smooth_k` cost at the production shape

**Question.** What do the int8-QK split and `smooth_k` cost at the production shape and at long N, and does the split beat the incumbent?

**Result.** int8 QK is speed-neutral: the int8/fp8 time ratio is 1.0074 / 1.0159 / 1.0061 / 1.0075 at the four shapes (the prediction was a null in [0.95, 1.05]), so F083's accuracy win is free. Against PR #368 (our arms kernel-only against full calls, which favours ours) the fp8 arm is 0.9525 at N=8771 and 1.0681 / 1.0825 / 1.0829 at N=16384 / 32768 / 47520, and the int8 arm is 1.0795 and 1.0859 at 32768 and 47520. int8/production is 0.86–0.87 at every shape; N=16384 is void and 32768 and 47520 are ratio-only.

**Status:** confirmed (int8 QK is speed-neutral, +0.6% to +1.6%).

## 7. Odd lengths, the `EVEN_N` mask and a shipped-kernel bug

The non-causal kernel carried a mask that cost about 20% (F060, F064). Putting it behind a uniform branch removed the odd-length penalty at N=8771, and forcing the same path at aligned lengths removed what had looked like an aligned-length deficit (F065). Making that path the default went through an accuracy gate, a rejection and a reversal (F066 to F069). The group also holds a correctness bug found in the shipped causal kernel (F062).

### F060 — The non-causal `EVEN_N` mask cost, and a tail peel

**Question.** What does the non-causal `EVEN_N` mask cost, and is a tail peel worth building?

**Result.** A first comparison suggested the mask costs +8.45% (odd/even normalised 1.08454). The peel was then built and was slower: peel/shipped time 1.1858 at N=8771 non-causal and 1.2260 at N=8768 non-causal, with 3 of 4 configurations regressing. Later work showed the +8.45% was a lower bound and the peel was the wrong instrument.

**Status:** refuted. F064 recovered the cost with a uniform branch (+20.1% non-causal), and F065 put the true mask cost at +19.3%. The peel stays behind a default-off flag.

### F062 — The shipped causal kernel returned NaN in some configurations

**Question.** Does the shipped kernel return NaN, and where does it come from?

**Result.** 4 of 20 (N, BLOCK_N) causal configurations gave NaN in the shipped kernel (0 of 20 in the peeled one), and N=64 with BLOCK_N=32 gave silent garbage without NaN (rms 5.542e+00 against 3.6999e-03). The cause: the causal `hi` bound was not clamped to existing key blocks, so loops read past the K/V buffers. The fix is `hi = tl.minimum(cdiv((start_m+1)*BLOCK_M, BLOCK_N), cdiv(n_pad, BLOCK_N))`. The failure depends on process history: at N=8768 causal with BLOCK_N=16 it was 0 on a fresh process and 1920 after smaller shapes. After the fix there are 0 NaN in all 40 cells, and the fixed/frozen time ratios are 0.99800 / 0.99973 / 0.98685 / 1.00525, within the bracket residual.

**Status:** shipped (the clamp is applied by default and costs nothing measurable).

### F064 — The score mask behind a uniform branch

**Question.** Can the odd-length non-causal cost be recovered by gating the score mask behind a uniform branch?

**Result.** At N=8771 non-causal, gating the mask (`GATE_MASK`) alone is a 20.11% gain and the full default configuration a 22.71% gain over the shipped kernel. Ours/PR #368 goes from 1.2224 (a loss) to 0.9448 (a win). The odd-length penalty is a cliff at N=8769, and PR #368 pays a matching +8.95% odd-length penalty (the shipped kernel +8.88%).

**Status:** shipped (`GATE_MASK`, `PAD_KV` and `LOAD_UNMASKED` default to 1). Overturns F060 (the peel failed, the branch succeeds, and the mask is worth +20.1%, not +8.45%). The aligned-deficit statement was overturned by F065.

### F065 — The aligned non-causal deficit is an `EVEN_N` artifact

**Question.** Is the N=8771 win real, and why does the 1.2242× aligned N=8768 non-causal deficit persist?

**Result.** The N=8771 win is gated: bit-identical to the shipped kernel at N=8769–8772, both causal modes, with 0 NaN. Forcing the ragged code path at N=8768 recovers 19.29%, which the file says more than closes the 1.2242× aligned non-causal deficit. Triton's divisibility-16 attribute changes the binary but nothing measurable (−0.04%). Fused `smooth_k` costs +2.0% of a full call against +14.9% for the torch form, with only a 0.05% output-error gain on the random surrogate (F066 reversed this on real captures).

**Status:** confirmed (the `EVEN_N` mechanism). Overturns F064's statement that the aligned deficit was untouched and F060's mask cost. F067 later retracted a similar "beats PR #368" ratio claim made for N=8192 in F066.

### F066 — Making the fast path the default: the gate rejected it

**Question.** Can `even_n_override=0` (the ragged path at aligned shapes) become the default under a bit-identity gate?

**Result.** The gate rejected it. The non-causal win is 15.6% to 22.7% at every aligned shape (120 cells, 20 real shapes) and the causal case ties (±1.3%), but non-causal output is not bit-identical to the shipped path (differences of 3e-5 to 1.2e-4, 0.5–0.9% of output scale, accuracy-neutral to 6 significant figures); causal is bit-identical. On real Krea2 block 0, `smooth_k` reduces output error by 17.5% / 19.2% / 24.8%, which reverses F065's 0.05% on the surrogate.

**Status:** refuted as a default decision. F067 retracted its N=8192 "beats PR #368" headline, and F068 then promoted the fast path to the default.

### F067 — The accuracy gate for the fast-path default <sub>(stage S1)</sub>

**Question.** Does the fast path pass a pre-registered accuracy gate so that it can become the default?

**Result.** The gate failed at 2 of 204 family-A cells, both a Krea2 capture at N=288, non-causal: `rel_max` 10.83% at BLOCK_N=16 and 19.10% at BLOCK_N=32, with `rel_mean` 0.514% and 0.631% in the fast path's favour (236 cells, 0 NaN). The default was left unchanged. It also retracted F066's N=8192 headline as an arm/bracket category error: fast/PR #368 is 1.01869 and shipped/PR #368 1.289×, with the margin inside the 3.6–5.5% within-process spreads.

**Status:** confirmed (the measurement and the retraction). The decision not to promote was overturned by F068.

### F068 — Is the tail failure systematic or random? <sub>(stage S2)</sub>

**Question.** Is the `rel_max` tail failure found in F067 systematic or random?

**Result.** Random. In the failing regime (Krea2 block 0, N=288, `latent_scale` 0.05, non-causal, BLOCK_N=16), 16 of 16 fresh inputs have `ratio_max` exactly 1.00000 and the fast arm is better on mean error in 15 of 16. Across 504 informative comparisons, `ratio_max` above 1.05 occurs only on the F067 capture (1.1083 at BLOCK_N=16, 1.1909 at BLOCK_N=32); the pooled non-causal test gives W=2, B=3, frac=0.40, p=0.81. The fast path was promoted to the default (`even_n_override=None` now means `EVEN_N=False`; the shipped behaviour is the opt-out).

**Status:** shipped. Overturns F066's rejection and the not-promoted decision of F067.

### F069 — Is the promoted default safe at every tile? <sub>(stage S3)</sub>

**Question.** Is the promoted fast-path default safe at every auto-selected tile?

**Result.** Yes, validated at all four tiles with nothing restricted: 177 cells, 0 NaN, A/A max|d| 0. At the 64×16 tile, 81 cells gave a worst `ratio_max` of 1.1083 on one input (the known F067 capture); at each of the 64×32 and 64×64 tiles (causal), 32 of 32 cells were bit-identical to the shipped path; at the 128×16 tile (N≥8192), 32 cells gave `ratio_max` 1.0000. The worst fast/ship time ratio anywhere is 1.01457 (64×64 tile, N=1536), inside the 13.4% A/A spread and under the 10% cap.

**Status:** confirmed. Extends F068.

## 8. Causal, long-sequence and end-to-end measurements

Measurements that put the kernel in context: long sequences, causal attention, an end-to-end Krea2 forward pass, and an external check of the earlier explanations. They show where the win survives (causal, and against production) and where it does not (non-causal at long N against PR #368). The causal results do not apply to Krea2, which is non-causal.

### F074 — Long-sequence sweep, non-causal

**Question.** Does the win survive at long N (16384, 32768, 47520) at (1,48,N,128), non-causal?

**Result.** Against production (full call), ours/production is 0.8463 / 0.8558 / 0.8648 at N=16384 / 32768 / 47520 (13.5–15.4% faster), and ours/SDPA reaches 0.5226 (1.91× faster) at 47520. Against PR #368 the result flips from 0.9540 at N=8771 to 1.0585 / 1.0719 / 1.0682 at long N: PR #368 is faster. Ours is measured kernel-only and the comparators as full calls, which favours ours.

**Status:** confirmed (wins against production and SDPA at every long N; loses to PR #368 at long N).

### F076 — An end-to-end Krea2 forward with the attention swapped

**Question.** With the attention implementation swapped inside a real Krea2 forward pass, is there an end-to-end regression against production, and what share of the pass is attention?

**Result.** At N=1056, ours/production is 0.9864× of total pass time (1.4% faster) and ours/SDPA 0.8852×. The attention kernel is 0.63% of the pass for ours (2.25% for production, 12.74% for SDPA), while the whole attention module including projections is 28.6% to 37.0%. The N=4128 and N=8681 blocks are void for timing.

**Status:** confirmed (valid at N=1056 only). The project's end-to-end criterion (no regression with the attention swapped inside a real forward pass) is met there.

### F077 — Causal comparison with the current kernel

**Question.** How do ours and PR #368 compare on causal attention at (1,48,8771,128) with the current kernel?

**Result.** Full-call causal ours/PR #368 is 0.6308 raw and 0.6318 bracket-corrected (1.585× faster); kernel-only causal ours/PR #368 is 0.5652 (1.77×) and ours/production 0.2665 (3.75× faster than production), with ours timed kernel-only against full calls of PR #368 and production, which favours ours. The causal mask helps PR #368 by only 1.07× and ours by 1.80×. Krea2 is non-causal, where ours ties PR #368 (1.0010 full call).

**Status:** confirmed (applies to causal models, not Krea2). F078 and F080 qualify how much of it is our strength and how much PR #368's causal weakness.

### F078 — Non-causal attention explained: where the gap is

**Question.** How does non-causal quantized flash attention work, how does ours differ from PR #368, and where is the gap?

**Result.** A source audit, no GPU. Our kernel is fp8 e4m3 for Q, K, V and P, not int8. Under the causal mask the effective rate drops by 1.11× for ours and 1.87× for PR #368, so the file concludes the 1.585× causal win is mostly PR #368's causal-path weakness. The durable position is non-causal: a full-call tie at the production shape (1.0010) and a 6–7% loss at long N (ours kernel-only against PR #368's full call: 1.0585 / 1.0719 / 1.0682).

**Status:** confirmed (the analysis; the causal contradiction stays open). Corrects the record's claim that the kernel is int8.

### F079 — External verification of the non-causal explanation

**Question.** Do external sources (papers, repositories, issues, documentation) confirm or contradict the earlier claims about causal and non-causal attention and the toolchain?

**Result.** Corrections to the project's record: PR #368 is not merged (it is open); a kernel API name was wrong; int8 QK with fp8 PV belongs to SageAttention2, not v1; and the fp8/fp16 WMMA ratio is 2.0× documented, not the 1.81 in the kernel file's header. ComfyUI hardcodes `is_causal=False` for every SageAttention call, and every diffusion DiT checked is full attention, so the causal win is unreachable for this project. PR #368's own description shows an fp8 geometric-mean speedup of 1.44× non-causal against 1.27× causal, so its 1.87× causal collapse is anomalous against the literature.

**Status:** confirmed. Corrects F078 and the 1.81 in F002's framing.

### F080 — Does the causal win survive at video scale?

**Question.** Does the causal win over PR #368 survive at N = 16384, 32768 and 47520 at (1,48,N,128)?

**Result.** Kernel-only causal ours/PR #368 (ours kernel-only against PR #368's full call, which favours ours; below 1 is faster) is 0.6590 at N=32768 and 0.6179 at N=47520, both under the frozen 0.70 threshold, and the falsifier (≥ 0.90 at 47520) was refuted. Under the causal mask ours keeps 94.7 / 94.1% of its non-causal TFLOP/s rate against 58.2 / 54.4% for PR #368. The N=16384 block (ratio 0.6352; rates 92.9% and 55.7%) is void (SDPA spread 37.6%) and should not be quoted.

**Status:** confirmed (scale-durable at N=32768 and 47520). F081 notes the causal win is not sellable as stated: autoregressive video models are block-causal and their speed-ups come from the KV cache.

## 9. `smooth_v`: a lever that kept flipping

`smooth_v` subtracts V's per-channel mean before quantization. Real V carries a large offset, so it looked like a lever, but on real captures over many seeds its effect flipped with block, seed and latent scale. This group records the series, including results that were retracted as seed scatter.

### F085 — Real V carries a large per-channel offset

**Question.** Does real V carry a per-channel DC offset, which would make `smooth_v` a real lever?

**Result.** Yes. All 8 of 8 canonical captures exceed a 0.10 DC ratio, and V's median DC ratio is 0.4946, which is 12.3× the N-matched synthetic control's (corrected from 0.5309 and 11.6×, which had taken one capture's value as the median). The K figure that F082 reported as 0.605 reproduces (0.6052) but is the lowest of the set; the canonical-8 K median is 0.8915 (corrected from 0.9069), so F082 understated the effect.

**Status:** confirmed. The median values were corrected within the file and again in F091.

### F086 — `smooth_v` accuracy in our kernel

**Question.** Does an exact mean add-back (`smooth_v`) in our kernel improve accuracy?

**Result.** The gate passes: with the option off the kernel compiles to the same 835-instruction binary, and the add-back error is at most 0.967 ulp on 8 of 8 cells. F005's ×40 outlier case now gives 0.936× (`smooth_v` better, not 2.8× worse). The frozen rule returned NEGATIVE, because accuracy on the frozen metric `rel_max_err` passes on only 5 of 8 captures. But `smooth_k`, the shipped lever, also scores 5 of 8 on that metric, so the metric fails its own positive control; on output rms, the metric F082 used, `smooth_v` wins 8 of 8 against 7 of 8 for `smooth_k`.

**Status:** open (re-tested in F087 with a corrected metric). The file also reported a kernel abort that F088 explains.

### F087 — `smooth_v` on held-out captures

**Question.** Does `smooth_v` win on held-out captures when scored on output rms and checked against the `smooth_k` control?

**Result.** On 16 held-out captures the control holds (`smooth_k` improves 14 of 16) and `smooth_v` improves 7 of 16, which passes the frozen count but falls below a same-proportion 75% bar. Two predictions were falsified: the `smooth_k` geometric-mean gain is 1.0985 (14 of 16) against 1.0061 for `smooth_v` (7 of 16), and the joint option beats the best single option on only 4 of 16. Decision: do not ship `smooth_v` as the default.

**Status:** refuted for the depth and DC-ratio readings this file reported, which F092 retracted as seed scatter; the production-shape edge for `smooth_v` (2 of 2 at N=8771) stays at n=2.

### F088 — A kernel abort traced to non-contiguous V

**Question.** Why does the `kseq_mean_fp8` kernel hard-abort on one Klein capture?

**Result.** The cause is a non-contiguous V (a reshape produced a view with the wrong `stride(0)`, so reads went out of bounds), not the shape: a same-shape contiguous capture works. On the GPU the non-contiguous cases exit with 3221226505 (0xC0000409, `STATUS_STACK_BUFFER_OVERRUN`); after adding `.contiguous()` all eight case runs exit 0, and the real failing capture gives a maximum difference against torch of 2.384186e-07, bit-identical to the fix control.

**Status:** confirmed (root cause proven on the GPU and fixed; the contiguous path is unchanged).

### F091 — Real K and V offsets at the production length

**Question.** Does the per-channel DC offset of real K and V persist at N=8771?

**Result.** Yes, and it does not shrink with N. Between N=288 and N=8771 the N-matched control falls 6.3× (0.0438 to 0.0070) while real V falls only 1.06× (0.4946 to 0.4652) and real K rises (0.8915 to 0.9209). At N=8771, V is 64.8× (block 0) and 68.1× (block 26) its control (12.3× at N=288), and K is 142.7× (block 0) and 120.5× (block 26). It also corrects F085's median row, which had used the wrong values (V 0.4946 and K 0.8915, not 0.5309 and 0.9069).

**Status:** confirmed. Corrects F085.

### F092 — Is `smooth_v`'s sign a function of block depth?

**Question.** Is `smooth_v`'s sign a function of block depth, and does the DC ratio gate it?

**Result.** The hypothesis is refuted across 28 blocks at N=288. `smooth_v` wins 8 of 9 early blocks, the depth correlation is Spearman −0.219, and the DC ratio is weakly positive rather than anti-predictive (ρ = +0.343). `smooth_k` wins 26 of 26 unseen blocks (geometric mean 1.137) and beats `smooth_v` on 22 of 26. Block 0 flips with the seed: seed 1234 wins (`sv/off` 0.9599), seeds 7001 and 7002 lose (1.0072 and 1.0185), so F087's depth effect was seed scatter.

**Status:** refuted. Overturns the depth and DC-ratio readings in F087.

### F093 — What `smooth_v` costs, against `smooth_k`

**Question.** What does `smooth_v` cost at the production shape (1,48,8771,128), alone and joint with `smooth_k`, compared with `smooth_k`?

**Result.** Composed full call (event timer), as a ratio against the plain call (above 1 is slower): `smooth_k` 1.006–1.017×, `smooth_v` 1.006–1.018×, joint 1.022–1.035× (wall time 1.020–1.021×, 1.019–1.022× and 1.038–1.040×). The clock pair was not clean (drift +6.04%), so these are ratios only, and they are not end to end.

**Status:** confirmed. `smooth_v`'s cost is indistinguishable from `smooth_k`'s, and the joint costs +2.2% to +3.5% of a full call.

### F094 — `smooth_v` on the int8 QK arm

**Question.** Can `smooth_v` be enabled on the int8 QK arm without changing other paths, and does it improve accuracy over int8 with `smooth_k` on real captures?

**Result.** The inertness gates pass: the `smooth_v=False` int8 path and the fp8 path are unchanged, and zero-mean V is bit-identical. As first measured, at N=288 over 28 blocks with one seed (1234), int8 + `smooth_k` + `smooth_v` beat int8 + `smooth_k` on 28 of 28 blocks (geometric-mean gain 1.1636×), and on 2 of 2 at N=8771 (1.2503×). F095 then showed this is a block-axis result at one seed and one latent scale: on the seed axis at the same scale it is 11 of 16 (1.0509), and at two of the three reduced latent scales the option loses 16 of 16 (11 of 16 at the third).

**Status:** refuted (the effect size does not transfer across seeds); the inertness gates stand. Corrected by F095.

### F095 — A multi-seed test of int8 `smooth_v`, and the cost of "everything on"

**Question.** Does `smooth_v` on int8 replicate across seeds and latent scales (64 captures: 4 latent scales × 16 seeds, block 0, N=288), and what does the everything-on configuration cost?

**Result.** At the production latent scale it wins 11 of 16 with geometric-mean gain 1.0509, which is inconclusive (p = 0.2101). At `latent_scale` 0.05 and 0.1 it loses 16 of 16 (gains 0.8341 and 0.8746), and at the smallest scale (0.025) it loses 11 of 16 (0.9620); the pooled geometric-mean gain is 0.9267 (48 of 64 losses). On cost, all six frozen predictions pass: the int8 joint costs 1.0239× (event) and 1.0459× (wall) of a full int8 call.

**Status:** confirmed. Corrects F094's 28/28. Nothing ships.

### F096 — A powered seed test, and the dependence on `latent_scale`

**Question.** With more seeds, is int8 `smooth_v` a real win at the production latent scale and a real loss at reduced scale, and is the effect monotone in latent scale?

**Result.** All seven frozen predictions pass: 21 of 28 wins at the production scale (p = 0.0125), 5 of 28 at `latent_scale` 0.05 (p = 0.0009), and a Spearman value of +0.4257 for the third. The effect is not monotone: the minimum gain is at `latent_scale` 0.25 (0.8658), below the gain at 0.05 (0.9032), which refutes the premise of one frozen prediction.

**Status:** confirmed (a win at the production scale, a loss at reduced scale, non-monotone). It upgrades F095's inconclusive 11 of 16 to 21 of 28.

### Does `smooth_v` beat `smooth_k` at the production length? <sub>(track H8′, stages S5 and S8)</sub>

**Question.** Does the N=288 ordering, `smooth_k` better than `smooth_v`, reverse at the production shape N=8771?

**Result.** A first block with 6 of the 8 planned test blocks (6, 9, 12, 15, 18, 24), one seed per block, ranked `smooth_v` above `smooth_k` on 4 of 6 (the minimum to pass): geometric-mean gains of 1.1732 (`smooth_k`) and 1.0427 (`smooth_v`) at N=288 invert to 1.0456 and 1.2069 at N=8771 on the same 6 blocks. With two more blocks (n=8) the primary prediction passed at 5 of 8, the exact minimum, and the other three predictions passed. A later seed-replication test (F110) did not reproduce this as a seed-robust majority.

**Status:** open. F110 found the ordering is set by block, not by seed, and not a seed-robust majority (6 of 9 against a bar of ≥ 8 of 9).

### F109 — An inventory of the N=8771 captures <sub>(stage S14)</sub>

**Question.** Do the existing captures permit a seed-replicated N=8771 `smooth_v` against `smooth_k` test?

**Result.** No. At N=8771 there is one distinct independent sample (seed 1234) across 10 distinct blocks; the multi-seed families exist at N=288, block 0 only. New captures were required, and no GPU block was run.

**Status:** confirmed.

### F109 — The seed-replicated capture block is void <sub>(stage S15)</sub>

**Question.** Can 3 seeds × 3 blocks of N=8771 captures be produced reproducibly and bit-identically to the earlier seed-1234 captures (gate G-CAP)?

**Result.** Void on the frozen G-CAP. Determinism passes (a duplicate pair is identical by sha256) and completion is 10 of 10, but bit-identity of the seed-1234 capture against the earlier block-sweep capture fails 0 of 3. The capture path is deterministic within a session but not reliably reproducible across sessions (one cross-session match was observed). Stage B was not run and no accuracy number was produced.

**Status:** open (void). The accuracy test was redone on these captures in F110 with a corrected gate.

### F110 — Is the `smooth_v` ordering seed-robust? <sub>(stage S16)</sub>

**Question.** Over 9 attested captures (3 seeds × 3 blocks), is the `smooth_v`-over-`smooth_k` ordering a seed-robust majority (B1: pooled geometric mean above 1.0 and a sign count of at least 8 of 9)?

**Result.** B1 fails: the pooled geometric-mean gain of `smooth_v` over `smooth_k` is 1.115450 (above 1.0), but the sign count is 6 of 9 against a bar of ≥ 8 of 9. The ordering is set by block, not by seed: block 6 favours `smooth_v`, block 12 is marginal and block 18 favours `smooth_k`, and all three seeds agree on each block. The int8 twin's pooled gain is 1.454194 with 9 of 9 wins.

**Status:** refuted (B1 failed). It does not reproduce the N=8771 reversal reported at 5 of 8 blocks (track H8′) as a seed-robust majority, and it corrects F109's stage A gate.

## 10. The `sv` fold and the per-channel V scale

A mechanism for why `smooth_v` reverses at reduced latent scale (it shrinks V's scale, which coarsens the fp8 attention weights), two attempts to fix it, and a per-channel V scale that worked in accuracy tests. Each fix was then priced, none was cheap enough to enable, and the later entries locate where the cost lives.

### F097 — Why `smooth_v` reverses: the `sv` fold into P

**Question.** Why does int8 `smooth_v` lose at reduced latent scale, and would a per-query-row dynamic P scale remove the reversal?

**Result.** A CPU-only fp64 emulation, no GPU. Relative elementwise V quantization error is 2.49–2.63% in both arms at every scale, so V quantization is not the cause. `smooth_v` shrinks the V scale `sv` by 1.28× to 6.54×, which pushes `p·sv` down the e4m3 grid and coarsens P. The emulation matched each capture with Spearman +0.924 (an in-sample retrodiction), and a per-row dynamic scale gave emulated gains of 1.298 / 1.138 / 1.065 / 1.350. As a frozen out-of-sample test on F096's 36 captures, three predictions passed (including gains of 1.1689 / 1.1884 / 1.5969 with 34 of 36 wins) and two were falsified: the effect is not monotone, with its minimum at `latent_scale` 0.25.

**Status:** confirmed (mechanism and fix validated out of sample); the claims that the effect is monotone and lives only in the P term were withdrawn. Nothing shipped.

### F098 — A dynamic per-row P scale: accuracy and cost

**Question.** Does a dynamic per-query-row P scale (`PSC_DYN`, default off) remove the `smooth_v` reversal in the real kernel, and what does it cost?

**Result.** Accuracy on 100 real captures (N=288, block 0): all six frozen accuracy predictions pass, for example `i8_sk_dyn`/`i8_sk` pooled 1.1080 (84 of 100), and the reversal is removed at every scale. The cost prediction was falsified: the composed full-call ratio is 1.1559 against a frozen bar of ≤ 1.05, which the source states as +15.6% of a full call (+16.9% joint), with the kernel growing from 1088 to 1296 instructions (+19.1%). There is no production-shape accuracy claim.

**Status:** closed. The fix is real but costs about 16%, so `PSC_DYN` stays 0 and nothing ships.

### F099 — Folding the row scale into the softmax row max

**Question.** Can F098's per-row P scale be applied in the exponent, folded into the softmax row max, to keep the accuracy and cut the cost?

**Result.** Neither accurate nor cheaper. `i8_sk_fold`/`i8_sk` pools to 1.0042 (33 of 64) and 1.0538 (24 of 36); `sv_fold`/`sv_dyn` is 0.8350 with 0 of 64 wins. The composed cost is 1.1582 against 1.1531 for the dynamic version in the same run, and the static ISA grows by +184 instructions (1088 to 1272) against a frozen expectation of +60 to +150.

**Status:** closed (`PSC_FOLD` stays 0, as does `PSC_DYN`). Corrects F098 §8.4, whose claim that the scaled P stays ≤ 1 is false as written.

### F100 — Per-channel V scale (`VSCALE_CHAN`) fixes the `sv` fold <sub>(stage S6)</sub>

**Question.** Does quantizing V against a per-channel divisor, with `sv` written as 1.0 and the channel scale re-applied in the epilogue, remove the `smooth_v` reversal at N=288?

**Result.** On 100 real captures at N=288 (rms against fp64), the pooled gain over `i8_sk` (above 1 is better) is 1.2666 for `i8_sk_chan` (100 of 100) and 1.2303 for `i8_sk_sv_chan` (95 of 100). The first draft's wording was wrong and was corrected: 1.3122 is the fold gain given `smooth_v`, not the `smooth_v` axis. The `smooth_v` axis, as an error ratio of `smooth_v` on to off (above 1 means `smooth_v` hurts), is 1.0665 under the shipped fold (a 6.65% loss) and 1.0295 under the new fold (still a 2.95% loss). "Flips to a 31% gain" and "the penalty is gone" were retracted; the combined arm's reversal is gone.

**Status:** shipped (behind `VSCALE_CHAN=0`, default off). F101 later reversed the sign of the `smooth_v`-axis loss at N=8771.

### F101 — `VSCALE_CHAN` at the production shape <sub>(stage S7)</sub>

**Question.** Does the per-channel V scale fix hold on 6 N=8771 captures that no int8 arm had touched (blocks 6, 9, 12, 15, 18, 24)?

**Result.** Accuracy only (gain = rms(b)/rms(a); above 1, a is better). The primary prediction passes on all six: `i8_sk_sv_chan` against `i8_sk` is 6 of 6, pooled 1.8095 (bars ≥ 5 of 6 and ≥ 1.10). The `smooth_v` axis under the new fold is 6 of 6 at 1.2480, which reverses F100's N=288 loss; P1 = P2 × P3 exactly (1.4499 × 1.2480 = 1.8095), so the three passes are two facts. One control was falsified (5 of 6, pooled 1.0038 against a bar of 2.0) because its bar was anchored on a block-0-only value; block-matched N=288 blocks give 1.0055.

**Status:** confirmed. It reverses the sign of F100's `smooth_v`-axis loss at N=8771; the N=288 value still stands.

### F102 — The composed cost of `VSCALE_CHAN` <sub>(stage S8)</sub>

**Question.** What does `VSCALE_CHAN` cost in composed (full-call) mode at the production shape, against the frozen bars C1 `sk_chan/sk` ≤ 1.06 and C2 `sv_chan/sv` ≤ 1.08?

**Result.** Both frozen cost predictions were falsified: C1 composed (event) is 1.0728 against ≤ 1.06, and C2 is 1.1112 against ≤ 1.08, with 9 of 9 rounds above the bar for both. The flag stays 0 and nothing is promoted. A flag-on ISA block in the same stage gave 2563 instructions for `sk`, 2665 for `sk_chan` (+102), 2587 for `sv` and 2681 for `sv_chan` (+94).

**Status:** refuted (both cost predictions). The cost was located in later findings (F104 to F108).

### F104 — A launch census, and a fused channel prologue <sub>(stage S9)</sub>

**Question.** Where do `VSCALE_CHAN`'s prologue bytes go, and can a fused prologue be made bit-identical?

**Result.** The census, with no timing, shows `sk_chan` − `sk` and `sv_chan` − `sv` both cost +2 launches, +1 V read and +1 V8 store, 161,667,072 B, while the fused `sv_chan_f` − `sv` is +0 / +0 / +0, 0 B. The fused path is bit-identical on 72 of 72 cases and the flag-off binary is unchanged. It is not claimed to be cheaper.

**Status:** confirmed (the census and the bit-identity gate). F105 refuted the byte attribution as the cost mechanism: `sv_chan_f` − `sv` still costs +10.53% at zero extra bytes.

### F105 — The composed cost of the fused channel prologue <sub>(stage S10)</sub>

**Question.** Does the fused prologue bring composed cost under the bars C1 `sk_chan_f/sk` ≤ 1.06 and C2 `sv_chan_f/sv` ≤ 1.08?

**Result.** C2 is 1.105317 against ≤ 1.08, falsified. C1 is 1.057495 and passes narrowly. The fused prologue does not rescue the per-channel path, and both flags stay 0. A/A spreads were 0.70% and 0.77%.

**Status:** refuted (C2). It overturns F104's byte attribution; F107 and F108 later refuted its quantizer half and confirmed its statistics-kernel half.

### F106 — The `SV_ONE` loop-body specialisation <sub>(stage S11)</sub>

**Question.** Does specialising away the dead `sv` load and fold (`SV_ONE`) bring the per-channel cost under C1 ≤ 1.06 and C2 ≤ 1.08?

**Result.** On the fixed arm C1 is 1.061380 and C2 is 1.106383, both falsified. The census shows the loop body is identical to the per-token arm and the difference is the epilogue re-apply of the channel scale (+128 fp32 multiplies), so the loop-body route is closed. One prediction (C5, 1.002316 and 1.001437) was sign-blind in its frozen form and registers a slowdown.

**Status:** closed (the loop-body route). The epilogue attribution was partly revived by F108 and then not established by F111.

### F107 — Where the per-channel cost lives <sub>(stage S12)</sub>

**Question.** Is the `VSCALE_CHAN` cost in the prologue (the statistics pass and the host sync), rather than in occupancy or the kernel?

**Result.** The occupancy hypothesis (H-OCC) was refuted without the GPU: all 8 arms share 16384 B of shared memory and 4 workgroups per CU, LDS-bound. The timing block was partial (P3 failed). The per-channel prologue is 1.82609× the per-token one, the fused mean-and-amax statistics pass is 2.78474× the mean-only pass (+0.60205 ms), the device-to-host sync makes the full path 11.05% slower than the no-sync one, and the per-channel quantizer itself is neutral (1.00240).

**Status:** refuted (the occupancy hypothesis). F108 withdrew the reading that the prologue dominates: it is 43% of the cost.

### F108 — The same-process split: prologue against kernel <sub>(stage S13)</sub>

**Question.** Is the per-channel cost mostly prologue (frozen prediction R = Δprologue/Δcomposed ≥ 0.80)?

**Result.** The prediction missed: R = 0.4304 against ≥ 0.80, and R ≤ 0.50 means kernel-side. The composed cost is 43.0% prologue and 57.0% attention kernel, the kernel share being an inference by subtraction. It was run as four arms in one process, a disclosed deviation, and the composed ratio sits only marginally beyond the A/A spread.

**Status:** refuted (the prologue-dominance prediction; the 43% and 57% split is the measurement). It withdraws F107's prologue-dominance reading and partly revives F106's epilogue verdict; F111 later found the epilogue attribution not established.

### F111 — The kernel-side epilogue and `SV_ONE` split <sub>(stage S17)</sub>

**Question.** On the kernel itself, does the epilogue re-apply of the channel scale cost more than `SV_ONE` (P1), is `SV_ONE` a null (P2), and is the epilogue difference in [0.8, 1.3] ms (P3)?

**Result.** Additivity is proven (P5) and `SV_ONE` is a null (P2; the pre-registered median-based delta is −0.0838 ms). The epilogue verdict is not established: the pre-registered epilogue difference is +0.6795 ms (paired median +0.3482 ms), but the one-sided sign test gives p = 46/512 = 0.0898, the paired mean is −1.1085 ms, and the A/A-equivalent range of ±2.42 ms exceeds the effect. P3 fails (34.3% below F108's figure), and the sign flipped between the two block attempts.

**Status:** open (the epilogue attribution is unresolved; F108's 57% kernel share remains an inference). The verdict chain for F106's epilogue claim is closed (F106), partly revived (F108), not established (F111).

## 11. The long-N gap and the last Triton stages

At long sequence lengths PR #368 stays ahead non-causally. These stages decompose the gap, test hypotheses for it one at a time, show that the speed ratio depends on a `smooth_k` setting the two kernels did not share, and finally place the gap in the kernel. The Triton work ends here: no flag-gated change closed the gap.

### F112 — The true full-call gap at long N <sub>(stage S18, with supplement F112b)</sub>

**Question.** What is the true full-call, prologue-included, non-causal ratio of ours to PR #368 at N = 8771, 16384, 32768 and 47520 for (1,48,N,128)?

**Result.** With PR #368 as shipped (`smooth_k=True`, the F112b supplement), full-call ours/PR #368 is 1.1005 / 1.1109 / 1.0940 at N = 16384 / 32768 / 47520 (above 1 means ours is slower). That is larger than F074's kernel-only 1.0585 / 1.0719 / 1.0682 by our prologue (full/kernel 1.0391 / 1.0324 / 1.0260). The main run with `smooth_k=False` on both arms gave 0.9449 / 1.0079 / 1.0320 / 1.0161 at the four sizes, so the difference from F074 was the `smooth_k` switch. N=8771 is void (12.88% spread).

**Status:** confirmed (the long-N loss to PR #368 holds for the shipping configuration at 16384, 32768 and 47520).

### F113 — Localising the long-N loss <sub>(stage S19)</sub>

**Question.** Where does the long-N full-call loss to PR #368 come from: bandwidth, re-streaming, rasterisation, occupancy or prologue allocation?

**Result.** The decomposition is exact: full/PR #368 = kernel/PR #368 × full/kernel = 1.0591 × 1.0391, 1.0760 × 1.0324 and 1.0664 × 1.0260 at N = 16384 / 32768 / 47520. Refuted without the GPU: K/V bandwidth arithmetic (identical K/V bytes per MAC), re-streaming (total K/V ratio 0.9946–1.0000), rasterisation and occupancy. The allocation hypothesis was refuted by a pre-registered diagnostic (6 allocations cost 0.4–1.0% of the prologue). What survives is an in-situ interaction, with residuals of 0.17 / 3.2 / 6.2 ms. After re-checking, "linear in N" was retracted (3.249× the time for 2.900× the length) and "1.6–2.4×" was replaced by 1.12 / 2.08 / 2.38×.

**Status:** refuted (the five hypotheses); the in-situ interaction stays open. The first candidate for it was falsified in F114, and F115 attributed it to the quantizer side.

### F114 — A prologue-buffer reuse flag <sub>(stage S20)</sub>

**Question.** Does a default-off prologue-buffer reuse flag remove the in-situ interaction (hypothesis H1′: allocation churn on the DRAM side)?

**Result.** The flag is bit-identical (max abs difference 0.0) and inert (0 new Triton compiles). Reuse/full is 0.99849 at N=32768 and 0.99947 at N=47520, i.e. 0.15% and 0.05% faster. The frozen criterion (≤ 0.995) failed, so H1′ is falsified. The arm meant to test allocation alone was vacuous because of a design defect (it did not allocate per call), so that clause of the frozen rule is unanswered.

**Status:** refuted (H1′); the flag stays default-off.

### F115 — Splitting the in-situ premium by stage <sub>(stage S21, with supplement F115b)</sub>

**Question.** Is the in-situ premium due to a slower quantizer, to a slower attention kernel after it, or to host work?

**Result.** The kernel-after mechanism failed its bar: segment-kernel/our-kernel is 1.0020 at N=16384 and 1.0073 at N=47520 (+0.20% and +0.73%) against a 1.20 bar and an A/A floor of 0.06% and 0.04%, so it is bounded at 0.73% or less. The excess is not host work (a host difference of 0.2237 and 0.1639 ms against a 3.0 ms bar). The premium is GPU-resident and on the quantizer side, but the frozen criteria for naming the quantizer mechanism also failed, so the stage reports the mechanism as unresolved.

**Status:** open (quantizer-side excess indicated; confounds remain).

### F116 — Quantizing Q inside the attention kernel <sub>(stage S22)</sub>

**Question.** Does quantizing Q inside the attention kernel, behind the default-off flag `Q_IN_KERNEL`, speed up the full call without changing accuracy?

**Result.** The flag is additive and accuracy-equivalent (every identity gate true, pooled accuracy gain 0.9999906, 0 NaN), but the speed result is a null. `skipq`/full is 1.00605 at N=8771, 0.99266 at N=16384 and 0.99319 at N=47520 (below 1 is faster). The frozen rule gives NULL because the prediction fails at N=8771, and the block is void under the clock rule (2.1136926 to 2.0373702 GHz, −3.61%). The in-kernel quantizer already existed (`FUSE_Q`), so the baseline in stages 18 and 20 had been the `prologue_fp8` call, not the shipped call.

**Status:** closed (null, and void under the clock rule; the flag stays at 0).

### F117 — The speed ratio is a function of the `smooth_k` setting <sub>(stage S23)</sub>

**Question.** With `smooth_k` matched on both kernels, what is the full-call ratio of ours to PR #368 in each cell, and does a single matched row replace the earlier draft row?

**Result.** The matched pair moves the ratio by 5.63 to 10.50 percentage points across all eight cells (8.08 to 10.50 on the four sound cells), so the ratio depends on the `smooth_k` setting and no single matched row replaces the draft. Non-causal full-call ours/PR #368 (above 1 is slower) at N=16384 / 47520: matched OFF 1.00967 / 1.01600 (parity), matched ON 1.11462 / 1.09803. Causal: matched ON 0.69140 / 0.66537 against OFF 0.77217 / 0.76240. Our kernel moves at most 0.61% with the switch; PR #368's whole call moves 7.2–15.1%. Four of the eight cells are void.

**Status:** confirmed. Replicated by F119.

### F118 — Which `smooth_k` form runs, and what it costs <sub>(stage S24)</sub>

**Question.** Does `smooth_k=True` take the fused or the torch form, what extra work does it add, and how does PR #368 implement it?

**Result.** It takes the fused form in both entry points (24 of 24 cells; the torch `smooth_k_axis` is never executed). ON adds 2 GPU launches and 1 extra read of K (107.8 / 201.3 / 583.9 MB at N=8771 / 16384 / 47520), with no extra V traffic. Direct prologue timing was void under two frozen protocols, so the usable cost is F065's fused figure: +38.1% of the prologue, which is 1.9% of a full call at N=8771. PR #368's ON branch swaps the attention kernel for a raw-Q one.

**Status:** confirmed (form and dispatch are exact; the cost is taken from F065). It narrows F065 and explains the F117 headline through the raw-Q path.

### F119 — A matched `smooth_k`-ON re-time <sub>(stage S25)</sub>

**Question.** Does a matched `smooth_k=ON` re-time reproduce F117's ratios, and is the matched-ON gap on PR #368's side?

**Result.** On three sound cells (16384 causal, 47520 non-causal, 47520 causal) it replicates F117 to 0.05–0.65%. Ours/PR #368 full call (above 1 is slower): matched OFF 0.77722 / 1.01523 / 0.76291, matched ON 0.68958 / 1.09891 / 0.66626. Ours changes by 1.01929 / 1.00429 / 1.00568 between ON and OFF. The equivalence gate passes (0 NaN, output `rel_max` 0.03051) with no kernel edit and no default change. The non-causal matched-ON deficit is on PR #368's side; that the raw-Q swap causes it is an inference.

**Status:** confirmed. Replicates F117.

### A corrected instruction census of the raw-Q kernel <sub>(stage S27)</sub>

**Question.** Which kernel instantiation does PR #368's dispatch actually launch, and what do the instruction counts say about the matched-ON gap at long N?

**Result.** GPU-free. The earlier fork disassembly (the 3 389-instruction loop behind "ours 1.26× better") was of an instantiation that is not launched. For the dispatched one, the fork's loop is 19.7 instructions per column (1 262/64) against 24.8 for ours (397/16), so the fork is 1.26× leaner (reversing F055), and ours spends 1.70× the fork's Q cost per Q row (9.56 against 5.59). The report's first-draft inference that the long-N gap is prologue-side was withdrawn in the same report, and the gap was later placed in the kernel (F125).

**Status:** confirmed. Corrects F054 and F055, which examined the wrong instantiation.

### F120 — Does a wider KV tile help at long N? <sub>(stage S28)</sub>

**Question.** Does widening the KV tile (`BLOCK_N` 32 or 64 against the shipped 16) speed up the long-N full-call path?

**Result.** No. Full-call time against the shipped tile (128×16, `smooth_k` ON) is 1.3808 / 1.3900 for `BLOCK_N`=32 and 1.9474 / 1.9264 for `BLOCK_N`=64 at N=16384 / 47520 (above 1 is slower). Per-column instructions in the KV loop barely change (24.8 / 23.9 / 24.8 for `BLOCK_N` 16 / 32 / 64), but Triton spills 160 registers at `BLOCK_N`=64 (64 at 32) against 0 for the shipped tile, and the spill instructions inside the loop go 0 / 24 / 99 per iteration. The pre-registered prediction failed at both N.

**Status:** refuted (the tile width is not the lever; spilling is the only term that rises with the slowdown, but that it causes it is an inference).

### Measured memory and occupancy model <sub>(stage S30)</sub>

**Question.** What do the planned measurements M1–M4 settle about cache and DRAM bandwidth, the occupancy binder, and whether the loop is memory-bound?

**Result.** M1: L2 delivers 7 005 GB/s, the Infinity Cache 5 825 GB/s and DRAM 626 GB/s. M2: the VGPR file binds at 6 waves/SIMD32 and the effective LDS is 131 072 B per WGP, so F018's "LDS binds at 4" was an artifact of a misreported 65 536 B pool. M3 at N=8771: stripping 11.1% of the instructions cuts the time by 10.5% (strip ratio 0.8947), while removing 97.9% of the K/V footprint moves the time by −0.204%, so the loop is bound by a non-memory resource (issue-bound is an inference, since the strip also removes 4 barriers). M4's cold/warm arm was void, so the cache hit rate stays unmeasured.

**Status:** confirmed for M1–M3; M4 open. Overturns F018's LDS claim and an earlier Infinity Cache bandwidth figure that was 2.3× too low.

### F121 — The lazy softmax rescale behind a uniform branch <sub>(stage S31)</sub>

**Question.** Does skipping the softmax rescale behind a CTA-uniform headroom branch speed up the kernel, given that F042 and F043 said Triton cannot emit that branch?

**Result.** A wash. Full-call lazy/off is in [0.99687, 1.00430] against A/A ratios in [0.99903, 1.00058]. A CTA-wide `tl.max` costs 75 instructions and 4 barriers against the 88-instruction multiply it skips; the not-taken path is 1133 instructions against the shipped 1134 (−1, −0.09%). Accuracy matched the shipped kernel (pooled rms ratio 0.99993 / 0.99991 / 0.99914 for τ = 0.5 / 1 / 2).

**Status:** closed. It overturns F042 and F043's premise that Triton cannot emit the branch, and confirms their economic conclusion that skipping does not pay.

### F122 — The barrier-count ladder <sub>(stage S32)</sub>

**Question.** Is the KV loop barrier-bound or issue-bound?

**Result.** The stage is unresolved by its own frozen rule, which gave H-A at N=8771 non-causal and H-C (unresolved) at the other two cells. Adding 6 barriers per iteration costs +1.787% (N=8771 non-causal), +4.036% (N=8771 causal) and +2.051% (N=47520 non-causal) of a full call, against A/A ratios of 1.00104 / 0.99983 / 1.00116; adding 2 costs +0.487% / +2.446% / +0.562%. The interpolated per-barrier slope is +0.325% / +0.398% / +0.372%, which puts the 4 barriers removed in S30's strip at about 11% / 31% / 13% of its −10.5%: a minority barrier term. Barrier-bound against issue-bound was not separated.

**Status:** open.

### F123 — CU or WGP mode, and the LDS bank count <sub>(stage S33)</sub>

**Question.** Does the kernel launch in CU or WGP mode, and does the 32-bank LLVM feature contradict the ISA's 64 banks?

**Result.** WGP mode: the code object's `COMPUTE_PGM_RSRC1` is `0xE00F001D` with bit 29 set, and flipping the assembler directive changes it to `0xC00F001D`. There is no bank contradiction: 32 banks per compute unit is 64 per WGP (the 32 per compute unit is an inference from the shared feature set), so the premise was wrong.

**Status:** confirmed.

### F124 — gfx1201's `MaxWavesPerEU` <sub>(stage S34)</sub>

**Question.** What is gfx1201's per-GPU `MaxWavesPerEU`, and does it change the finding that the VGPR file binds at 6?

**Result.** `MaxWavesPerEU(GK_GFX1201)` is 16, as is gfx1200's, read from the compiler's tables through the transitive feature closure. The VGPR-binds-at-6 conclusion stands. The installed toolchain's value could not be verified, but 10, 16 and 20 are all at least 6, so the conclusion does not depend on it.

**Status:** confirmed.

### F125 — Kernel against prologue: where the matched-ON gap lives <sub>(stage S35)</sub>

**Question.** Is the matched-ON long-N gap to PR #368 in the kernel or in the prologue?

**Result.** In the kernel. Ours/PR #368 full call is 1.11472 at N=16384 and 1.09831 at N=47520. As shares of the gap (our full-call time minus PR #368's), the kernel term is +1.1001 and the prologue term −0.1401 at N=16384, and +1.2344 and −0.3301 at N=47520. Our prologue is a net advantage, because it is faster than PR #368's with `smooth_k` on: it takes 0.75004 of PR #368's prologue time at N=16384 and 0.33142 at N=47520, where PR #368's prologue costs 3.0× ours. The prediction that the prologue would carry at least 10% of the gap was falsified.

**Status:** confirmed. It sends the next stage (F126) at the kernel.

### F126 — Attacking the kernel with an occupancy flag <sub>(stage S36)</sub>

**Question.** Can a default-off flag (`waves_per_eu`) close the long-N kernel gap?

**Result.** No. `waves_per_eu=7` costs 23 VGPR spills, with a full-call ratio of 1.36924 and a kernel-only ratio of 1.39320 at N=47520 non-causal (above 1 is slower). The instruction census gives `r_instr` = 1.1986: we issue 1.20× more instructions per unit of work than PR #368. No flag-gated Triton change closes the gap.

**Status:** closed. It overturns an earlier hardware-model note that the kernel already sits at its issue floor; the tile route was closed in F120.

## 12. Hand-editing Triton's compiled output

Before writing a kernel by hand, the project tried editing Triton's compiled output (the `llir`, `ttgir` and `amdgcn` stages) and loading the result through `TRITON_KERNEL_OVERRIDE`. These experiments located where the loop's excess lives, showed that the override route is not surgical, and found no edit that cleared its frozen bar.

### F127 — An instruction-level audit of the shipped kernel's KV loop <sub>(track H1)</sub>

**Question.** Where is the shipped default kernel's KV loop, and what does it contain, instruction by instruction?

**Result.** The shipped default is `FUSE_Q=1`, not `FUSE_Q=0`, and its non-causal artifact was verified by hash. The KV body is 427 static and 391 executed slots, with 32 `v_wmma` and 16 barrier instructions (26 listing-wide). The causal `FUSE_Q=1` artifact could not be pinned by hash.

**Status:** confirmed (static). F129 found that the real entry point compiles a slightly different object.

### F128 — Loading a prebuilt code object without compiling <sub>(track H1)</sub>

**Question.** Can an edited kernel ship as a prebuilt gfx1201 code object loaded with zero compilation, and could it fail the way F001's wheel did?

**Result.** By reading the source, yes. A cache-group hit returns before any compile stage runs, through Triton's documented cache-manager hook, and the loader needs only the kernel's metadata and its `.hsaco` code object. The `TRITON_KERNEL_OVERRIDE` route is a development route only: it substitutes after `compile_ir`, so it does not skip compilation.

**Status:** open (read, not executed).

### F129 — The audited object is not the object that runs <sub>(track H2)</sub>

**Question.** Is the object that the shipped entry point compiles the one that the audit and the frozen pre-registration pinned?

**Result.** No. `flash_attn_fp8(FUSE_Q=1)` compiles to 2345 opcodes, a 428-slot KV body and 18 body `s_delay_alu` hints at N=8771 non-causal, against the audited object's 2343, 427 and 17: a difference of 2 slots and 1 hint, with 236 VGPR, 47 SGPR and 0 spills in both. A four-way bisect traced it to the runtime tensor arguments (Triton's per-argument specialisation), not to constexprs.

**Status:** confirmed (measured, GPU-free). Corrects F127's pinned object.

### Where does the roughly 20% loop excess come from? <sub>(track H2a, GPU-free)</sub>

**Question.** Where does the roughly 20% excess of our KV loop against PR #368's come from?

**Result.** A static class-by-class census compares the `FUSE_Q=0` loop that stages 35 and 36 timed (12.406 slots per `wmma`) with PR #368's (10.344). The excess is 2.062 slots per `wmma`, in three classes: fp32 multiplies +2.508, LDS reads +1.094 and barriers +0.703. The shipped `FUSE_Q=1` loop is 13.344 static and 12.219 executed slots per `wmma`; the 12.41 that had been quoted for "ours" belongs to the `FUSE_Q=0` build, not the shipped kernel.

**Status:** confirmed (static census). The attribution of the LDS-read excess to P was later re-attributed to V's staging by F133.

### Deleting the `s_delay_alu` hints in the KV loop <sub>(track H2b)</sub>

**Question.** Does deleting the `s_delay_alu` hints in the KV body (edit E2, applied with `TRITON_KERNEL_OVERRIDE` at the `amdgcn` stage) make the kernel at least 1.5% faster?

**Result.** No. E2 is bit-identical but 3.09% to 3.75% slower at every cell, against a same-process A/A of 0.007% to 0.161%. Edit/shipped ratios are 1.035445 (N=8771 non-causal), 1.037462 (its repeat), 1.030879 (N=8771 causal) and 1.035631 (N=47520 non-causal), full call, one process per cell.

**Status:** refuted (the frozen bar was at least 1.5% faster).

### F130 — A wave-ballot lazy rescale <sub>(track H3)</sub>

**Question.** Can a per-wave ballot predicate replace the CTA-wide `tl.max` in the lazy softmax rescale of F121, at lower cost?

**Result.** The ballot lowers to one instruction and costs +5 instructions in total, against +82 for F121's reduction. The KV body goes from 496 to 435 slots (−61, −12.30%) with 236 VGPR, 47 SGPR and 0 spills, and the offline pipeline reproduces both pinned code objects byte for byte. But the candidate is invalid (F131), and it was never executed: no timing, no accuracy.

**Status:** refuted (the candidate was retracted; the ballot's cost claim stands).

### F131 — A wave-uniform predicate is not a CTA-uniform predicate <sub>(track H3)</sub>

**Question.** Is H3's per-wave ballot branch legal and exact?

**Result.** Two measured defects. The branch body contains two workgroup-barrier pairs but is entered per wave, so a workgroup barrier reached by only some waves does not complete: a hang that no accuracy gate can catch (F121's branch is fed by an LDS-broadcast scalar and is CTA-uniform, so its barrier is legal). And the accumulator has its warp bits along N while the row vectors `m_i` and `l_i` have both along M, so the wave that advances `m_i[r]` is not the wave that scales `acc[r,:]`. Any per-wave gate in this kernel must check, before building, for a workgroup barrier in the branch body and for one wave partition shared by every tensor it updates.

**Status:** confirmed (a reusable negative result; static, GPU-free). It retracts F130's candidate.

### F132 — A GPU-stage pre-registration for the ballot candidate

**Question.** How should the H3 candidate be tested on the GPU (an override at the `llir` stage, gates G0 to G8)?

**Result.** The pre-registration was withdrawn and never run: freezing gates for an invalid object would have turned a broken candidate into a runnable experiment. The gates stay in the file as a record, with a new liveness gate (a hard wall-clock cap and a post-call sync that must return) that would have caught F131's first defect. Its own gate G0 was also wrong, since the listings differ in 1 216 distinct lines rather than only at the predicate site.

**Status:** closed (withdrawn).

### F133 — Giving both dots the same wave layout <sub>(track H4)</sub>

**Question.** Does moving the PV dot's accumulator from the `#mma1` layout to the QK dot's `#mma` layout remove LDS round trips and speed up the KV loop?

**Result.** GPU-free. It compiles for gfx1201 with `vgpr_count` unchanged at 236 and 0 spills, and it deletes the two `128x1xf32` layout conversions (the alpha hop and the epilogue `acc*(448/l_i)`) and the P staging. But the KV body grows from 427 to 518 slots (+21.3%) and LDS reads from 43 to 72, while barrier pairs fall from 4 to 2. The V operand's per-wave read doubles (`ds_load_u8` 32 to 64), because under `#mma` each wave reads the whole tile. So the mismatch's real cost is the two hops, not the fp8 P staging, and the LDS-read excess attributed to P in H2a (and in the rationale of edit E3) is V's staging.

**Status:** refuted (a static regression of +21.3%). Corrects H2a's attribution.

### A frozen GPU stage for edits E1 and H4 <sub>(track H5)</sub>

**Question.** Do E1 (an `llir` override) and H4 (a `ttgir` override) reach their frozen speed predictions?

**Result.** Not run as written. The frozen predictions were H4 ≥ 1.05 (a falsification arm) and E1 between 0.965 and 0.990, with N=16384 pre-registered void and a liveness gate (run by a barrier-liveness checker whose controls validated: the shipped and H4 listings pass, the H3 one fails) before any launch. E1 was later run on its own under the H2 pre-registration (F134) and H4 was refuted statically (F133).

**Status:** open (never run as a combined stage; its H4 arm was refuted statically in F133 and its E1 arm was run separately in F134).

### F134 — E1: hoisting `qs*qk_scale` out of the KV loop <sub>(track H2d)</sub>

**Question.** Does an `llir`-stage hoist of `qs*qk_scale` out of the KV loop reach the frozen promotion bar of a ratio of 0.985 or lower at N=8771 non-causal?

**Result.** It removes exactly the predicted arithmetic (`fmul` 461 to 447 in the `llir`, −14, nothing else) and is a real, repeatable gain, but below the bar. E1/shipped is 0.986376 at N=8771 non-causal (A/A 1.000078), 0.987009 at N=8771 causal and 0.989889 at N=47520 non-causal, i.e. −1.36% / −1.30% / −1.01%, full call, same-process A/A, one process per cell. The fp64 accuracy check is bit-equal on 24 of 24 cells (8 seeds × 3 cells).

**Status:** refuted (rejected by the frozen bar; the pre-registered gate G0 also fails, so it is rejected on every reading).

### F135 — The `llir` override route is not surgical <sub>(track H2d)</sub>

**Question.** Does editing the `llir` stage change only the instructions the edit targets?

**Result.** No. The override replaces the result of the `llir` stage after it ran, so the backend re-runs instruction selection, register allocation and VOPD pairing on the substituted text. The edit removes 14 `fmul`, yet the KV body loses 9 / 10 / 6 slots at the three cells while 9–14 other opcodes move. A gate requiring that the diff contains only the predicted opcode changes cannot be met by an `llir`-stage rewrite; only a pure deletion, like E2's, leaves the rest of the schedule alone.

**Status:** confirmed (measured on 3 cells; the general statement is an inference from two).

### F136 — The conversion factor from instruction count to time does not transfer

**Question.** Does the project's `0.946% time per 1% instructions` conversion factor predict the gain from a body-only arithmetic removal?

**Result.** No. That factor comes from a 130-of-1171-instruction deletion on the `FUSE_Q=0` listing. E1 removes 0.17% of the real listing (2345 to 2341) yet buys 1.36% of wall time, 8× what the factor predicts, while against body slots (−2.10%) the factor over-predicts (1.99% against 1.36% measured). A per-class or per-slot model is needed, because the whole-listing count is the wrong normaliser.

**Status:** open (labelled inference).

## 13. SK1: a hand-written HIP kernel

A hand-written HIP kernel, SK1, designed from what the Triton work had learned. Variants were built one change at a time and judged against thresholds frozen before the run, with bit-identity gates and ratio-only timing. Two variants were wins: `sk1_t1` (one softmax rescale per 64 keys) and `sk1_t4a1` (mask and skip work behind one branch). Most of the rest were refuted.

### A design for a hand-written HIP kernel <sub>(track H6)</sub>

**Question.** What should a hand-written HIP attention kernel for gfx1201 look like, given what the Triton work showed?

**Result.** Design only. fp8 e4m3 Q and K with per-token scales, fp8 V, `smooth_k`, a causal split loop and ragged N with no per-iteration mask; a declared 161-VGPR budget and 10 build-time gates; and an estimated 5.8–5.9 `slots/wmma` (370 to 378 slots per 64 `wmma`) against 13.34 for the shipped Triton loop and 10.34 for PR #368. The estimates are labelled estimates, and nothing was built or run. The toolchain recipe (offline compile, `.hsaco`, `ctypes` loader) had been verified offline only.

**Status:** closed (design only). It was built as SK1 in H7, where the loop came out at 12.609 `slots/wmma`, far above the 5.8–5.9 estimate.

### SK1 built, accuracy-checked and timed <sub>(track H7)</sub>

**Question.** Does the hand-written SK1 kernel pass its gates, match the shipped kernel's accuracy, and beat the shipped kernel and PR #368?

**Result.** It builds as recorded (217 VGPR, 0 spills, 38 912 B of LDS) and passes its gates, and its error against an fp64 reference, as a ratio to the shipped Triton kernel's, is 0.9941 to 1.0017 over 18 of 18 cells with 0 NaN/Inf. Full-call SK1/shipped (below 1 is faster) is 0.8547 / 0.8042 / 0.7874 causal and 1.0494 / 1.0155 / 1.0024 non-causal at N=8771 / 16384 / 47520: 1.17× / 1.24× / 1.27× faster causally (1.28–1.37× faster than PR #368) and 4.9% / 1.6% / 0.2% slower non-causally. The kernel alone is faster at every N; the non-causal deficit is the prologue, padding and V transpose. Its KV loop is 12.609 slots per `wmma`, leaner than the shipped kernel's static 13.344 but fatter than PR #368's 10.344, so the census and the wall clock disagree.

**Status:** confirmed (the causal win; non-causal is a wash). Contrast F020's first HIP kernel, which was 11.3× slower than PR #368.

### SK1 with a fused prologue, the 16-cell scoreboard and a loop census <sub>(track H8)</sub>

**Question.** Does fusing the quantizer, transpose and pad prologue close SK1's non-causal deficit, and what does the KV-loop census say?

**Result.** A fused quantizer writes all four SK1 inputs in one pass and is bit-identical to H7's path on 10 of 10 gate cells and on all 16 timed cells. It passes its frozen prologue test (new/old prologue time 0.4049 at N=8771 and 0.4136 at N=47520 against a bar of 0.75; the magnitude is not claimed), which closes the non-causal deficit: full-call SK1/shipped is 0.9680 (H7: 1.0494) at N=8771 non-causal and 0.7385 (H7: 0.8547) causal. One of eight predictions was falsified (P5: that the pad's cost would show up as the aligned N=8768 being cheaper than N=8771; it was relatively more expensive, 0.9993 against 0.9680), and the loop census left the issue-bound against matrix-bound question open.

**Status:** confirmed (the fused prologue); nothing shipped.

### Variant sweep: one rescale per 64 keys <sub>(track H9; pre-registration F137)</sub>

**Question.** Do four pre-registered SK1 variants beat `sk1` by the frozen thresholds (kernel-only/`sk1_kernel` ≤ 0.98 at both N and both causal flags with `smooth_k` off, and full-call/`sk1_full` ≤ 0.99 at both production-shape non-causal cells)?

**Result.** `sk1_t1`, which does one softmax rescale per 64 keys and re-orders the QK, P and PV phases, is a real lever: kernel-only/`sk1_kernel` is 0.9179–0.9306 and the full call 5.1–7.8% faster at all 8 cells, so the frozen rule gives CANDIDATE. At the cell that motivated the track (N=47520 non-causal, `smooth_k` on), its kernel alone is 3.5% faster than PR #368's full call and its full call 1.05% faster. `sk1b` (0.9865–0.9970) and `sk1_c` (0.9897–0.9931) are non-levers and `sk1_2q` fails its offline gate (256 VGPRs, 71 and 99 spills). The KV loop shrinks from 807/64 = 12.609 to 757/64 = 11.828 slots per `wmma`, but the measured gain exceeds the census-predicted bound, which is refuted; the evidence is inconsistent with a matrix-bound loop (an inference).

**Status:** confirmed (`sk1_t1` is a candidate; not promoted at this point). Refutes the upper bound given for it in H8's census.

### Gates and a 16-cell scoreboard for the one-rescale variant <sub>(track H10a; pre-registration F138)</sub>

**Question.** Does `sk1_t1` pass the owed accuracy, edge-shape and 16-cell timing gates, and does the frozen decision rule make it a candidate?

**Result.** The frozen rule fires: `sk1_t1` is a candidate. Against `sk1` (below 1 is faster), kernel-only is at most 0.98 at all 6 `smooth_k`-off verdict cells (0.9191 to 0.9318) and full call at most 0.99 at N=8771 and N=47520 non-causal (0.9246 and 0.9206). fp64 accuracy passes 8 of 8 cells (`R_vs_sk1` 0.999675–1.000651, 0 NaN/Inf) and 112 of 112 edge cells, with 13 of 13 attempted refusals raising. At the cell that motivated H9, `sk1_t1`/PR #368 is 0.9650 kernel-only and 0.9885 full call; N=16384 is void.

**Status:** confirmed (a candidate; nothing promoted at this stage).

### Is the KV loop limited by the latency of its LDS reads? <sub>(track H11a; pre-registrations F139)</sub>

**Question.** Is the `sk1_t1` KV loop issue-bound, matrix-bound, or limited by the latency of its LDS reads?

**Result.** The primary ladder, which strips one pipe's instructions at a time, failed its own null gate: only `strip_vmul` was admissible (ρ 0.6702 and 0.6697, so the loop is not matrix-bound), and stripping LDS reads or gathers made the output non-finite. A finiteness-preserving repair (each LDS read replaced by writes of 0, net +48 slots) gave `LDS_LATENCY_LEVER`: `lds_swap` gains 13.61% and 14.52% at N=8771 and N=47520 non-causal even after paying the extra issue slots, an upper bound on what any latency-hiding scheme could recover. The frozen rule separates issue from non-issue, not LDS latency from LDS-pipe occupancy.

**Status:** confirmed, narrowed by H12.

### Making the K/V fragments arrive earlier by rescheduling <sub>(track H12; pre-registration F140)</sub>

**Question.** Can the KV-loop LDS fragment reads of `sk1_t1` be made to arrive cheaper by pure source reordering (three single-variable variants)?

**Result.** All three variants are NON_LEVER. Kernel/`sk1_t1` (below 1 is faster) at N=8771 and N=47520 non-causal is 0.9943 and 0.9938 for `t2c` (the per-row alpha broadcast moved earlier, fragment reads unmoved; the compiler re-allocated the whole loop), 1.0456 and 1.0487 for `t2b` (partial hoist) and 1.0793 and 1.0789 for `t2d` (half the V reads moved about 650 slots from their consumer): the further a read is hoisted, the slower the kernel, against frozen predictions of 0.965 to 1.000. Giving half the reads that slack recovered none of the 13.61% and 14.52% that deleting them gained in H11a, so the scheduling mechanism is refuted; whether the cost is LDS latency or LDS-pipe occupancy is still not separated.

**Status:** closed (the "issue the reads early" family). Narrows H11a's lever to LDS latency or occupancy without a scheduling fix.

### A wave-uniform skip of the softmax rescale <sub>(track H13; pre-registrations F141 and F142)</sub>

**Question.** Can a wave-uniform branch that skips the softmax rescale when `alpha == 1` speed up `sk1_t1` while staying bit-identical?

**Result.** The first build (`sk1_t3`) failed bit-identity (12 of 30 variant-cell pairs differ) because the branch let the compiler split a fused multiply-add; a repair (`sk1_t3b`) restores it on 30 of 30 pairs. A CPU census gives skip rates of 0.6914 at N=8771 non-causal and 0.9065 at N=47520 non-causal. Timed against `sk1_t1` (below 1 is faster, `smooth_k` off), `sk1_t3b` is 1.0296 at N=8771 and 1.0235 at N=47520 non-causal (1.0490 at the adversarial cell), so it is a NON_LEVER: the skip loses even at N=47520, where its census skip rate is 0.9065.

**Status:** closed (the repaired variant is slower; the rescale-skip route is closed for SK1).

### Fragments straight from global memory <sub>(track H14; pre-registration F143)</sub>

**Question.** Does deleting the LDS tile staging and the per-iteration barrier from `sk1_t1`, so that fragments are read straight from global memory, make the kernel faster?

**Result.** No. `sk1_g` is a NON_LEVER and its waves-per-EU follow-up `sk1_g1` is not admissible; the winner is none. Kernel-only `sk1_g`/`sk1_t1` (above 1 is slower) is 1.4588 at N=8771 non-causal and 1.4391 at N=47520, i.e. 44–52% slower, against a pre-registered range of [1.03, 1.12]: the predicted sign was right, the size under-predicted by 4–5×. `sk1_g1` is 1.4663 and 1.5067, and its lower VGPR counts (192 and 184) bought nothing.

**Status:** refuted (the direct-global route is closed).

### Roofline microbenchmarks: where the remaining time goes <sub>(track H15; pre-registration F144)</sub>

**Question.** Where does `sk1_t1`'s remaining time go: the WMMA pipe, the LDS pipe, or the instruction stream?

**Result.** Register-resident microbenchmarks give a compliant fp8 WMMA peak of 359.1 TFLOP/s against 199.6 for fp16 (ratio 1.799), `v_wmma` dependent latency of 27.0 ticks, and marginal issue costs of 8 (fp8) and 16 (fp16) ticks, so the instruction-rate ratio is 2×; the LDS read roof is 14.58 TB/s. `sk1_t1` runs at 0.407 and 0.409 of the fp8 peak at N=8771 and 47520. The ranking is WMMA work at 40.7% (irreducible), then the 488 extra instructions per 64 `v_wmma`, 36.1% of the kernel time at N=8771, the largest recoverable item; LDS at 47% of its roof and WMMA latency are not limiters. F002's 195.6 TFLOP/s loop rate was therefore an achieved rate, not a ceiling.

**Status:** confirmed.

### The instruction stream: three variants and two probes <sub>(track H16; pre-registration F145)</sub>

**Question.** Do three single-variable edits of `sk1_t1`, and two probes, cut H15's 488 extra instructions per 64 `v_wmma` enough to be at least 2% faster?

**Result.** One lever: `sk1_t4a1`, which puts the mask-and-skip select group behind one CTA-uniform `if (need_mask)`, bit-identical to `sk1_t1` on all 32 accuracy cells. Kernel-only `sk1_t4a1`/`sk1_t1` (below 1 is faster) is 0.9316 at N=8771 and 0.9284 at N=47520 non-causal, and 0.9253 to 0.9325 over the 12 non-void cells of the 16-cell re-run; at N=47520 non-causal with `smooth_k` on, full-call `sk1_t4a1`/PR #368 is 0.9216. The non-levers, kernel/`sk1_t1` at N=8771 and 47520, are `t4a2` (predicate deletion) 0.9985 and 0.9987, `t4b` (fold `c_q` into the exponent) 0.9868 and 0.9866, `t4c` (strength-reduced staging addresses) 1.0060 and 1.0060, and probe A (reverse `start_m` causal) 0.9849 and 0.9912. The gain is not separated from the loop reschedule that also lowered VGPRs from 240 to 224.

**Status:** confirmed (`sk1_t4a1` is a lever); shipped in H18 as the packaged kernel.

### F147 — The KV-loop instruction budget <sub>(track H19, step 1; GPU-free)</sub>

**Question.** Which lines of the KV loop account for the slots per 64 `v_wmma`, and where is the recoverable gap?

**Result.** Static slots per 64 `v_wmma`: `sk1_t1` 754 non-causal (11.781 per `wmma`) and 757 causal; the packaged base `sk1_t4a1` 776 (12.125); PR #368 1324 per 128 `v_wmma` (10.344). The base's largest lines are `WAIT` 108 (13.9%), `ADDR` 59 (7.6%) and `SCHED` 53 (6.8%), and the recoverable gap is the WAIT/SCHED line, 161 slots against a floor of 8. `need_mask` is true on only 1 of 138 key tiles at N=8771 and never executes at N=47520, so the static census overstates the base.

**Status:** confirmed.

### F148 — Three variants aimed at the wait/schedule line <sub>(track H19, step 2)</sub>

**Question.** Does any of up to three single-variable reorderings of `sk1_t4a1` reach kernel/base ≤ 0.98 at both N=8771 and N=47520 non-causal?

**Result.** No lever; the winner is none. (a) Dual-issue pairing: `sk1_t5a` and `sk1_t5d` are void, with no slot drop (776), and the residue is at most about 62 slots (8%). (b) A packed-fp16 softmax tail is refuted by the ISA (gfx1201 has no packed `exp2` and no `V_PK_SUB_F16`), so it was not built. (c) Load batching: `t5b`, `t5c`, `t5e` and `t5f` all reach 765 slots (11.953 per `wmma`, −1.4% static) and are bit-identical at all 8 cells. Timed kernel/base at N=8771 and N=47520 non-causal, `smooth_k` off: `t5b` 1.0016 and 1.0081, `t5e` 0.9979 and 1.0010, `t5f` 1.0020 and 1.0076, all NON_LEVER; `t5c` was not timed (`t5f` subsumes it).

**Status:** closed (the packaged object is unchanged).

### F149 — A design study for overlapping the matrix and softmax phases <sub>(track H20; GPU-free)</sub>

**Question.** Can a second-generation kernel (SK2) overlap the WMMA and softmax phases profitably on gfx1201, and which design is worth building?

**Result.** Design only. The premise that the matrix pipe needs to be kept busier is already refuted by measurement: `sk1_t4a1` runs it at 43.7% of its measured peak with dependent latency hidden, and 107 of the 161 `WAIT`/`SCHED` slots are ALU dependency-counter scaffolding, not memory waits. FlashAttention-3's overlap schemes do not port (gfx1201 lacks async WGMMA, TMA, `setmaxnreg` and sub-workgroup named barriers). Of three RDNA4-native structures costed against the real register and LDS budgets, S1a is refused on registers (264 VGPR), S2 on LDS (4 buffers need 67 584 B against a 65 536 B cap) and S3 three ways; only S1b survives, with a predicted net gain of +2.2% to +13.6% (point estimate +3.4%, below the 10% bar) that rests on assumed clock readings and an assumed overlap fraction.

**Status:** open (design only; nothing built or promoted).

### F154 — int8 Q·K in the hand-written kernel

**Question.** Does PR #368's kernel really leave Q in fp16, and can per-token int8 Q·K with `smooth_k` make the hand-written kernel more accurate without costing speed?

**Result.** PR #368's source quantizes Q to int8 inside the kernel, with one scale per 32 rows. The fp32 re-implementation behind F058 left Q unquantized, which made PR #368 look more precise than it is. With Q quantized, PR #368 still beats per-token fp8 on the calm layers, now by 3.3–6.4×, and still loses by 4.8–200× on Krea2's first block. Per-token int8 Q·K with `smooth_k` beats per-token fp8 on 9 of 10 captures and the corrected PR #368 model on all 10. On this card the int8 and fp8 matrix instructions run at the same rate (27 cycles dependent latency for both). The int8 variant of the shipped kernel (`sk1_t6i`) is more accurate than the shipped fp8 kernel on every test cell: error ratio 0.59–0.91 on real captures, 0.97–0.98 on the reference cells, at most 1.0 on all 112 edge cells. It has no non-finite output up to the fp16 maximum and is 1.6–2.5 % slower (kernel-only, against a 3 % bar).

**Status:** confirmed. Shipped as an opt-in switch first (F157), then as the default (F159).

### F155 — Cheap probes before an overlap rewrite <sub>(track H25)</sub>

**Question.** A design study predicted +3–8 % from restructuring the kernel so that one tile's matrix work overlaps another tile's softmax. Before building it, can three cheap probes show whether it is worth it: moving one instruction group with the work held fixed, adding a barrier mid-iteration, and raising wave priority with `s_setprio` around the loads?

**Result.** The first probe could not be built as a fair A/B. In both constructions tried, the wait and stall instructions the compiler emits changed with the group's position, so the two arms never had the same instruction count, and the probe's own validity check failed before any timing ran. The other two probes ran. One extra barrier pair per loop iteration costs only +0.62 % at N=8771 and +0.94 % at N=47520 (non-causal), with bit-identical output and unchanged register use. That closes the idea of saving time by removing barriers, and it puts the barrier cost of the overlap design at about twice what the design study assumed. `s_setprio` around the load groups costs +0.47 % to +0.96 % in all four cells instead of saving the 2 % the decision rule asked for.

**Status:** closed. The overlap rewrite was not started.

### F156 — A head_dim 64 kernel <sub>(track H26)</sub>

**Question.** Can a port of the D=128 kernel serve head_dim 64, used by older model families, faster than the PR #368 kernel those calls use today?

**Result.** The port builds clean: no spills, half the shared memory of the D=128 kernel, and three variants (two tile sizes, two occupancy targets) that are bit-identical to each other on all 122 accuracy cells and finite on all 288 outlier cells. The D=128 path does not change by a bit. But the default variant used 224 registers where about 176 were predicted, so its occupancy stayed at the D=128 kernel's 6 waves per SIMD. The two variants forced to 8 waves did reach 176 registers, and still every variant was 1.55–2.7× slower than PR #368's D=64 path at the timed shapes. It also misses the accuracy bar at 5 of 112 edge cells (the shipped D=128 kernel misses at 8 of 122 cells of the same set).

**Status:** refuted. The object is built and packaged, but nothing routes to it; head_dim 64 keeps using PR #368's kernel.

## 14. Packaging, shipping and end to end

Packaging SK1 behind a flag, promoting it to default-on with automatic fallback, a real fp8 overflow found when a render went black and its fix, end-to-end tests inside Krea2, and widening the set of inputs the kernel accepts.

### Packaging `sk1_t1` behind an off-by-default flag <sub>(track H10b)</sub>

**Question.** Can the prebuilt `sk1_t1` code object ship as package data behind an off-by-default flag, with a wheel that is built and install-checked?

**Result.** Yes. The gfx1201-only code object ships in a new `sk1_backend` subpackage with a `ctypes` loader that has no hard-coded install path. With the flag off, output equals the shipped default (0 differing elements on all 3 smoke shapes); with it on, output equals the raw SK1 launch, with `R_vs_off` 0.99891 / 1.12783 / 1.02711 against a bar of 1.25, and NHD layout, head_dim 64 and `return_lse` fall back bit-identically. A wheel was built and its install-target check passes; the checking found and fixed one real defect (the opt-in defaulted `smooth_k=False` while the shipped HND path defaults to True).

**Status:** shipped (behind an off-by-default flag). Superseded by H18, which made the flag default-on and packaged `sk1_t4a1`.

### Promotion: `sk1_t4a1` packaged, default on with fallback <sub>(track H18; pre-registration F146)</sub>

**Question.** Do the nine frozen predictions pass, so that `sk1_t4a1` can be packaged and the SK1 backend made default-on on gfx1201 with automatic fallback elsewhere?

**Result.** All nine frozen predictions pass and the decision rule fires the promotion. Gates: 112 of 112 edge cells bit-identical to `sk1_t1`; 13 of 13 attempted refusals raise; a simulated non-gfx1201 architecture and a simulated load failure fall back bit-identically with one log line and no raise. Default path over the flag-off path (full call at (1,48,8771,128); below 1 is faster) is 0.824345 non-causal and 0.509416 causal, with A/A twins within 0.48%; the frozen prediction of 0.90–0.97 was wrong. Routing: with `SAGEATTN_SK1_BACKEND` unset the backend is on and non-strict (silent fallback, at most one stderr line per process); `=0` turns it off and it is never loaded; `=1` makes it strict and it raises if it cannot load. The packaged object is `sk1_t4a1.gfx1201.hsaco`.

**Status:** shipped (default on for gfx1201 with silent fallback elsewhere). Supersedes H10b's off-by-default state.

### F150 — An fp8 overflow in the shipped default, and its fix <sub>(track H21)</sub>

**Question.** Why did a Krea2 render (fp16, 8 steps) go black from step 8, and can the cause be fixed without changing any result that was already correct?

**Result.** The SK1 prebuilt path, default-on since H18, folded the softmax weight and V's scale into one unclamped fp8 conversion, `e4m3(p · max(amax_v, 1))` with `p ≤ 1`, so any key token with |V| above 448 overflowed and only the SK1 path went non-finite. On the black-render configuration through `sageattn(...)` the old object returned 7 721 600 non-finite elements; the repaired kernel (`sk1_t4a1s`) returns 0, is bit-identical to the old one on all 181 test cells, and is finite on all 288 outlier-sweep cells (the old kernel is non-finite on 99.986% of elements at the worst cell). The cost by event timer is 1.00401 / 1.00518 / 1.00032 against a 1.01 bar, passing on one disclosed stricter re-run. No captured workload exercised the bug (the largest |V| in 61 captures is 201.25), which is why every earlier test missed it.

**Status:** shipped. Corrects the object promoted in H18. The work included an audit of every fp8 conversion on the SK1 path (Q, K, V and P).

### F151 — End-to-end Krea2: the first attention-backend comparison <sub>(track H22)</sub>

**Question.** End to end in Krea2, how do ComfyUI's default SDPA, SageAttention 1.x int8 (`old`) and the H21 fp8 build (`new`) compare in speed, accuracy and image quality?

**Result.** Measured in bf16 with Krea2 Turbo (fp8-scaled) at 1 MP and 2 MP, 8 steps, 3 prompts × 3 seeds. Time per step relative to SDPA is 0.9691× for SageAttention 1.x (`old`) and 0.9906× for the H21 build (`new`) at 1 MP, and 0.9031× and 0.9101× at 2 MP; latent error against SDPA is 0.382 (`old`) and 0.186 (`new`) at 1 MP and 0.394 and 0.225 at 2 MP. ComfyUI's `smooth_k` gate was on for only about 4% of Krea2's attention calls (96 of 2304 at 1 MP, 81 of 2304 at 2 MP). However, `new` did not run SK1: the model computed in bf16, SK1 accepts only fp16, and it ran the native gfx12 fallback on every call.

**Status:** refuted for the `new` arm, whose numbers are fallback numbers (see H22b). The SDPA and `old` numbers stand.

### F152 — Krea2 end to end again, in fp16, with SK1 proven to run <sub>(track H22b)</sub>

**Question.** With the dtype corrected so that SK1 actually runs, how do SDPA, `old` and `new` compare end to end in fp16?

**Result.** H22's `new` arm never ran SK1, and its claim that empty error logs proved otherwise is retracted. In fp16 with a community Krea2 int8 fine-tune, time per step relative to SDPA is 0.9562× (`old`) and 0.9348× (`new`) at 1 MP and 0.8972× and 0.8554× at 2 MP, so `new` is the fastest arm: 6.5% and 14.5% faster than SDPA and 2.2% and 4.7% faster than `old`. SK1 served 4 368 of 4 368 self-attention calls with 0 non-finite values in 27 648 attention outputs, and `new` is closer to SDPA than `old` in all 4 run × resolution combinations; the strict gate failed on 624 contiguity fallbacks per slot (the text-fusion calls, 12.5% of calls). Cross-process bit-identity holds only if the text conditioning is identical: a 3.0e-6 difference in the text-encoder output moves the final latent by 0.04–0.58 relative RMS (median 0.18).

**Status:** confirmed. Overturns H22's `new`-arm results; H23 removed the contiguity fallbacks.

### F153 — Widening SK1's envelope to strided and NHD inputs <sub>(track H23)</sub>

**Question.** Can SK1's envelope be widened to strided HND and NHD inputs, bit for bit, without changing anything it already serves?

**Result.** All frozen gates pass: bit-identity on 184 of 184 cells, 181 of 181 on the unmodified H21 test and 288 of 288 outlier-sweep cells with 0 non-finite. The timing gate (widened/H21 ratio on inputs already served, bar 1.005) failed on its first run (1.0153 / 1.0076 / 1.0004) and passed on one disclosed stricter re-run (1.0011 / 1.0030 / 1.0003). The widened kernel takes 0.584 to 0.858 of the native fallback's time at NHD production shapes (N ≥ 8771) and is 1.13× to 5.1× slower at the tiny text-fusion shapes (at most 0.17 ms per call). In Krea2 end to end SK1 now serves 4 992 of 4 992 attention calls (it was 4 368), and median step time changes by +0.41% at 1 MP and −0.02% at 2 MP.

**Status:** shipped (the widened kernel is built into the wheel and stays default-on).

### F157 — int8 Q·K in a real render <sub>(track H27)</sub>

**Question.** Behind an opt-in switch, how does the int8 Q·K kernel (F154) compare with the fp8 kernel inside a real render, in speed and in precision?

**Result.** Krea2 int8 fine-tune in fp16, 1 MP and 2 MP, 8 steps, 3 prompts × 3 seeds, all arms in one process. Step time int8/fp8 is 0.9970 at 1 MP and 0.9995 at 2 MP. A same-binary A/A twin moved 0.37 %, so this supports "not slower", not "faster". The kernel alone is 2.8 % slower at N=4118. The int8 path's prologue quantizes only K and V and skips a Q pass that the fp8 path's prologue runs, which pays the kernel cost back. Per call, against an fp64 reference on six attention calls captured from the renders, int8's RMS error is 0.77–0.90 of fp8's (geometric mean 0.82). In the final latents, int8 differs from fp8 about as much as fp8 differs from SDPA (ratio 0.998 at 1 MP, 0.970 at 2 MP), so the prediction that int8 would barely move the image was wrong. int8's renders are slightly closer to SDPA's than fp8's at both resolutions. The kernel served 4 992 of 4 992 attention calls in each arm.

**Status:** confirmed. Shipped as an opt-in switch, then made the default (F159).

### F158 — bf16 inputs <sub>(track H28)</sub>

**Question.** Can the kernel take bf16 inputs, so that bf16 models stop falling back to PR #368's path, without touching the fp16 code objects?

**Result.** One dtype-templated source per layout produces the bf16 kernels: Q is read raw, K and V are quantized to fp8 per token by the fused prologue, and the output is written in bf16. The fp16 objects are byte-unchanged. The bf16 kernels use exactly the fp16 register count (224, no spills), and their error is within 2.4 % of the fp16 kernel's on all 179 accuracy cells (worst ratio 1.024). End to end, Krea2 Turbo with bf16 compute (fp8-scaled weights) at 1 MP and 2 MP:

| | step time vs SDPA | latent error vs SDPA | image PSNR vs SDPA |
|---|---|---|---|
| SageAttention 1.x | 0.963 / 0.908 | 0.59 / 0.57 | 15.0 / 15.0 dB |
| bf16 kernel | 0.931 / 0.858 | 0.20 / 0.36 | 23.0 / 18.7 dB |

The kernel served 4 992 of 4 992 calls. It was not made the default at the time, for two reasons. On the most extreme outlier set, 12 of 32 cells came out non-finite, which the pre-registered rule forbade. And one timing block was void because its A/A twin moved 5.4 %.

**Status:** confirmed. Shipped opt-in, then made the default (F159), once the outlier cells were shown to overflow exact fp32 attention as well.

### F159 — int8 Q·K and bf16 on by default <sub>(track H30)</sub>

**Question.** Can int8 Q·K become the default for fp16 and the bf16 kernel the default for bf16, with clean fallback and with the previous path one switch away?

**Result.** For int8, a call the int8 kernel cannot serve falls back to the fp8 kernel and then to PR #368's path, without raising; 13 of 13 fallback triggers behave exactly as before. `SAGEATTN_SK1_INT8=0` restores the fp8 path bit for bit (181 of 181 and 184 of 184 cells), and default calls are bit-identical to a direct int8 launch (12 of 12 cells). Speed against the fp8 default, one process, interleaved, `smooth_k` on:

| N | non-causal | causal |
|---|---|---|
| 8771 | 1.000 | 0.983 |
| 47520 | 1.017 | 1.010 |

The 1.7 % at N=47520 non-causal is real (A/A 0.05 %) and over the 1 % regression bar set in advance. It is recorded, not tuned away.

For bf16, the outlier rule was restated before the re-run as "no worse than exact fp32 attention": per cell, the kernel may not produce more non-finite values than exact fp32 attention on the same inputs, and must be finite wherever fp32 is. All 32 cells pass. Against PR #368's bf16 path with `smooth_k` on, the kernel takes 0.758 / 0.442 of its time at N=8771 non-causal / causal and 0.770 / 0.448 at N=47520; against the fp16 kernel it is 1.000–1.016. One check failed as written: the clock-drift probe's smallest size moved 3.0 % and 3.9 % in two timing blocks, against a 3 % bar. That probe size varies by 7 % between runs on its own, the ratios come from one interleaved process, and a later block in the original four-cell layout passed every check, that probe included (2.4 %). The default was turned on with the failure recorded as a deviation.

Memory pressure changes the baseline. When the timing process held nearly all 16 GB, PR #368's bf16 path slowed by 1.7–1.9× while the bf16 kernel's time did not move. Without that pressure, PR #368's bf16 path runs at the speed of its fp16 path. The ratios above are without it.

Regression after both switches: 179 of 179 accuracy cells within the 1.03 error-ratio bar (worst 1.024); 288 of 288 outlier cells finite with int8 on and off.

**Status:** shipped (v0.2.0).

### F160 - Serving the fused-QKV views that video models send <sub>(track H31)</sub>

**Question.** MiniMax-H3 hands attention q, k and v as views into one fused `qkv_proj` output, so their row stride is `3*H*D`. The envelope added in F153 accepted only two patterns (contiguous HND and physical NHD) and refused everything else, so H3's calls fell back to PR #368 -- silently, and even with `SAGEATTN_SK1_BF16=1`, because the refusal happened before any strict check.

**Result.** The pattern whitelist is replaced by the raw launch's own requirements, stated once in `sk1_loader.strided_view_reason` and used by both the pre-launch envelope and the loader's contract check, so the two can no longer disagree. The reasons are `rank`, `stride_last`, `stride_nonpos`, `stride_align`, `ptr_align`, `stride_overlap` and `stride_int32`; H23's catch-all `strided_pattern` is retired and no code path returns it. A census over the H23/H26 cell set found 88 cells unchanged, 3 newly accepted and 0 newly refused. The route check on H3's own layout (N=12555, H=56, D=128, bf16, strides `(7168, 128, 21504, 1)`) is served by `sk1_t4a1nb` for the strided call and `sk1_t4a1sb` for the contiguous one, and the two agree bit for bit (`max_abs_diff` 0.0, no non-finite values).

Against PR #368 at six production sizes, the full call is 6-13 % faster (0.87-0.94 of its time). In a real H3 w4a8 int4 render at 864x480 and 124 frames, the sampling phase runs at 0.950 (4 steps) and 0.847 (8 steps).

One limitation is recorded rather than fixed: the guard checks each stride against 2^31-1, but Triton computes the prologue's element offsets in int32, so a stride whose product with N overflows would wrap there even though every argument fits. Nothing in the tree reaches that today.

**Status:** shipped (v0.3.0).

### F161 - The production install was a build without the guard <sub>(track H32, H33)</sub>

**Question.** Does the faster-at-production claim hold for the copy ComfyUI actually imports?

**Result.** It did not. The installed package was `2.2.0+amd.gfx12.2`, whose loader has no `strided_view_reason` at all, so H3 was still taking the fallback and the claim was false for that build -- not merely unverified. Installing the wheel built from this tree fixed it, and the route check above was re-run against the installed copy rather than the working tree: PASS, strided served by `sk1_t4a1nb`, contiguous by `sk1_t4a1sb`, `max_abs_diff` 0.0, 0.9 s. A bench script run by path resolves `sageattention` to the installed package, while `python -c` run from the repository root shadows it with the working tree; the check is done from a neutral directory for that reason.

**Status:** confirmed (v0.3.0).

## 15. The prologue, other targets, and what did not move

Replacing the Triton quantization step with hand-written HIP, an independent review of it, a look at ROCm 10.1 and its compiler, a second head_dim 64 attempt, and RX 9060 XT builds.

### F162 — A HIP prologue instead of Triton <sub>(track H34)</sub>

**Question.** Every call quantizes K and V before the attention kernel, through 3–4 Triton launches with a JIT compiler behind them, 32-bit offsets and code specialised on whether integer arguments divide by 16. Can a hand-written HIP prologue replace it on every default path with the same output?

**Result.** One templated kernel (fp16 or bf16 input, int8 or fp8 K, explicit strides, 64-bit offsets) plus a mean kernel for `smooth_k`: 72 and 16 VGPR, no spills. Launches per call drop from 3–4 to 1–2. With `smooth_k` off, the quantized bytes and the served output are bit-identical to the Triton prologue on 1584 of 1584 cells (fp16 int8, fp16 fp8 and bf16; contiguous, strided and fused-QKV layouts). With `smooth_k` on, the key mean is summed in fp64: the served output differs from the Triton prologue's on 273 of 1584 cells, and the worst error ratio against exact attention is 1.0000046. The outlier sets (992 cells) produce no new non-finite value. In a fresh process with an empty Triton cache, nothing is compiled and the first call takes 158 ms instead of 1575 ms (fp16) and 7.6 ms instead of 476 ms (bf16). The full call takes 0.60–0.99 of the Triton prologue's time at N = 288 to 4 118, which is 0.58–0.80 of PR #368's, and 1.000–1.008 at production sizes. A served cell whose largest K/V offset is 52 million elements past 2^31 is finite and bit-identical to the same data made contiguous. H31's padded-head mismatches, which came from Triton's divisibility specialisation, disappear (3168 of 3168 bit-identical).

**Re-measured on the released wheel.** The short-call ratios above came from back-to-back calls, and those did not reproduce: two later runs of the same cells disagreed by far more than the effect. Timed one call at a time (synchronized), fp16, H=48, our time over PR #368's is 0.85 / 1.13 / 0.92 / 0.87 at N = 288 / 512 / 1024 / 4096, against 1.30 / 1.59 / 1.12 / 0.89 with the Triton prologue; bf16 is within 6 % of these. In ComfyUI's own environment the first call takes 0.48 s against 1.9 s (PR #368's path: 0.24 s); the 158 ms above was a different environment.

**Status:** shipped (default in v0.4.0; `SAGEATTN_SK1_PROLOGUE=triton` restores the Triton prologue).

### F163 — An independent review of the HIP prologue <sub>(track H34b)</sub>

**Question.** The prologue is launched raw through ctypes, so an addressing mistake would corrupt GPU memory instead of raising. Does an adversarial read find out-of-bounds access, inputs that reach the kernel unchecked, or numerical differences from Triton?

**Result.** No memory-safety defect: every offset that can pass 2^31 is computed in 64 bits, every store stays inside its buffer, and every input the kernel cannot address is refused before launch. For finite inputs with `smooth_k` off the arithmetic matches Triton's step for step. Three low-severity findings, all fixed and re-verified on the GPU: (1) a launch or allocation error inside the prologue escaped as an exception and sent the call to PR #368's path instead of the Triton prologue; it is now caught, and N < 1 is refused. (2) A floor parameter was applied to the V and fp8-K scales, where Triton hard-codes 1e-12; it now matches. (3) The `smooth_k` mean had been described as exact and correctly rounded, which an fp64 sum is not when large values cancel; the claim was withdrawn. It has no effect on the output, because a shift in the mean changes every score of a query by the same amount and softmax ignores it. The review also showed that HIP copies kernel arguments at launch, so a queue that kept them alive was unnecessary. The test data had been ordinary random values only; an extreme set (all-zero rows, values at and past 448, values past the fp16 and bf16 ranges, single huge outliers, NaN and ±Inf rows) is bit-identical between the two prologues on 1584 of 1584 cells.

**Status:** confirmed; the fixes are in v0.4.0.

### F164 — ROCm 10.1 and LLVM 24 <sub>(track H35, H35b)</sub>

**Question.** ROCm 10.1 (2026-10-05) brings PyTorch 2.14, HIP 7.16 and LLVM 24. Does it run on the test machine's WHQL driver, and does the newer compiler improve the kernels?

**Result.** On the WHQL driver (internal version 32.0.31041.1004) the GPU enumerates, and allocation, copies and synchronisation work, but every PyTorch 2.14 kernel fails with `hipErrorInvalidKernelFile`, and a failed launch is sticky for the process. This package's own code objects load and launch under HIP 7.16 when launched first. `HSA_OVERRIDE_GFX_VERSION` makes no difference. ROCm 10.1 pairs with a newer, optional driver, which was not installed. LLVM 24 rebuilds all nine code objects; under the current HIP 7.15 they load, run and are bit-identical in behaviour, with identical registers, spills, LDS and occupancy. The head_dim 64 kernel stays at 224 VGPR, so the compiler was not why it lost. No valid timing cell is slower than 1.0011, but the shortest cell (N = 288) could not be measured cleanly in three attempts, so the adoption rule is not met and the current objects stay.

**Status:** closed for now. PyTorch 2.14 support waits for a driver it runs on. The build now records the torch version it was built against, which a 2.14 wheel will need.

**Update (2026-10-29).** PyTorch 2.14 runs on newer drivers: a tester on Windows 10 with Adrenalin 26.8.1 (#3), and the test machine itself after Adrenalin 26.10.1 replaced the driver above. Only that older driver failed. On both, the PyTorch 2.14 wheel passes 97 of 97 tests, and on the test machine its output is bit-identical to the PyTorch 2.13 wheel on all 87 checked cells, including the head_dim 64 fallback rebuilt with LLVM 24. v0.4.0 ships a wheel for each.

**Correction (2026-12-07).** The driver was not the cause. That evening's probes failed with `hipErrorInvalidKernelFile` at 21:27, 21:38, 21:43 and 21:47, and every probe from 21:53 on passed (three at 21:53, one at 21:56), all on the WHQL driver above. In between, at 21:52, `amd-torch-device-gfx1201` and `amd-torch-device-gfx12-0` were installed. AMD's PyTorch wheels keep the per-GPU code in those separate packages, which the `torch[device-gfx1201]` extra pulls; the first install had asked only for `rocm[device-gfx1201]`. SimonSant hit the same error on PyTorch 2.15 with the device packages missing, and installing them fixed it (#4). If PyTorch fails this way, check that they are installed before changing the driver.

### F165 — head_dim 64 on the HIP prologue <sub>(track H36)</sub>

**Question.** The first head_dim 64 kernel (F156) lost mostly to about 0.2 ms of non-kernel work per call. With the HIP prologue removing most of that, does it beat PR #368?

**Result.** A head_dim 64 HIP prologue (bit-identical to Triton with `smooth_k` off, on random and extreme values) and a bf16 version of the head_dim 64 kernel (the same registers as fp16) were built and gated. Full call against PR #368 at six shapes taken from the model sources, our time divided by theirs: SDXL 1024² at its three self-attention levels (1,10,4096,64) 1.77, (1,20,1024,64) 2.54 and (1,5,16384,64) 1.33; LTX-2's audio self-attention (1,32,97,64) 5.26; LTX-Video (1,32,4992,64) 1.03; CogVideoX-2B (1,30,17550,64) 1.14. Slower at all six. The prologue was not the main loss; the kernel is.

**Status:** refuted (not promoted). head_dim 64 needs a kernel designed for it rather than a port of the head_dim 128 one.

### F166 — RX 9060 XT builds, opt in <sub>(track H37)</sub>

**Question.** The RX 9060 XT (gfx1200) shares RDNA4's instruction set with the RX 9070 (gfx1201). Can the kernels ship for it without a gfx1200 card to run them on?

**Result.** All eight objects the default paths use build for gfx1200 with the same compiler and flags. Their `.text` sections are byte-identical to the gfx1201 builds; only the target ID differs, and registers, LDS and kernel descriptors are identical. The gfx1200 builds are used only on a gfx1200 device and only with `SAGEATTN_SK1_GFX1200=1`, and the device always chooses its own builds. A test probe found two containment bugs before release, both fixed: setting the switch on a gfx1201 card made the loader pick the gfx1200 objects, which failed to load and then raised; and loaded objects were not dropped when the device changed. The gfx1201 results are unchanged (181/181, 184/184 and 1584/1584 bit-identical).

**Status:** shipped opt in (v0.4.0); waiting for someone with the card to run [GFX1200-TESTING.md](GFX1200-TESTING.md).

## 16. Measured against comfy-kitchen, and a clean-up

### F167 — comfy-kitchen's int8 attention is faster <sub>(v0.5)</sub>

**Question.** ComfyUI ships comfy-kitchen, whose `int8_attention` (`--use-ck-attention`, built on the PR #368 work) is what ComfyUI users on RDNA4 are told to use. How does it compare per call?

**Result.** Same tensors, one process, interleaved and rotated, A/A twin within 3 %; comfy-kitchen 0.2.40, torch 2.13, B=1, D=128, non-causal. comfy-kitchen's time over this package's: 0.92 / 0.91 / 0.90 / 0.90 at N = 4096 / 8771 / 16384 / 47520 in fp16 (H=48), 0.94 / 0.93 / 0.92 / 0.92 in bf16, and 0.92 on H3's fused-QKV views at N = 27280 and 61488 (bf16, H=56). It is 6–11 % faster everywhere measured; both are 1.9–2.5× faster than PyTorch SDPA. Its design differs in P·V: Q, K and V are signed int8, the attention weights unsigned int8, with a block-Hadamard rotation of Q and K and an fp32 softmax.

**Status:** open. The README says so and points ComfyUI users to it.

### F168 — Full-kernel accuracy on real captures <sub>(v0.5)</sub>

**Question.** F154 compared quantization schemes for Q·K in isolation. What is the full call's error, P·V included, on real activations?

**Result.** Relative RMS error against fp64 SDPA on the 18 captures of F058/F154 (Krea2 blocks 0 and 26 at three timesteps, Krea2 and Klein at 1056 tokens, eight Krea2 blocks at 8771). On ordinary layers this package's error is above PR #368's path: median 0.0113 vs 0.0074 in fp16 and 0.0157 vs 0.0077 in bf16 over the eight 8771 blocks. On Krea2's first block, where a few keys are extreme, PR #368's per-block K scale breaks down (fp16: 0.025–0.175 against this package's 0.022–0.029). comfy-kitchen is lowest on 16 of 18 captures in fp16 (median 0.41× this package's error) and 15 of 18 in bf16 (0.35×). In bf16, Krea2's first block is dominated by rounding the inputs to bf16 (SDPA itself is at 0.20–0.44 there) and says nothing about the kernels. Synthetic N(0,1) data agrees: 0.038 (this package) vs 0.015 (comfy-kitchen) in fp16. The per-token int8 Q·K of F154 is still the better Q·K scheme; the fp8 e4m3 attention weights and V in P·V (3 mantissa bits) dominate the full kernel's error, so the README's earlier "no bad regime, more precise than PR #368 on all ten" overstated the full kernel and was corrected.

**Status:** an 8-bit integer P·V is the next lever (research track H38).

### F169 — The first call imported Triton <sub>(v0.5)</sub>

**Question.** In ComfyUI's environment v0.4.0's first call took 0.48 s against 0.17 s in a plain environment. Why?

**Result.** The default path imported the Triton prologue module for one integer helper, and importing Triton runs its AMD backend's `rocm-sdk` subprocess, which costs about 0.3 s where `rocm-sdk` is on PATH, as in ComfyUI. Moving the Triton imports into the fallback branches that use them: the first call in ComfyUI's environment drops to 0.076–0.079 s (3 fresh processes; v0.4.0: 0.46–0.48 s), Triton is not imported at all, and outputs are bit-identical (87 of 87 cells).

**Status:** shipped (v0.5.0).

### F170 — Kernel names and dead code <sub>(v0.5)</sub>

**Question.** The shipped objects carried research labels (`sk1_t4a1s`, `t6in`, `h34`) and three objects nothing could route to. Can they be renamed and removed without changing what runs?

**Result.** Seven objects renamed after what they do (`attn_int8qk_f16`, `attn_fp8qk_bf16_strided`, `kv_prologue`, ...; the table is in [BUILD.md](BUILD.md)), the gfx1200 suffix made uniform (`.gfx1200.hsaco`), and `sk1_t4a1`, `sk1_d64` and the never-shipped `sk1_d64b` removed with their loaders after tracing that no switch could reach them. All 14 rebuilt objects have byte-identical `.text`, VGPR, SGPR, LDS and scratch. On gfx1201 with torch 2.13: 97 of 97 tests and 87 of 87 output cells bit-identical to v0.4.0.

**Status:** shipped (v0.5.0).

### F171 — Handing calls to comfy-kitchen, opt in <sub>(v0.6)</sub>

**Question.** Given F167 and F168, should `sageattn` itself be able to serve calls with comfy-kitchen's `int8_attention`, and for which calls?

**Result.** `SAGEATTN_CK=1` routes a call to comfy-kitchen when it is installed, the call is non-causal, head_dim is 128, no LSE is requested and no `sk1_backend=` is passed; its output then equals comfy-kitchen's bit for bit in both layouts. head_dim 64 stays on PR #368's path because there comfy-kitchen is more accurate but slower: its time over PR #368's is 1.10 / 1.55 / 1.02 at (H, N) = (10, 4096), (20, 1024), (10, 16384) in fp16, against relative RMS error 0.014 vs 0.037. comfy-kitchen has no causal mode. With the switch unset all 87 output cells are bit-identical to v0.4.0, and a missing comfy-kitchen gives a warning and the normal paths.

**Status:** removed before v0.6.0. Once the int8 P·V kernels were faster than comfy-kitchen (F174), the switch only duplicated ComfyUI's own `--use-ck-attention`.

### F172 — An 8-bit integer P·V, after comfy-kitchen <sub>(track H38; research)</sub>

**Question.** F168 traced this package's error to fp8 P·V. comfy-kitchen's gfx1201 code object (0.2.40, disassembled) shows how it avoids that: unsigned int8 attention weights referenced to each tile's own row max, int8 V with one scale per channel, P·V on `v_wmma_i32_16x16x16_iu8` with the output transposed, an accumulator seeded with 1.5·2^23 so the int32 result can be used as fp32 without a conversion, an integer row max (one K scale per 16 keys) and a lazy output rescale: about 4 vector ops per score element against this kernel's 8, and 182 VGPRs against 223. Can the int8 kernel adopt the P·V part?

**Result.** A prototype with those P·V changes on the int8 Q·K kernel (`h38ts`; V quantized in torch, kernel time only) is 0.947 / 0.962 / 0.960 of the shipped kernel's time at N = 4096 / 8771 / 16384 (H=48, fp16, A/A within 0.5 %), and its error against fp64 is 0.31–0.72× the shipped kernel's on every real capture, in line with comfy-kitchen, but a few tokens with V 40× larger make one-scale-per-channel int8 V 2.4× worse than per-token fp8 V (comfy-kitchen has the same weakness). `h38tw2` fixes that by multiplying the per-channel V scale with one scalar per 64-key block, which folds into each tile's rescale so the 1.5·2^23 seed survives: 0 spills, 0.949 / 0.966 / 0.963 of the shipped kernel's time, and an error of 0.17–0.81× the shipped kernel's on all ten gate cases, the V-outlier case included (0.031 vs 0.038), lower than comfy-kitchen's on seven of them. Its HIP prologue (per-channel V statistics in a split-over-N pass, then the per-block V quantization; the V bytes are bit-identical to a torch reference) costs more than the shipped one, 0.70 / 1.28 / 2.32 ms against 0.58 / 1.06 / 1.68 ms, because V is read twice. End to end the full call is 1.007 / 0.987 / 0.977 of the shipped one at N = 4096 / 8771 / 16384 with 0.17–0.81× its error; comfy-kitchen's full call is 0.89–0.90, mostly because its prologue does less (a sampled key shift instead of a full K-mean pass). Two lessons on the way: `v_cvt_pk_u8_f32` already rounds to nearest, and a fixed 1/255 scale under the running max starves diffuse rows, so the tile-local reference matters.

**Status:** research, passing its pre-registered bar on kernel time and accuracy, at parity to 2 % faster end to end. Next: a cheaper prologue, combining it with F173, then the causal kernel (12 spills), bf16 and the strided variant.

### F173 — One K scale per 16 keys, and a Hadamard rotation <sub>(track H39; research)</sub>

**Question.** comfy-kitchen's integer row max needs one K scale per 16 keys. What does that buy on its own, and what does it cost in accuracy?

**Result.** On the shipped int8 kernel (only Q·K changed, 219 VGPRs, no spills) it is 0.957–0.962 of the kernel's time at N = 4096–16384 (A/A within 0.3 %), but group scales cost accuracy on Krea2's first block (1.032× the shipped error). A 128-point Hadamard rotation of Q and K, applied after K's mean is subtracted (before it, block 0 breaks for every variant), brings every case back inside 1.01× and makes the 8771 blocks 1.6–4.2 % more accurate; fp16 input with fp32 accumulation is enough. Done as separate passes it costs more than it saves (full call 1.003–1.116× the shipped one). Fused, it pays: the rotation of each K row moves into the HIP prologue's K pass (after the mean, then a 16-row group max and int8; 103 VGPRs, no spills) and the rotation of Q into the kernel, on the Q fragments before their int8 quantization (220 VGPRs, no spills, +0.1–0.6 % kernel time). The fused full call is 0.975 / 0.963 of the shipped one at N = 8771 / 16384 (two runs within 0.2 %), inside the noise at 4096, and within 1.009× the shipped error on every case, lower on all four real 8771 captures.

**Status:** research, passing for contiguous HND fp16. The rotation ships per head in v0.6 (F182).

### F174 — Parity with comfy-kitchen, and the int8 P·V kernels as the default <sub>(tracks H40/H41; v0.6)</sub>

**Question.** F172's int8 P·V kernel is more accurate than PR #368 but ~10 % slower than comfy-kitchen end to end. Where is the gap, and can it be closed without giving up the per-token K that keeps Krea2's first block accurate?

**Result.** comfy-kitchen exposes its quantize and attend passes separately, and timed on the same tensors its quantize pass costs what this package's prologue costs (0.54 / 1.07 / 2.18 ms against 0.55 / 1.07 / 1.89 ms at N = 4096 / 8771 / 16384); the whole gap was the attention kernel, 7–9 %. Its v0.2.40 source (Apache-2.0), built with this toolchain and launched on its own tensors, reproduces its output bit for bit and shows what matters. Removing its two `sched_barrier` lines costs it 10–17 % and raises it from 183 to 230 VGPRs. Matching its occupancy (single LDS buffer, 8 waves per SIMD) gains nothing without those fences, and neither do fewer instructions, `-ffast-math` or its load order. Four changes close the gap:

* **Lazy rescale:** each tile's P stays referenced to its own row max (full u8 range), and the tile is folded in with `fma(pv, exp2(ref - R) · f_j, o)` in a frame R that moves only when a tile's reference exceeds it, then 8 (×256) past it. The 64-wide rescale of O almost never runs.
* **ck's kernel shape:** one LDS buffer, `waves_per_eu(8, 8)`, the two scheduling fences, and an interior/boundary split so interior tiles carry no mask code.
* **One K scale per 16 keys on most heads:** an integer-exact row max and the scale folded into the exp argument. Applied everywhere, this costs Krea2 block 0 dearly (0.27 against PR #368's 0.17 at t0.9). So the prologue chooses per 64-key tile: a group scale where every key keeps at least a quarter of its group's max (≤ 2 bits lost), per-token scales otherwise, and flags each head whose tiles all qualified. Calm layers qualify on 44–48 of 48 heads, block 0 on 28. Two objects run on the same prologue output: one serves the flagged heads with group scales, the other the rest with per-token scales. A single object with both loops is 2 % slower (shared register allocation).
* **A seeded Q·K:** on the group path the Q·K accumulator starts at the bits of 1.5·2^23, as comfy-kitchen does for P·V, so a score read as fp32 is exactly 1.5·2^23 + s and the int→fp32 convert per score goes. This is not in comfy-kitchen.

Built with ROCm 10.1's clang 24 (comfy-kitchen's own source loses 2 % with ROCm 10.0's clang 23, this kernel ~1.5 %). Through `sageattn`, fp16, B=1 H=48, against comfy-kitchen's full call: HND 1.020 / 1.002 / 0.997, NHD 1.021 / 0.958 / 0.964 at N = 4096 / 8771 / 16384, where for NHD comfy-kitchen is charged the transpose copy ComfyUI makes of its HND output (A/A within 0.4 %). Causal, against v0.5: 0.90 of the time with 2.0–2.8× lower error. Error against fp64 on the 18 real captures, fp16: median 0.0072 against PR #368's 0.0126, comfy-kitchen's 0.0049 and v0.5's 0.0139; lower than PR #368's on 18/18 (worst ratio 0.70); on the eight Krea2 8771 blocks 0.0041 against comfy-kitchen's 0.0040; on block 0 0.0084 / 0.0085 / 0.0145 against comfy-kitchen's 0.026 / 0.0097 / 0.051. bf16 (int8 Q·K now): 17/18 below PR #368; the remaining capture is one where exact bf16 attention itself scores 0.392 against PR #368's 0.250 (bf16 input rounding), and this kernel scores 0.392.

After these measurements the K/V statistics became one launch: V is read in full (its max sets the scale) and the K mean comes from every max(1, N // 1024)-th row. Sampling V as well broke the V-outlier case (0.031 to 0.15), so V stays whole. Error on the 18 captures is unchanged (fp16 median 0.0072, 18/18 below PR #368, worst ratio 0.70). comfy-kitchen's full-call time over this package's, A/A within 0.7 %: fp16 HND 1.013 / 1.020 / 1.020, bf16 HND 1.010 / 1.013 / 1.018, fp16 NHD 1.005 / 1.055 / 1.044 at N = 4096 / 8771 / 16384; MiniMax-H3's fused views (bf16, H=56) 1.042 / 1.042 / 1.034 at N = 27280 / 31248 / 61488.

**Status:** v0.6.0, the default for fp16 and bf16 head_dim 128 calls with N ≥ 129 and a positive scale (`SAGEATTN_SK1_I8PV=0` turns it off). Not served: head_dim 64, N < 129, `sm_scale <= 0` (the previous objects take those).

### F175 — Per-token fp8 for the full-precision layers of fp8_scaled checkpoints <sub>(track B; v0.6)</sub>

**Question.** fp8_scaled checkpoints mark some layers `full_precision_matrix_mult`: 96 in Krea2 Turbo (`attn.gate`, `attn.wo` and `mlp.down` in its 28 blocks and 4 text-fusion blocks). ComfyUI runs those as dequantize + fp16 GEMM, the rest as per-tensor fp8. Can they run in fp8 with one activation scale per token, faster, with no more error than the checkpoint's other fp8 layers?

**Result.** hipBLASLt's fp8 GEMM (legacy `torch._scaled_mm`; the rowwise form is CUDA-only in torch 2.13) is fast on these shapes with two exceptions: K = 16384 (`mlp.down`) runs at 110 TFLOPS against 214 for each contiguous K half, and an operand whose leading dimension exceeds its width runs ~1.6× slower. TunableOp finds a 199 TFLOPS kernel but keys on the exact M. So `fp8_linear.linear` does three things: one HIP pass quantizes each row of x to e4m3 against its absolute maximum, writing each K half as its own contiguous block when K ≥ 12288; `_scaled_mm` runs with `scale_a = 1/448`, so it writes y / row max, which stays inside fp16 range (written as y · 448 / row max it overflows on rows whose output exceeds 146× their input's max); one HIP pass sums the halves, applies the row scales and adds the bias. At M = 8776, against dequantize + fp16 GEMM: 0.64× (6144 → 6144), 0.61× (16384 → 6144), and 0.68× at M = 4099 (6144 → 1536), fp16 and bf16.

Error against the fp32 product on the inputs captured from a Krea2 render (blocks 0, 7, 14, 21, 27, three sampler calls, median): `attn.gate` 0.0106, `attn.wo` 0.0210, `mlp.down` 0.0206, the same as the checkpoint's own fp8 layers (`attn.wq` 0.0106, `mlp.up` 0.0178) and, to four digits, as a torch implementation of the same scheme; dequantize + fp16 is 0.0002–0.0003. After one sampling step the latent differs from the fp16 path's by 0.092, the same as swapping sage for SDPA (0.088); per-tensor fp8 on these layers gives 0.211. After 8 steps every change lands at 0.4–0.5 (per-token 0.49, SDPA 0.46, and two repeat runs of the unchanged baseline that took a different path at 0.41 and 0.47), so 8-step latents measure trajectory divergence, not precision. The hardware e4m3 conversion (`v_cvt_pk_fp8_f32`) rounds about 1 in 15000 values that sit a hair from a rounding tie the other way from torch's conversion; both are equally close.

End to end (Krea2 Turbo fp8_scaled, 1672×1256, 8 steps, v0.6 attention, the layers routed by a patch node; 768 calls served per render, none refused): 2.38 / 2.36 s per step without, 2.12 / 2.12 with; a later interleaved pair gave 2.43 / 2.47 against 2.14 / 2.12.

ComfyUI also keeps every fp8 layer of a text encoder at full precision, on purpose. One Krea2 text encode (Qwen3-VL-4B fp8_scaled, the model already on the GPU) takes 0.20 s against 15.8 s of sampling for 8 steps at 1672×1256, 1.2 % of a generation, so per-token fp8 is not offered there. Wall-clock encode times inside a ComfyUI session are dominated by moving the text encoder and the diffusion model in and out of VRAM, which per-token fp8 would not change.

TunableOp on the node's fp8 GEMM (legacy `_scaled_mm`), at most 10 timed iterations per candidate: tuning one shape at one M takes 2–147 s at Krea2's K × N = 6144 × 6144 and 6144 × 18432, an M one higher tunes again (56 and 147 s), and the tuned kernels take 0.956–1.010 of hipBLASLt's default time. With several GEMM shapes per resolution that is minutes of tuning for at most a few percent of GEMM time, so the README has no TunableOp recipe.

Testing before release found three defects, each fixed with a test: the rescale pass put the rows on the grid's y axis, which stops at 65535, so from 65536 tokens (video models) the remaining rows were left unscaled (relative error 0.71 at 70000 rows, no error raised); a NaN in x came out as finite values, because `fminf` / `fmaxf` clamped it to −448; and an input that needs a gradient came back detached. Rows are now on x, the clamp keeps NaN, and calls autograd has to see through return `None`. The code object is also loaded per device rather than per architecture. The Krea2 latent is bit-identical before and after.

**Status:** v0.6, `sageattention.fp8_linear` (object `fp8_rowquant`). A library function: `sageattn` does not call it.

### F176 — Stock ComfyUI turns `smooth_k` off; v0.6 smooths K anyway <sub>(v0.6)</sub>

**Question.** ComfyUI's `attention_sage` calls `sageattn(..., smooth_k=False)`. What does that cost on real activations, and what does smoothing cost in time?

**Result.** On the 18 captures in fp16 the median error with smoothing off is 0.0086 against 0.0072 with it on, but the layers with extreme keys break: Krea2 block 0 at 0.195 / 0.349 / 0.360 against 0.0084 / 0.0085 / 0.0145 (up to 41× worse), and its 1056-token capture at 0.259 against 0.0117. PR #368's path with smoothing off is as bad there (0.217 / 0.366 / 0.370 and 0.253); comfy-kitchen, which subtracts a key mean itself, scores 0.026 / 0.0097 / 0.051. In bf16 the median moves from 0.0100 to 0.0103. Smoothing costs 1.0 / 0.6 / 0.1 % of the call at N = 4096 / 8771 / 16384, now that the K mean comes from sampled rows (F174).

Subtracting the per-head key mean is exact: it moves every score of a row by the same constant, which softmax ignores. So `sageattn` on gfx12 now always smooths K, on every path including PR #368's; `smooth_k=False` is accepted and gives the same bits as `True`, and K is not modified in place.

**Status:** v0.6.0.

### F177 — One launch per call, and the K scale path chosen per tile <sub>(v0.6)</sub>

**Question.** F174's kernels picked the K scale per head and launched two objects, one for group-scale heads and one for per-token heads. On Krea2's real calls, where some layers have half their heads on per-token scales, comfy-kitchen was still 3–6 % faster per call. Where does that go?

**Result.** Two launches that split the heads cost about 6 % in tails: each launch ends with a partly idle GPU. Two streams did not overlap them. Now the prologue writes one call flag (in head 0's statistics row, set when every tile of every head took group scales), and one launch serves the call: the group object for all-group calls, a mixed object otherwise. The mixed object picks the path per 64-key tile from the tile flags the prologue already wrote. A plain branch between the two paths spilled 34–70 registers. What fits is a shared register set: the per-token path writes its scaled fp32 scores into the registers the seeded group path uses, so the exponent step is one code path, `exp2(fma(bits, a, c))`, with a and c chosen per tile (182 VGPR, no spills). The group objects are byte-identical to F174's.

comfy-kitchen's time over this package's on real Krea2 calls (8 771 tokens, fp16): a call with 24 of 48 heads on per-token scales 0.939 → 1.002, block 15 (4 such heads) 0.970 → 1.014, all-group blocks 1.012–1.020 (unchanged). Error on the 18 captures is unchanged (fp16 median 0.0072, 18/18 below PR #368).

Not adopted: the seeded group path for per-token tiles as well, with −1.5·2²³ times each key's scale stored in LDS (1–2 % slower); a looser group threshold, a quarter of the group max down to an eighth (0.6 % faster, Krea2 block 0 error 3× higher).

Knockouts of the group kernel at (1, 48, 8462, 128): without the Q·K WMMAs it takes 28 % less time, without the P·V WMMAs 25 %, without the exponentials 9 %, without staging 5 %. Per tile and wave that is 64 WMMAs (about 512 cycles) plus about 260 VALU and transcendental instructions, about 900 cycles, which matches the measured time: the kernel is issue-bound, because WMMA and VALU share the issue port on RDNA4. A sweep of scheduling fences and occupancy found nothing faster (dropping one fence +0.1–0.5 %, fences per block +2.2 %, 6 waves per SIMD +2.7 %, 4 waves +10.5 %). Further speed would have to come from fewer instructions per tile, which means coarser quantization.

**Status:** v0.6.0.

### F178 — CPU cost per call, and the first call in a render <sub>(v0.6)</sub>

**Question.** Short calls of a few hundred tokens were 1–17 % slower than comfy-kitchen's back to back, and in a ComfyUI render the first long call took ~93 ms against comfy-kitchen's 20–27 ms. Both are outside the kernel.

**Result.** Each launch packed its arguments by building ctypes pointer arrays and looked up the stream twice. With the argument addresses taken once and one stream lookup per call, the CPU cost of a call drops from about 100 to 72 µs, and comfy-kitchen's time over this package's on the real 288–1 056-token captures goes from 0.83–0.99 to 1.07–1.17.

The first call in a render loads the code objects, and each load resolved the ROCm runtime's folder by enumerating every module loaded in the process: about 40 ms in ComfyUI, which loads hundreds. The folder is now looked up once, from the runtime module torch has already loaded (`GetModuleHandleW`), and the check that it is the same runtime as torch's runs only when read. The first long call in a Krea2 render drops from 93 to 4–6 ms; a first call in a fresh process spends 99 ms of CPU (was 265), most of it in torch's own first-use kernels.

In a full render (Krea2 Turbo fp8_scaled, 1672×1256, 8 steps, with the fp8 node, two renders each, interleaved) this package's attention and comfy-kitchen's take the same time per step: 2.03 / 2.03 s against 2.03 / 2.02 s.

**Status:** v0.6.0.

### F179 — The Fastpath node's fp8 GEMM against comfy-kitchen's own <sub>(v0.6)</sub>

**Question.** The ComfyUI node in `comfyui/` was written when comfy-kitchen turned its fp8 matmul off on HIP. From 0.2.25 comfy-kitchen has its own HIP fp8 kernel. The node replaces it with hipBLASLt (legacy `torch._scaled_mm`). Is that still faster?

**Result.** Called as comfy-kitchen's fp8 linear calls it (x contiguous, the weight as a transposed view, bf16 out), comfy-kitchen 0.2.41, interleaved: at M = 8462 the hipBLASLt time over comfy-kitchen's is 0.79 / 0.79 / 0.76 for K × N = 6144 × 6144, 6144 × 18432 and 6144 × 16384 (~228 against ~180 TFLOPS); at M = 4096 0.79–0.91 for K from 3072 to 14336, and at M = 512 0.78–0.97. The exception is K = 16384: 1.12–1.82× slower (100–116 TFLOPS, the shape F175 splits in two), and K = 24576 is 1.07× slower, while K = 20480 is 0.89×. The two agree to 3·10⁻⁵ relative. The node now sends calls with K ≥ 16384 to comfy-kitchen's kernel and the rest to hipBLASLt. Splitting those calls into two contiguous K halves through hipBLASLt instead, as F175 does, with the copies of the halves counted, takes 0.97–2.07× comfy-kitchen's time across M = 512–8462 (fp32 halves summed: 1.05–2.07×), so the split is not used there. Krea2 Turbo's only K = 16384 layers are its full-precision `mlp.down`, which the node routes to `fp8_linear` (F175) anyway; the split matters for checkpoints that quantize those layers, or with `COMFYUI_FP8_UNIFORM_QUANT=1`.

**Status:** v0.6.0, `comfyui/ComfyUI-ROCm-FP8-Fastpath`.

### F181 — Skipping tiles that barely contribute <sub>(research)</sub>

**Question.** If a kernel skipped the 64-key tiles whose scores are far below every row's max in a 128-query block, how much work would it save on real activations, and at what error?

**Result.** Measured with exact scores on the 18 captures, so this is the best case: a kernel would have to predict these tiles before computing Q·K. A tile counts as skippable when every row of the block has its largest weight in that tile below 2^-k of its row's largest. Over all captures 10.2 % of (block, tile) pairs are skippable at k = 8, 3.0 % at k = 12 and 0.9 % at k = 16. On Krea2's 8771-token blocks k = 8 skips 2–25 % (median about 9 %) but adds a relative error of 0.4–3.4·10⁻³, the size of the kernel's whole error (0.0041 median); k = 12 adds 1·10⁻⁵–1.4·10⁻⁴ but skips 0.3–9.7 % (median about 2.5 %). Flux2-Klein's 1056-token captures have no skippable tile at any k.

**Status:** refuted for these models: the share that can be skipped without adding error is a few percent at best, before the cost of predicting it.

### F180 — Fewer queries than keys: Qwen Image 2.1's cached prefix <sub>(v0.6)</sub>

**Question.** Qwen Image 2.1 caches the text prefix's K and V and attends the image tokens over [prefix, image], so its calls have more keys than queries, and every one fell back to PR #368's path (`reason="seq_len"`). Can the int8 P·V kernels take them?

**Result.** The kernels took one length for both; they now take the query length for Q rows and the output, and the key length for key tiles, the boundary mask and the prologue (one more kernel argument, the same VGPR count, no spills). Non-causal calls may have any query length from 1 against at least 129 keys; a causal call with unequal lengths is still refused, and the older objects still refuse unequal lengths. Equal-length outputs are bit-identical to before on all 126 checked cells (18 captures and random shapes, fp16 and bf16, HND and NHD, causal), and comfy-kitchen's time over this package's on equal lengths is unchanged (fp16 HND 1.024 / 1.020 / 1.020). On Qwen-shaped calls (NHD, H = 24, 4096 or 8192 queries over 300–1200 more keys) this package takes 0.63–0.69 of PR #368's time, with relative error 0.015 against PR #368's 0.039. In a Qwen Image 2.1 render (int8 checkpoint, 1024 × 1024, 8 steps), all 64 prefix calls of a 2-step run are served, and the sampler goes from 1.85 / 1.86 to 2.10 / 2.11 it/s, 12 % less time per step.

**Status:** v0.6.0.

### F182 — A Hadamard rotation of Q and K, chosen per head <sub>(v0.6)</sub>

**Question.** With exact K the int8 P·V kernels' error on the 18 captures drops by 28–52 %, so K's int8 rounding is most of what is left. F173's 128-point Hadamard rotation spreads K's channel outliers before int8, but in a model of the current kernels (fp64, matching their median error) rotating every head takes Krea2's first block from 0.0145 to 0.0319 at t0.9. Which heads does it hurt, and can the prologue tell them apart?

**Result.** The heads it hurts have one dominant K channel (its maximum at least 24× the median channel's), and Q is large in the same channel, so the score is mostly that one product; rotated, it is spread over all 128 dimensions and rounded with the rest. The prologue now rotates a head when K's largest channel range is under 16× the median one, measured on the rows it already samples for the K mean. That classifies the 832 heads of the captures exactly as the full maximum does (rotated heads at most 13.7×, the others at least 17.8×). The statistics launch writes the head's flag next to the call flag. The quantize launch rotates k − kmean of flagged heads before it sets its scales, and the attention kernels rotate Q of those heads before int8, in registers plus one exchange with the lane 16 away. 752 of the 832 heads are rotated: all except 20 of the 48 in each of the four Krea2 block 0 captures. Rotated K also takes group scales more often: six captures that were mixed calls become all-group calls.

Error against fp64 on the 18 captures, fp16: median 0.0072 → 0.0043 (comfy-kitchen 0.0049, PR #368 0.0126), lower than before on all 18 (0.54–0.96× the previous error), Krea2 block 0 0.0071 / 0.0073 / 0.0138 (was 0.0084 / 0.0085 / 0.0145). bf16: median 0.0100 → 0.0078 (comfy-kitchen 0.0081), lower on 16 of 18; the other two are block 0 captures where bf16 rounding of the inputs puts every method at 0.20–0.45, and they move by 0.1 % or less. On synthetic K, a head with one channel 8× the others goes from 0.062 to 0.023; at 60× it is not rotated and keeps its 0.32.

The rotation costs nothing in the prologue, but the kernels with it were 3–4 % slower per key tile, with the same instruction count in the KV loop. The same source without the rotation call compiles to the old loop exactly; with it, clang schedules and allocates the loop differently. Scheduler switches, an LDS-free lane exchange, a select instead of a branch, and an out-of-line rotation (1–2 %) did not recover it. The kernel's two equivalent forms of the K/V staging and the epilogue recovered most of it: the fused staging in every object, the hoisted-load epilogue in the contiguous objects and the guarded one in the strided objects. With those, the call costs 1–2 % more than before on all-group calls (most at 4096 tokens), and mixed calls 0–0.4 %. comfy-kitchen's time over this package's, A/A within 0.3 %: fp16 HND 1.001 / 1.011 / 1.013, bf16 HND 1.002 / 1.005 / 1.008 at N = 4096 / 8771 / 16384 (before: 1.023 / 1.019 / 1.020 and 1.014 / 1.015 / 1.018); fp16 NHD 0.992 / 1.048 / 1.041 (1.015 / 1.058 / 1.045); MiniMax-H3's fused views 1.033 / 1.031 / 1.025 (1.042 / 1.041 / 1.033); Krea2's real 8771-token calls, median 1.006 in fp16 (0.998–1.008) and 1.000 in bf16 (0.997–1.005); through ComfyUI's attention functions on Krea2's shapes 1.024 / 1.025.

**Status:** v0.6.0.

### F183 — Which attention calls still bypass the kernels <sub>(research)</sub>

**Question.** ComfyUI sends masked attention calls to PyTorch before `sageattn` sees them, and `sageattn` refuses some shapes. In the models this package targets, how much attention time is left outside its kernels, and would mask support be worth adding?

**Result.** Counted in 2-step runs of Krea2 Turbo (1672 × 1256) and Qwen Image 2.1 (1024 × 1024), each class of call timed on tensors of its logged shape and multiplied by its count. Neither model has a refused call. Krea2's 56 diffusion-model calls and 8 short text calls are served; the only calls outside are the text encoder's 36 masked calls (201 tokens, 32 query heads over 8 key heads, float mask), 2.4 % of attention time in 2 steps and about 0.6 % in an 8-step render. Qwen Image 2.1's 64 image calls are served (F180); outside are the text encoder's 72 masked calls (184 and 23 tokens) and 32 causal calls over the 170-token text prefix, which run once per generation: 13.3 % of attention time in 2 steps, about 3.7 % in 8, almost all of it text-encoder calls with grouped heads and float masks. Flux2 Klein's int8 checkpoint does not load in the ComfyUI version tested, so it was not counted.

**Status:** research; nothing ships. Mask support would need key padding and grouped heads to reach those calls, for under 5 % of attention time in either model.

### F184 — Coarser V scales <sub>(research)</sub>

**Question.** The int8 P·V kernels scale V per channel and per 64-key tile (`f_j`, F174). With per-channel scales only, the per-tile factor goes. How much faster would that be?

**Result.** The tile factor costs one uniform load and one multiply per 64-key tile, against about 500 instructions per tile in the KV loop. A knockout that drops it (timing only; its output is wrong) changes the call time by −0.3 % in fp16 and +0.3–0.6 % in bf16 at 8771 and 16384 tokens, which is code-generation noise. Per-channel-only scales would also lose V precision in tiles with small values.

**Status:** refuted; the bar was 2 % faster.

### F185 — head_dim 64, and calls too short for any int8 path <sub>(v0.6)</sub>

**Question.** head_dim 64 calls (SDXL, SD3, video models) still run PR #368's path. Would an int8 P·V kernel at head_dim 64 be worth building, and how do these calls compare with PyTorch's SDPA?

**Result.** comfy-kitchen's `int8_attention` follows the design of this package's int8 P·V kernels, so its head_dim 64 path shows what such a kernel could do. On synthetic calls shaped like SDXL (10 heads at 4096 tokens, 20 at 1024), SD3 (24 at 4096) and video models (32 at 16384) it takes 0.73–0.97 of PR #368's time up to 4096 tokens but 0.997–1.014 at 16384, with 2.6× lower error (0.014 against 0.038). A kernel of that design would not be faster than PR #368 at every shape, so none was built.

SDPA, though, is faster than every int8 path on short calls. Timed by wall clock with the whole device synchronized, head_dim 64 SDPA takes 0.19–0.79 of PR #368's time on cross-attention to 77 text tokens and on self-attention up to about 1000 tokens, and head_dim 128 SDPA takes 0.34–0.79 of this package's int8 kernels up to 512 tokens at 48 heads. For both head dims the int8 paths catch up at about 2.7·10⁹ for B·H·Nq·Nk·D. So on gfx12 a call below 2³¹, without `return_lse`, now runs SDPA. Against the previous routing, on NHD calls as ComfyUI passes them: SDXL's cross-attention takes 0.48–0.64 of the time when the GPU is the bottleneck (0.33–0.48 back to back), an SD3-like joint text call 0.62–0.81, head_dim 64 self-attention at 1024 tokens 0.78–0.81, head_dim 128 at 130 / 512 tokens 0.38–0.40 / 0.76–0.79, and Krea2's text-fusion calls 0.11–0.37. Relative error falls from 0.013–0.047 to 0.0002–0.0022 (the bf16 output's own rounding). Calls above the bar are unchanged. `SAGEATTN_SDPA_SHORT=0` keeps them on the int8 paths.

**Status:** v0.6.0. No head_dim 64 int8 kernel.

## 17. A robustness pass (v0.7)

Accuracy, robustness and speed suggestions for every kernel and module, each checked by measurement before
anything changed. The entries below are the ones that needed one.

### F186 — Non-finite input came out finite <sub>(v0.7)</sub>

**Question.** `fmaxf` returns the non-NaN operand, and every amax and scale floor used it. Does a NaN or Inf in Q, K or V reach the output as it does under SDPA?

**Result.** One bad element in head 0 of a (1, 8, 1024, 128) call, on v0.6.1. SDPA gives a NaN query row for Q, a NaN head for K and a NaN channel for V. A NaN in Q or K came out finite on every path (int8 P·V, both fallbacks, the Triton prologue, PR #368's extension); a NaN in V was finite on the fallbacks; an Inf in K was finite on the int8 P·V path. The fix takes the amax as an integer max of |x|'s bits, where a NaN sorts above +inf and finite values keep their order, so finite results are unchanged. The int8 P·V kernel turns P into bytes and sums the bytes for the row sum, so a NaN cannot pass through softmax: a non-finite Q row starts its row sum as NaN, and a non-finite key sets its head's per-channel V scales, which multiply every output element, to NaN. Holding `c_q` live into the epilogue instead spilled one VGPR in the fp16 mixed object. On the 18 captures and three random shapes the int8 P·V and native outputs keep their v0.6.1 bits (630 outputs across five paths before F187), and kernel time on Krea2's 8771-token calls is 0.994–1.000× v0.6.1's (A/A twin 1.000).

**Status:** shipped in v0.7.0. The Triton fallback prologue (K, V) and PR #368's extension (Q, K) still hide a NaN.

### F187 — The fallback's fp8 P fold and small V <sub>(v0.7)</sub>

**Question.** The fallback objects fold `p * amax_v / S` into e4m3, with `S = max(max_j sv(j), 1)` chosen so that inputs with |V| ≤ 448 kept their bits. Does a fixed `S = 1` cost accuracy when V is small?

**Result.** The 18 captures with V multiplied by 0.05 / 0.15 / 1 / 5 / 50, mean relative error against fp64 SDPA. fp16 int8 Q·K fallback, `S = max(…, 1)`: 0.036 / 0.022 / 0.0157 / 0.0150 / 0.0149; `S = max_j sv(j)`: 0.0149 at every scale. bf16 fp8 Q·K: 0.040 / 0.027 / 0.0213 / 0.0206 / 0.0207 against 0.0207. With S fixed the small-|V| folds fall into e4m3 subnormals; normalised by the largest row, the largest key sits at the top of the e4m3 range whatever the scale.

**Status:** shipped in v0.7.0. The fallback tier's output bits change; the int8 P·V path does not use the fold.

### F188 — Suggestions that did not hold up <sub>(v0.7)</sub>

**Question.** Four suggestions came with estimates rather than measurements: lower the int8 P·V prologue's V tile floor from 1e-4 to 1e-30; skip the compute of waves with no live query row (estimated 2.6 % at 4097 queries); read the group K scale from the LDS copy instead of global memory; take the Triton prologue's K mean in fp64 like the HIP one's.

**Result.** V floor: none of the 114,304 tiles of the 18 captures (fp16 and bf16) comes within 1000× of 1e-4. With one 10⁴–10⁷× V outlier whose softmax weight is near zero, the error grows in proportion to the outlier with either floor: the mean shift keeps the other tiles far above the floor, and the damage is the outlier's own tile, whose other 63 keys quantise to zero, that is to the V mean. With a pair of outliers that cancel in the mean, 1e-30 is at most 2 % better and at 10⁷× worse (2.13 against 0.999). Dead waves: 0.98–1.006× at 4097 queries with the A/A twin as wide, 0.993–1.001× on Krea2's calls. LDS scale: 0.993–1.009×, slower on NHD. K mean: the two prologues' outputs differ by at most 2.3·10⁻⁴ relative, with equal mean error (0.01488 fp16, 0.02072 bf16) and neither better more often.

**Status:** refuted; none changed. A test holds the two prologues within 1e-3 of each other.

### F189 — The int8 P·V kernel at head_dim 64 <sub>(v0.7.1)</sub>

**Question.** F185 judged a head_dim 64 int8 kernel of comfy-kitchen's design not faster than PR #368 at every shape, and built none. The same kernel and prologue take their head dim from one macro. Run at 64, how accurate and how fast is it?

**Result.** The 128 objects' machine code is unchanged by the parametrisation. On N(0,1) inputs (B=2, H=10, 65 to 4096 tokens, causal or not, fp16 and bf16) the relative error against fp32 SDPA is 0.010–0.0145, against PR #368's 0.031–0.038; heads with a dominant K channel (no rotation) and outlier keys (per-token tiles) stay at or below PR #368's error, and NHD output is bit-identical to HND. Time on NHD calls as ComfyUI passes them, PR #368's over this kernel's (above 1 means this kernel is faster), A/A twin within 5 %:

| | SDXL 4096 tok, 10 heads | SD3.5 4250, 24 | SDXL 1536 px, 9216, 10 | video 8192, 32 | 16384, 32 | 32760, 32 |
|---|---|---|---|---|---|---|
| bf16 | 1.08 | 1.36 | 1.01 | 1.04 | 0.99 | 1.02 |
| fp16 | 0.86 | 1.29 | 1.01 | 0.91 | 0.98 | 1.01 |

PR #368's fp16 path has a fast route for NHD calls of exactly 512, 1024, 2048, 4096 or 8192 tokens; at 2048 tokens it takes 0.71–0.81 of this kernel's time, at 4096 0.86, at 8192 0.91, with relative error 0.038–0.039 against 0.014. Against SDPA the kernel takes 0.45–0.62 of its time from 4096 tokens up, but SDPA stays faster below about 4.6·10⁹ multiply-adds (0.73–0.77 of the kernel's time at 2.7·10⁹, 0.95–0.97 at 4.2·10⁹, 1.05–1.07 at 5.4·10⁹), so head_dim 64 calls below 2³² now go to SDPA. The K tile's LDS row stride was tried at 72, 80, 88, 96 and 104 bytes: 88 kept, 72 and 104 within noise, 96 15–22 % slower. No real head_dim 64 activations were captured; the numbers are on random inputs.

**Status:** v0.7.1 pre-release.

## 18. A speed pass on the int8 P·V kernels (v0.7.2)

The kernel and its prologue gone through instruction by instruction, with the output required to keep its bits.

### F190 — What the tile loop carries besides its matrix multiplies <sub>(v0.7.2)</sub>

**Question.** Per 64-key tile a wave of the int8 P·V kernel executes 64 WMMA, which the method fixes, and about 385 other instructions (449 in all on the commonest path: `grp`, fp16, an interior tile). The prologue is 18 % of a call at 4096 tokens and 8 % at 8771. How much of either can go without changing a bit of the output?

**Result.** Kept in the kernel, each leaving the arithmetic and its order as they were:

- **Staging addresses as base + offset.** Each thread loaded its part of the K, V and scale tiles through its own 64-bit pointer, stepped every tile. The tile's base is the same for the whole wave, so it now sits in scalar registers and each thread adds a 32-bit offset that never changes (the `global_load` form with a scalar base and a vector offset). This needs (head_dim − 1) · N_pad + 48 < 2³², 33.8 million keys at head_dim 128; `i8pv.refusal` sends longer calls to the older objects.
- **The WMMA seed in registers.** clang rebuilt the 8-register seed constant before the Q·K phase and before the P·V phase of every tile. It is now made once.
- **One LDS buffer**, with the addresses of the K and V fragments held in registers across the loop instead of formed again every tile.
- **The row maximum of the seeded scores as an integer max**: they are positive fp32 bit patterns, which order like integers.
- **Barriers that fence LDS only**: nothing the kernel reads from global memory is written while it runs.
- **Two forms of the loop.** In one, interior tiles run in groups of 8 with the seed cancel between groups, the barrier sits at the end of a tile, the exchange between a row's two lanes is a register permute, and group scales come from global memory. In the other the cancel test and the barrier sit at the top of each tile, the lane exchange goes through LDS and the group scales come from the tile's staged copy. They compute the same bytes; the fp16 contiguous head_dim 128 objects are faster in the second form and every other object in the first.
- **No scheduling pass after register allocation** (`-mllvm -disable-post-ra`) for the six head_dim 128 objects in the first form: 0.972 of v0.7.1's time on the 27 280-token bf16 call against 0.981 for the same objects built with the pass. The fp16 contiguous objects in the first form with the flag take 0.960 at 8771 tokens, against 0.939 in the second form without it. The head_dim 64 objects were not measured with the flag and are built without it.

The instruction count did not predict the time. A change that removed instructions was a gain in one object and a loss in another (the group scales from LDS alone were neutral to slower in F188), so each object class took the combination that measured fastest, timed as a whole set against v0.7.1's objects with an A/A twin.

In the prologue, 96 of a thread's 98 divisions (at head_dim 128) became `x * y` with `y ≈ 1 / s`, corrected once on the exact residual: `q = x * y; q += fma(-q, s, x) * y`. With the correctly rounded reciprocal (the K scale and V's tile scale) that is the correctly rounded quotient unless `s` has an all-ones significand; with the hardware reciprocal (V's channel scales) about one quotient in 2.4·10⁷ differs in its last bit in a float32 model, and a code changes only if that quotient also sits on a rounding boundary. Rounding to int8 is `rint` and a saturating byte pack, the lane exchanges stay in registers, V's tile goes to LDS already transposed so each thread ends with two wide loads and stores, and the statistics pass keeps four rows in flight per thread, accumulated in the same order. Against v0.7.1's prologue on the 18 captures and random shapes, NaN and Inf in K and V included: 0 of 2.86·10⁹ K codes and 0 of 2.86·10⁹ V codes differ, and every scale, flag and mean is equal. Without the correction 12 863 K codes and 2 845 V codes move by one, and it is no faster.

Whole calls (prologue and kernel) against v0.7.1, the same inputs interleaved in one process, two runs:

| call | v0.7.1 | v0.7.2 / v0.7.1 | A/A twin |
|---|---|---|---|
| Krea2 captures, 8771 tokens, fp16 HND | 11.7 ms | 0.937–0.941 | 0.995–1.001 |
| the same, bf16 HND | 11.9 ms | 0.937–0.940 | 0.998–1.002 |
| the same, fp16 NHD | 12.2 ms | 0.964–0.967 | 0.999–1.003 |
| 4096 tokens, 24 heads, fp16 | 1.42 ms | 0.912–0.934 | 1.003 |
| 16 384 tokens, 16 heads, fp16 | 13.2 ms | 0.940 | 0.998–1.001 |
| 27 280 tokens, 56 heads, bf16, fused QKV view | 125.5 ms | 0.967 | 1.000 |
| captures of 0.15–0.40 ms per call | | 0.81–0.93 | 0.93–1.03 |
| head_dim 64: 2048–8192 tokens, 16–24 heads, random | 0.29–2.1 ms | 0.87–0.94, median 0.91 | 0.93–1.02 |

The prologue alone takes 0.845 of its v0.7.1 time at 4096 tokens, 0.88 at 8771, 0.925 at 16 384, 0.96 at 27 280 with 56 heads, and 0.72 at head_dim 64. All 252 outputs compared between the two sets of objects are equal bit for bit (the 18 captures and random shapes, fp16 and bf16, HND, NHD, causal, strided and fused views, both head dims), and so are the 880 output hashes of the two packages over the four serving tiers. Two builds that do change the output failed the first comparison, so it can see a difference.

Not kept:

- **256 query rows per block**: 1.04–1.06× the time.
- **A ninth wave per execution unit**, from a smaller register budget: 1.01–1.03×.
- **Without the delay hints**: 1.01–1.02×.
- **Two row groups per wave**: 0.97 at head_dim 64 where the kept set reaches 0.95 on the same shapes; no gain at 128, where it spills.
- **Skipping tiles whose weights all round to zero**: 0.2–0.6 % faster with different output bits (error within 1.00004× of the kept kernel's).
- **A byte pack that normalises P instead of rounding it**: up to 9.7× the error.

**Status:** shipped in v0.7.2. The gfx1200 objects are built from the same sources with the same flags and have not been run on that card; the head_dim 64 timings are on random inputs.

## 19. Every head dim (v0.8)

The int8 P·V kernel at the head dims other models use, measured on real head_dim 64 activations first.

### F191 — head_dim 64 on real activations <sub>(v0.8)</sub>

**Question.** F189 and F190 had only random inputs at head_dim 64. What are the error and the time on real ones?

**Result.** 42 captures from a MiniMax-H3 video VAE decode, the H3 image VAE and SDPose (a Stable Diffusion UNet), the calls with at least 65 keys. Relative error against fp64 attention, median, fp16 / bf16:

| | this kernel | PR #368 | comfy-kitchen |
|---|---|---|---|
| H3 video VAE | 0.0020 / 0.0027 | 0.0086 / 0.0084 | 0.0030 / 0.0034 |
| H3 image VAE | 0.0020 / 0.0027 | 0.0114 / 0.0114 | 0.0019 / 0.0026 |
| SDPose | 0.0026 / 0.0031 | 0.0057 / 0.0060 | 0.0028 / 0.0032 |

An H3 VAE decode of 22 frames at 768×512 takes 1.371 s with SDPA, 1.316 s with this kernel (75.4 dB PSNR against the SDPA decode), 1.324 s with comfy-kitchen (75.9 dB) and 1.430 s with PR #368's path (69.6 dB).

**Status:** confirmed; the v0.7.1 limitation about random inputs is lifted.

### F192 — Where the kernels overtake SDPA <sub>(v0.8)</sub>

**Question.** Short calls go to SDPA below 2³¹ multiply-adds (2³² at head_dim 64), limits measured before F190 made the kernels faster. Where do they cross now, at every head dim?

**Result.** With PyTorch 2.13 (F198 has 2.14 and 2.15), each call alone with the device synchronized, NHD in and out, median of 30 paired ratios, 6 to 20 heads, A/A twins mostly within 5 %. Kernel time over SDPA time (below 1 means the kernel is faster), the range over fp16, bf16 and two head counts:

| B·H·Nq·Nk·D | 2^30.25 | 2^30.75 | 2^31.2 | 2^31.6 | 2^32 | 2^32.5 |
|---|---|---|---|---|---|---|
| head_dim 32 | 1.08–1.26 | 0.91–1.10 | 0.82–0.97 | 0.81–0.91 | 0.77–0.85 | 0.72–0.83 |
| head_dim 40 | 0.78–1.04 | 0.85–1.01 | 0.76–0.81 | 0.68–0.79 | 0.67–0.73 | 0.64–0.66 |
| head_dim 48 | 0.97–1.24 | 1.02–1.16 | 0.79–1.00 | 0.76–0.87 | 0.79–0.84 | 0.70–0.78 |
| head_dim 64 | 1.05–1.27 | 0.90–1.15 | 0.89–1.02 | 0.73–0.99 | 0.71–0.87 | 0.70–0.79 |
| head_dim 80 | 1.04–1.34 | 0.96–1.17 | 0.95–1.01 | 0.90–0.99 | 0.78–0.86 | 0.76–0.81 |
| head_dim 96 | 0.99–1.32 | 0.99–1.16 | 0.95–1.06 | 0.90–0.95 | 0.82–0.90 | 0.74–0.76 |
| head_dim 128 | 1.22–1.26 | 1.13–1.21 | 0.79–1.03 | 0.82–0.99 | 0.76–0.86 | 0.77–0.82 |
| head_dim 160 | 1.13–1.18 | 0.97–1.17 | 0.86–0.93 | 0.70–0.83 | 0.73–0.79 | 0.64–0.69 |
| head_dim 192 | 0.99–1.31 | 0.88–1.01 | 0.80–0.95 | 0.60–0.84 | 0.60–0.72 | 0.68–0.72 |
| head_dim 256 | 1.01–1.16 | 0.88–0.95 | 0.80–0.87 | 0.60–0.77 | 0.53–0.73 | 0.50–0.65 |

**Status:** one limit, 3·2³⁰ (2^31.58), for every head dim. At it the kernel is level or faster everywhere; just under it the two trade places, and SDPA is exact.

### F193 — The kernel at every head dim <sub>(v0.8)</sub>

**Question.** Head dims other than 64 and 128 ran PR #368's path: 2.2–2.4× SDPA's time at 160, about SDPA's time with 0.038 relative error at 256. comfy-kitchen has kernels 64, 128 and 256 wide and pads the others up to them. Does a kernel at the true width win at each?

**Result.** The kernel and prologue now take any head dim that is a multiple of 16 up to 256; there are objects for 32, 40, 48, 64, 72, 80, 88, 96, 128, 160, 192 and 256, and `try_sk1_t1` zero-pads the head dims between them to the next. The 64 and 128 objects' machine code is unchanged. What the other widths needed:

- **A rotation for widths that are not powers of two**: a Hadamard transform over the power-of-two factor and a Householder reflection, I − (2/n)·ones, over the odd one (5 at 160, 3 at 192). It is orthogonal and costs one sum per group.
- **The register budget per width**: 8 waves per execution unit up to 128, 7 at 160, 6 above. The head_dim 256 `mix` objects reloaded about 7 spilled values per tile; holding one LDS base per 128 channels of V and two of K instead of eight and four takes 2–6 % off their time. The `grp` objects had no spill inside the loop and were 1 % slower that way, so they keep all the bases.
- **40, 72 and 88 read in place.** Padding those in PyTorch first cost 6–27 % of the call (three copies and a slice). Their objects are the 48, 80 and 96 ones with the last 8 channels taken as zeros where Q, K and V are loaded, and output bit-identical to the padded route.

Time against comfy-kitchen 0.2.43, whole calls on random inputs of 2048, 4096 and 9000 tokens in fp16 and bf16, median of 16 paired ratios per cell, the range over the six cells (below 1 means this package is faster), and median relative error against fp64 attention over 12 random inputs (half N(0,1), half with spread-out channels and large keys) and on real Krea2 and Klein captures cut to that width:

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

A/A twins in the timing runs: 126 of 144 within 3 %, all within 0.98–1.11. The gfx1200 objects are built from the same sources and have not been run on that card.

**Status:** shipped in v0.8.0.

### F194 — A wider Q·K for the narrow heads <sub>(v0.8)</sub>

**Question.** At the true width the first kernels for 48, 80 and 96 had 1.05–1.23× comfy-kitchen's error. Why, and what does closing it cost?

**Result.** comfy-kitchen pads 48 to 64 and 80 and 96 to 128 before it rotates Q and K, so its Q·K sums the same information over more int8 channels, each with independent rounding: more channels, less noise. The P·V product gains nothing from padding. So only Q and K are padded, to 64 or 128, and rotated there; V and the output keep the true width. The error on random inputs falls to 0.99–1.03× comfy-kitchen's and on real captures to 0.85–0.89×, and the kernels stay faster than comfy-kitchen, whose P·V runs at the padded width too. 160 and 192 were already below comfy-kitchen's error and stay as they are.

**Status:** shipped in v0.8.0.

### F195 — Which heads to rotate <sub>(v0.8)</sub>

**Question.** A head is rotated unless its largest K channel range is 16× the median one. Is that the right rule?

**Result.** Not always. The H3 VAE's first layer is left unrotated and has 0.0040 relative error where rotating gives 0.0025; always rotating takes a Krea2 first-block capture from 0.0138 to 0.0319. The heads that rotation hurts have nearly all of Q's energy in one channel, which the K-only rule cannot see. The rule also misfires on some of F193's random inputs with spread-out channels: at 48, 64, 96 and 256 one input in twelve leaves a head unrotated and ends at 1.5–2.3× comfy-kitchen's error, though the medians are level. Over 31 captures at head_dim 64 and 128, geometric mean error relative to the present rule: always rotate 1.002, never 1.215, the better choice per head 0.949, comfy-kitchen 1.283. A rule that also samples a few rows of Q and compares the predicted noise reaches 0.974, but one Krea2 capture goes from 0.0138 to 0.0217 (comfy-kitchen: 0.0513).

**Status:** not changed. The better rule helps on average, hurts a known hard case, and would change the output of every model.

### F196 — Attention masks <sub>(v0.8)</sub>

**Question.** The kernels refused every masked call, so ComfyUI ran those on PyTorch's attention, 1.4–2.7× slower than comfy-kitchen, which takes masks. What does a mask cost in this kernel?

**Result.** Close to nothing where it says 0 or -inf. One launch reads the mask and sorts it into tiles of 16 query rows by 64 keys: seen in full, not seen at all, or mixed. The attention kernel reads one 8-byte word per tile and 128-row block. A tile no row of the block sees is skipped, K and V loads included; a wave that does not see a tile does nothing on it; one that sees it in full runs the unmasked path; only mixed tiles set the hidden keys' scores to -inf before the row maximum. With real masks nearly every tile is one of the first two kinds. The mask may be bool or additive, may repeat over the batch, the heads or the rows (read once then), and an all-true one gives the bits of the unmasked call. A row that may see no key is 0, as under SDPA.

fp16 NHD calls with PyTorch 2.13, median paired ratio of ten rounds, A/A twins within 5.5 %, lowest to highest of seven shapes (head_dim 64 to 256, 4352 and 8771 tokens, and cross-attention from 8000 and 12 000 queries to 1024 and 512 keys; the bias on the five self-attention ones):

| mask | faster than SDPA | faster than comfy-kitchen | time against the unmasked call |
|---|---|---|---|
| padded keys, (1, 1, 1, Nk) | 2.33–3.75× | 1.08–1.54× | 0.92–1.03 |
| bool, (1, 1, Nq, Nk) | 2.42–3.71× | 1.17–1.89× | 0.79–1.08 |
| 0 / -inf, (1, 1, Nq, Nk) | 2.21–3.62× | 1.16–1.90× | 0.79–1.13 |
| a random bias per score | 1.87–2.96× | 0.94–1.36× | 1.25–1.33 |

Relative error against fp64 attention on eleven kinds of mask, three shapes, fourteen head dims, fp16 and bf16: at most 1.16× comfy-kitchen's. Through ComfyUI's own attention functions, bf16: 2.31× faster than its PyTorch path on text cross-attention (12 000 × 1024), 2.43× on a padded joint call of two batches, 3.55× on a dense mask at head_dim 256.

- **One tile body, not two.** Sending mixed tiles to the tail body inside the same loop spilled 33–309 registers; as the per-token path with the mask applied to its scores, nothing spills up to head_dim 192.
- **Rows in chunks.** A bias per score is 154 MB at 8771 tokens, and with the heads one after another it came from memory once per head: 24.2 ms, against 11.7 without a mask. Every head now takes 16 row blocks before any head takes the next 16, so the heads share it in the cache: 17.1 ms, and 15.4 without a test that was redundant there. comfy-kitchen takes 14.3.
- Touching the next tile's bias one tile early did not help.
- **A row's frame starts at the first tile it sees.** A row whose first tiles are hidden, in a wave where another row sees them, first started its running reference at 0. If every score it saw later was below about -50, its P bytes lost their precision, and below about -123 all of them. The reference now starts below any score.

**Status:** shipped in v0.8.0.

### F197 — How much faster exact int8 attention could still get <sub>(v0.8)</sub>

**Question.** Where does the time of the head_dim 128 kernel go, and can 4-bit Q·K at twice the matrix rate buy a large speed-up?

**Result.** Copies of one kind of instruction were added to the tile loop and timed at 8771 tokens, 48 heads. One more costs, in cycles per tile and wave: a matrix instruction 9.8, a paired LDS load 5.8, an exponential 3.4, another vector instruction 1.2–1.3, a scalar one about 0, a barrier 12. Times their counts (64, 34, 34, about 150) that accounts for the whole call: the kernel does not wait, it issues. With no LDS loads and no barriers at all it would take about 0.82 of its time.

Less matrix work needs cheaper products. On 12 real Krea2 and Klein captures the scores have low rank: in the basis that balances Q and K, the median head has 1–11 % of its score amplitude outside the best 64 of 128 directions (block 0 of a 1056-token call: none). An emulation of the whole int8 pipeline, which reproduces the kernel's error to 1 % on each capture, gives the error relative to the present kernel, geometric mean (worst):

| Q·K | error | matrix work of Q·K |
|---|---|---|
| all 128 directions int8, balanced basis | 0.86 (0.96) | 1 |
| 64 int8 + 64 int4 | 1.08 (1.27) | 0.75 |
| 48 int8 + 80 int4 | 1.32 (1.62) | 0.69 |
| 32 int8 + 96 int4 | 1.59 (2.23) | 0.63 |
| 96 int8, the rest dropped | 1.97 (3.64) | 0.75 |

The basis itself has to be computed per head and applied to Q and K. At equal error that leaves an estimated 5 % of a call. Of the error that is left, Q, K, P and V rounding each cause about the same share (0.37, 0.48, 0.40 and 0.55 of the total alone), so no single change halves it; feeding each key's rounding error of V into the next key gave 0.52 instead of 0.55.

**Status:** not built. Large gains on dense calls need an approximation that skips keys, not a better exact kernel.

### F198 — Few query rows, and PyTorch 2.14's faster SDPA <sub>(v0.8)</sub>

**Question.** F192's limit counts multiply-adds. Does it hold for calls with few query rows and many keys, for many short sequences, and with PyTorch 2.14 and 2.15?

**Result.** No to all three. Quantizing K and V costs the same for 64 query rows as for 8000, so what decides is the number of rows. Kernel time over SDPA time at 48 heads, head_dim 128 and 12 000 keys, NHD in and out, median of nine paired ratios (Adrenalin 26.12.1; below 1 means the kernel is faster):

| query rows | 64 | 128 | 256 | 512 | 768 | 1024 | 1536 |
|---|---|---|---|---|---|---|---|
| 2.13 / ROCm 10.0 | 4.03 | 2.39 | 1.47 | 1.39 | 1.10 | 0.92 | 0.69 |
| 2.13, bool mask | 2.12 | 1.33 | 0.71 | 0.75 | 0.56 | 0.48 | 0.64 |
| 2.14 / ROCm 10.1 | 3.89 | 3.97 | 2.83 | 1.70 | 1.27 | 1.05 | 0.84 |
| 2.15 / ROCm 10.2 | 4.26 | 3.96 | 3.02 | 1.72 | 1.23 | 1.06 | 0.85 |
| 2.15, bool mask | 3.98 | 1.23 | 2.78 | 1.74 | 1.30 | 1.11 | 0.91 |

The 128-row masked cell is no slip: that one shape gets a slower SDPA kernel on 2.14 and 2.15 alike. The other shapes (head_dim 40 to 160, 12 and 48 heads, 2048 keys, 16 batches of short sequences) cross at 400 to 800 rows with 2.13, 130 to 260 with a mask or causal, and at 800 to 1500 with 2.14 and 2.15. The kernels take the same time under all three; SDPA got faster. At 48 heads and head_dim 128, SDPA with 2.15 against 2.13, and what is left of the kernels' lead, bf16:

| tokens | 2048 | 4096 | 8771 | 16 384 |
|---|---|---|---|---|
| SDPA, ms, 2.13 → 2.15 | 1.55 → 1.13 | 6.19 → 4.67 | 28.3 → 24.3 | 96.1 → 82.4 |
| kernel faster than SDPA, 2.13 → 2.15 | 1.56 → 1.20× | 2.17 → 1.63× | 2.63 → 2.14× | 2.63 → 2.23× |

The kernels built with ROCm 10.2's compiler instead of 10.1's have the same output bits and 0.993–1.013 of the time (A/A twins 0.997–1.003), so the shipped objects stay the 10.1 ones.

**Status:** shipped in v0.8.0: besides F192's limit, calls below 1024 query rows run SDPA with PyTorch 2.14 or newer; with older versions those below 512, or 192 with a mask or causal.

### F199 — Skipping keys in MiniMax-H3 <sub>(v0.8)</sub>

**Question.** At 37 731 tokens most of a query's weight sits on few keys. How many tiles of 128 query rows by 64 keys can be left out before the added error reaches the int8 rounding error the kernel already has, and can they be found cheaply?

**Result.** An emulation on 15 captures (steps 0, 3, 4 and 7 of 8, four of the 50 blocks, seven heads each, eight blocks of rows), one error budget for the whole layer. Tiles skipped at an added error equal to the kernel's own:

| which tiles | tokens in raster order | in 4×4×4 blocks of the video grid |
|---|---|---|
| the exact error of leaving each out is known | 27.1 % | 32.6 % |
| the exact weight of each tile is known | 23.7 % | 29.0 % |
| predicted from the mean query of 4 rows and the mean key of 16 | 9.6 % | 10.3 % |

- Reordering the tokens into small space-time blocks, which costs nothing at run time if done once, helps by a fifth.
- Replacing a skipped tile with averaged keys and values adds 1.5 points for one average per 16 keys and 3 for one per 4: not worth their cost.
- Exact scores of 4, 8 or 16 of the 128 rows are no way out: on two of five captures no tile could be skipped by them, on the others fewer than with the exact weights. A single row can put real weight on a tile the other rows ignore, and a sample misses it.
- The tile weights of step 3 find 23 % on step 4. Three steps later the weights are older: 20 % from step 4 to 7 (0 to 49 % by block), 8 % from step 0 to 3.
- Step 0 is the densest: 11–25 % even with the exact weights.

An 8-step render would have to run some steps in full to refresh the weights, which leaves an estimated 1.1–1.15× on attention for an error about 1.4× as large.

**Status:** not built.
