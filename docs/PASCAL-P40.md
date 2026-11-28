# Experimental Inkling Mini on the Tesla P40

This branch adds pre-Ampere CUDA paths to `maya-ik2`, tested previously on one
Tesla P40 (`sm_61`). It does not establish Pascal support for every Maya backend,
GPU, model quantization, operating system, or multi-GPU configuration. The main
README's RTX 3090 throughput figures do not describe a P40.

The original Maya licence and contributor credits are retained. Model weights,
tokenizers, vision projectors and drafters have their own upstream terms; none
are included in this fork.

## Build

Use a CUDA 12.x toolkit that still targets Pascal. The recorded P40 build used
CUDA 12.6 on Linux, GCC 13 and Ninja. CUDA 13 cannot compile `sm_61` device code.
Use a recent driver compatible with the toolkit; its reported CUDA capability
is not the installed compiler version.

```bash
cmake -S . -B build-p40 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-12.6 \
  -DSTRATA_NATIVE_EXPERTS=OFF \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_IK2_TESTS=ON
cmake --build build-p40 --parallel 2 --target maya-ik2 ik2_kernels_test
```

Adjust the toolkit paths for your installation. `STRATA_NATIVE_EXPERTS=OFF`
avoids the optional ggml CPU-expert adapter and its dependency download. It
does not remove the CUDA engine's supported quantized experts.
`STRATA_IK2_TESTS=ON` builds the isolated Inkling kernel executable without
enabling the whole project's C++ test suite.

## Run

Follow the [Inkling Mini guide](INKLING2-MINI.md#3-get-the-weights-and-the-tokenizer)
for Python dependencies, weights and tokenizer files. Edit the model and
tokenizer paths in [`ik2-mini-p40.json`](inkling2-mini/ik2-mini-p40.json), then
start from the repository root:

```bash
CUDA_VISIBLE_DEVICES=GPU-YOUR-P40-UUID python serve/server.py \
  --engine maya --config docs/inkling2-mini/ik2-mini-p40.json \
  --host 127.0.0.1 --port 18000
```

Replace the UUID with your card's UUID from `nvidia-smi -L`. This example uses
16,384 context tokens, one request at a time, no drafter, and no vision encoder.
It uses FP8 E4M3 KV storage, leaves CPU expert execution off, and refuses to load
if the engine estimates that every expert cannot remain in VRAM. The refusal
is a residency check, not a complete VRAM estimator: allocation can still fail.
Look for `resident=1` in the startup information.

The example defaults `IK2_FLASH=0`: the new tiled path was slower in the recorded
short-prompt comparison below. Set `IK2_FLASH=1` to try its bounded attention
scratch at larger contexts. Restart the model to apply configuration changes.
Increase `--max-context` only after checking available VRAM and measuring your
workload. Kernel fixtures at a large token position do not establish full-model
long-context quality, capacity or speed.

## What changes on Pascal

- Ampere-only MMA, `ldmatrix` and asynchronous-copy instructions are excluded
  from pre-Ampere device compilation and bypassed at dispatch.
- Q8 and BF16 matrix products use GPU SIMT fallbacks. BF16 values are expanded
  to FP32 for accumulation; they are not reinterpreted as FP16.
- Decode and draft-verification attention use the existing split SIMT path.
- The tiled prefill path shares 32-key K/V tiles across four query warps and
  uses online softmax, with FP16 or software-converted FP8 cache values. It is
  an implementation in this engine, not the upstream FlashAttention package.
- Pascal's final split reductions use FP64 to control cancellation error.
  Ampere/HIP keep the existing FP32 decode reduction; Ampere's flash dispatch
  keeps the existing tensor-core implementation.
- Pascal currently requires `--parallel 1`. This restriction does not implement
  multi-agent scheduling, durable KV snapshots, or pause/resume during prefill.

The CMake target accepts compute capability 6.1 and newer (its integer kernels
use DP4A, absent on 6.0), but P40/6.1 is the
only recorded hardware validation for these new paths. Volta, Turing, other
Pascal cards, Windows and HIP have not been runtime-validated by this change.

## Validation and performance

The [recorded P40 results](validation/P40-20261126.md) distinguish earlier GPU
checks from preparation-time compile/CPU checks. They include successful FP8
text, tools, streaming, sampled DSpark and Q8 vision requests. The minimal
example config above intentionally leaves the optional drafter and vision
encoder out; add them using the upstream guide and allow for their VRAM.

Single paired prefill measurements, with no reused prompt tokens, at a
16,384-token context, FP8 KV, Q8 vision and DSpark loaded in both modes:

| Prompt tokens | Flash off, tok/s | Tiled flash on, tok/s | Change |
|---|---:|---:|---:|
| 1,424 | 89.1 | 79.7 | 10.5% slower |
| 3,524 | 89.8 | 73.7 | 17.9% slower |

These are two single paired measurements, not repeated production benchmarks
or decode results. They used a community Heretic UD-Q4_K_XL Inkling Mini model,
not the upstream README's exact RTX 3090 setup. GPU process allocation after
the paired requests was 19,334 MiB off and 19,270 MiB on, including the vision
encoder: a 64 MiB reduction at that context. These are post-request allocation
readings, not measured peak VRAM or large-context savings. No P40 speedup or
general quality equivalence is claimed.

## Reproduce GPU checks

Run these only on an otherwise idle test GPU, with your actual UUID:

```bash
CUDA_VISIBLE_DEVICES=GPU-YOUR-P40-UUID build-p40/ik2_kernels_test --pascal-profile
CUDA_VISIBLE_DEVICES=GPU-YOUR-P40-UUID build-p40/ik2_kernels_test --flash-only
CUDA_VISIBLE_DEVICES=GPU-YOUR-P40-UUID build-p40/ik2_kernels_test --long-flash-only
CUDA_VISIBLE_DEVICES=GPU-YOUR-P40-UUID compute-sanitizer --tool memcheck \
  build-p40/ik2_kernels_test --flash-only
```

`--pascal-profile` explicitly skips unsupported IQ4_XS expert fixtures and
Ampere-only expert-MMA/multi-slot tests; it is not a complete upstream-suite
pass. New reference checks include FP16/FP8, masks, sinks, split reductions,
strided rows, ring wrap, paged mappings and output/scratch guards. Existing
tolerances are retained. The new tests preserve the existing fixture RNG state.

Before merging, repeat GPU tests on this branch and follow the upstream
[contribution checks](../CONTRIBUTING.md), including newer NVIDIA targets and
the maintainers' hardware regression measurements. GPU checks were not rerun
while preparing the PR because the P40 was serving an active user conversation.
