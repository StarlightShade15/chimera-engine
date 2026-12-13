# Chimera Engine

Native C++20 engine for the Chimera language-model architecture. The verified implementation
currently covers Milestones 1-3 on the CPU FP32 path:

- **Tensor core:** shared-storage tensors with dtype/device/shape/strides/offset, non-contiguous
  views (slice/transpose/broadcast), broadcast arithmetic, reductions, softmax, RMSNorm, 2-D
  matmul (scalar and thread-pool paths), a persistent thread pool, and a GEMM microbenchmark.
- **Chimera architecture (forward):** validated JSON model configuration, instantiated parameter
  registry and independent parameter ledger, tie-shared embeddings, RMSNorm, SwiGLU, gated
  DeltaNet with serializable recurrent state, block-sparse GQA with RoPE, hashed Engram memory,
  the adaptive residual/memory controller, and batched tiny-model forward execution.
- **Training:** a reverse-mode autograd tape with a documented custom-op hook, differentiable
  Chimera ops (`embedding`, causal depthwise convolution, DeltaNet recurrence, RoPE, sparse GQA,
  Engram lookup, controller gates, residual mixing) with hand-derived backward passes, causal
  language-model cross-entropy with ignored labels, AdamW, gradient accumulation, global-norm
  clipping, non-finite group recovery, constant/linear/cosine learning-rate schedules with warmup,
  versioned checksummed checkpoint save/resume, a deterministic synthetic corpus, and the
  `chimera_train` CLI.

Also implemented: a byte-level tokenizer, a trained BPE tokenizer with exact round-trip
(`chimera_bpe`), memory-mapped CTOK token shards and a weighted fixed-window dataset API, a bounded
KV cache with eviction, and token-at-a-time streaming generation (`chimera_generate`) using the
checkpointed tokenizer. CTOK dataset mixtures and validation are not yet wired into the training
CLI.

**CUDA backend (phase 1, off by default):** a caching device allocator, pinned host memory,
cuBLAS FP32 matmul, and add/scale/SiLU/GELU/sum/softmax/RMSNorm kernels written without
warp-synchronous primitives so Pascal (sm_60/61) through Hopper (sm_90) all work. `chimera_gpu_probe`
validates every kernel against a CPU reference and reports GFLOP/s. This is the foundation only:
Tensor ops are not yet device-dispatched, and no model layer runs on the GPU yet.

**Not implemented yet:** GPU device dispatch for `Tensor` and the autograd tape, GPU DeltaNet /
attention / Engram / optimizer kernels, hybrid/offloaded execution, BF16/FP16 mixed precision,
quantized compute kernels, quantized/paged KV cache, HTTP/OpenAI API, model conversion, activation
checkpointing, sparse Engram optimizer state, per-group optimizer settings, and training-CLI
integration for CTOK shards and dataset mixtures. The training loop is CPU FP32 only.

## Requirements

- CMake 3.20+
- C++20 compiler (tested here with MinGW-w64 GCC 16.2 and CMake 4.4.3)
- No third-party runtime or build dependencies

On Windows, the MinGW runtime DLLs (`libstdc++-6.dll`, `libgcc_s_seh-1.dll`,
`libwinpthread-1.dll`) must be on `PATH`. If `chimera_tests.exe` exits with `0xc0000139`, prepend
the compiler's `bin` directory:

```sh
export PATH="$(dirname "$(which g++)"):$PATH"
```

## Build and test (CPU-only)

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure   # or run ./build/chimera_tests.exe directly
```

### Cross-build Linux with Zig

With Zig and CMake on `PATH`, build static x86-64 Linux/musl binaries from Windows, macOS, or Linux:

```sh
bash scripts/xc-build.sh
```

The script uses `cmake/toolchains/zig-linux-musl.cmake` and writes all default targets (tests,
benchmark, training and utility CLIs) to `build/linux-x64/`. Build parallelism can be adjusted with
`CHIMERA_BUILD_JOBS=4`; the default is one job for reliable cross-builds on Windows. These are Linux
binaries and cannot be run directly on Windows. Run the test suite on an x86-64 Linux host with:

```sh
ctest --test-dir build/linux-x64 --output-on-failure
```

The benchmark accepts an optional square matrix size (default 384):

```sh
./build/chimera_cpu_bench 384
```

## Training

Model geometry comes from a JSON file. `configs/chimera-1m.json` and `configs/chimera-6m.json`
are development sizes; `configs/chimera-600m.json` is the full brief geometry and is read by the
same loader. `--dry-run` prints the per-component parameter ledger and FP32 footprint without
allocating any weights:

```sh
./build/chimera_train --model configs/chimera-600m.json --dry-run
```

Training options are CLI flags; a separate YAML training+hardware configuration file is not
implemented (`configs/chimera-600m.yaml` is kept only as the original design note).

```sh
./build/chimera_train --model configs/chimera-1m.json \
                      --steps 200 --batch 2 --sequence 32 --accum 4 --lr 3e-3 \
                      --checkpoint build/chimera-1m.ckpt
# resume from the last checkpoint and continue to step 1000
./build/chimera_train --model configs/chimera-1m.json \
                      --steps 1000 --checkpoint build/chimera-1m.ckpt --resume
```

Each step is `--accum` microbatches of `--batch x --sequence` tokens. The reported `loss` is the
mean over non-ignored target tokens, `grad_norm` is the global norm before clipping, and
`tokens/s` is wall-clock throughput.

## Full Chimera-600M configuration

`configs/chimera-600m.json` is the complete brief geometry: hidden 1280, vocab 64,000, FFN 3712,
24 layers (18 DeltaNet + 6 sparse GQA, in six `[D,D,D,A]` groups), 20 query / 4 KV heads at head
dim 64, context 2048 with target 8192, local attention window 512 plus explicit historical blocks
`{0,16,32,48}`, Engram `99,488x256` bigram + `149,232x256` trigram + `256x1280` projection, and
tied input/output embeddings.

`--dry-run` reports **660,329,035** parameters, matching the design ledger exactly:

| Group | Parameters |
|---|---:|
| token embedding (tied) | 81,920,000 |
| SwiGLU FFN | 342,097,920 |
| 18 DeltaNet blocks | 148,654,080 |
| 6 GQA blocks | 23,592,960 |
| RMSNorm scales | 62,720 |
| memory controller + gate logits | 1,355 |
| Engram bigram / trigram / projection | 64,000,000 |
| **Total** | **660,329,035** |

The full geometry has also been instantiated and forward-executed on CPU (one 4-token
sequence): the parameter registry matches the ledger, the output is finite and the final
RMSNorm output has RMS 0.999998. FP32 weights occupy 2.46 GiB; parameters + gradients + both
AdamW moments are 9.84 GiB **before** activations.

### Can the 600M model be trained on rented GPUs?

Not with this codebase today. There is no CUDA backend, so a rented GPU has nothing to execute;
the only working path is CPU FP32. Cost per token scales with parameters: the 6M text run below
ran at ~50 tokens/s, which extrapolates to roughly 0.4-0.5 tokens/s at 660M on the same CPU —
days per 100k tokens. A real 600M run needs Milestone 4 (CUDA + BF16 kernels) first, and a CPU
smoke run needs at least 16 GB RAM for parameters/optimizer state plus activation memory.

### Measured results on this machine (12-core CPU, FP32, no GPU)

`configs/chimera-1m.json`: 1,021,711 parameters (4,086,844 bytes), 4 layers (3 DeltaNet + 1 GQA).

```
parameters          : 1021711
step 1  loss     6.926442  grad_norm   8.167289
step 5  loss     2.719813  grad_norm   2.439615
step 8  loss     1.209354  grad_norm   1.534260
throughput: ~320-350 tokens/s
```

The starting loss equals `ln(1024) = 6.93`, the uniform-distribution baseline for this
vocabulary, and the run continued correctly from the checkpoint at step 5. These are synthetic
smoke-test numbers, not a pretraining result and not a claim about the 660M model.

## Testing

`tests/test_main.cpp` runs 810 checks covering tensor storage/views, broadcasting, softmax edge
cases, RMSNorm, matmul (scalar/parallel/non-contiguous), the DeltaNet streaming-state contract
against an independent scalar reference, sparse-attention causality, Engram hashing against an
independent reference, the parameter ledger, autograd finite differences, a **whole-model
finite-difference gradient check** over 32 sampled parameters spanning every component (worst
deviation 1.8e-4), learning-rate schedule endpoints, non-finite accumulation recovery, a tiny-batch
overfit run (loss 2.277 -> 0.269), and checkpoint save/load/resume plus truncated and corrupted
file rejection.

## Documentation

See [docs/architecture.md](docs/architecture.md) for the architecture audit, the specified
DeltaNet recurrence, the Engram collision strategy, the tensor/device abstraction, the
memory-manager design, the backward-pass derivations, the checkpoint layout, known limitations,
and the roadmap.

## CUDA backend

The GPU backend is build-gated so CPU-only machines never need a toolkit.

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DCHIMERA_ENABLE_CUDA=ON
cmake --build build-gpu -j
./build-gpu/chimera_gpu_probe
```

The default fat binary targets `60;61;70;75;80;86;89;90`. Narrow it to your card to cut build
time substantially:

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DCHIMERA_ENABLE_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=86
```

The probe prints the device, then a PASS/FAIL line and a GFLOP/s figure for each kernel
(`matmul 256/1280/3712` shapes plus softmax, RMSNorm, SiLU and sum). Treat GPU support as
unverified until that probe passes on real hardware.
### Measured on real hardware

Quadro-class GTX 1080 (Pascal, sm_61, 20 SMs at 1847 MHz), CUDA 12.8.93, Ubuntu 24.04,
`-DCMAKE_CUDA_ARCHITECTURES=61`:

```
device            : NVIDIA GeForce GTX 1080
compute capability: 6.1
bf16 native       : no (fp32 path)
tensor cores      : no

  matmul  256x 256x 256 : max abs error 3.815e-06  PASS  median 0.024 ms -> 1376.7 GFLOP/s
  matmul 1280x3712x1280 : max abs error 1.106e-04  PASS  median 1.991 ms -> 6110.4 GFLOP/s
  matmul 1280x1280x1280 : max abs error 9.537e-05  PASS  median 0.704 ms -> 5960.1 GFLOP/s
  softmax              : max abs error 4.992e-09  PASS
  rmsnorm              : max abs error 5.052e-07  PASS
  silu                 : max abs error 1.599e-07  PASS
  sum                  : device 57.22408 vs host 57.22408  PASS
```

6.11 TFLOP/s is 69% of the card's 8.87 TFLOP/s FP32 peak. For reference the CPU backend
measures 7.83 GFLOP/s single-threaded and 37.3 GFLOP/s with its thread pool on the development
laptop, so the GPU matmul path is ~165x the parallel CPU path and ~780x the single-thread path.

**This does not make training faster yet.** `Tensor` is still `enum class Device { CPU }` with no
device dispatch, so `chimera_train` remains a pure CPU program. These kernels are the foundation;
routing model ops to them is the next milestone.
### GPU BPE: measured

`chimera_bpe_gpu --verify` trains the same corpus on both paths and diffs the tokenizer blobs
byte for byte. GTX 1080 (sm_61), CUDA 12.8.93, 2,000,000-byte slice, vocab 4096, 3840 merges:

```
device              : NVIDIA GeForce GTX 1080 (sm_61)
corpus              : 2000000 bytes
cpu train           : 81.15 s
gpu train           : 14.44 s (3840 merges)
verify vs cpu       : IDENTICAL
round trip          : exact
```

**5.6x faster and byte-identical**, including the merge tie-break rule and the wrap-around carry
between rewrite windows. Extrapolated to the 22.5 MB TinyStories corpus: ~15 min on CPU versus
~3 min on GPU.

The remaining cost is the algorithm, not the card: each merge still rescans the whole sequence,
so work stays O(text x vocabulary). Counting runs at roughly 530M atomics/s; the 67 MB histogram
clear per merge accounts for about 1.3 s of the 14.4 s. Incremental counting (recount only pairs
adjacent to merge sites) is the change that would take this to seconds, and it applies to the CPU
path too.