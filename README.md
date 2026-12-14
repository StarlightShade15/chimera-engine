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
checkpointed tokenizer. Both trainers accept weighted CTOK shards. Validation splits remain available through the dataset API.

**CUDA backend (build-gated, off by default):** a caching device allocator, pinned host memory,
cuBLAS FP32 matmul, elementwise/reduction kernels, GPU BPE training, and a **sharded CUDA
training path** (`src/train/cuda_trainer.cu`) with hand-written forward and backward kernels for
DeltaNet, sparse GQA, Engram, the controller, RoPE, convolution and AdamW. It is a second
implementation of the maths, not a device backend for the host autograd tape, and
`chimera_gpu_train --check` diffs one step against the tape before any run. `chimera_gpu_probe`
validates every standalone kernel against a CPU reference and reports GFLOP/s.

**Not implemented yet:** GPU device dispatch for `Tensor` and the autograd tape, a GPU
**inference/decode** path (`chimera_generate` is CPU FP32), mixed precision GEMMs,
quantized compute kernels wired into the model, quantized/paged KV cache, batched/continuous
inference, HTTP/OpenAI API, model conversion, sparse Engram optimizer state and per-group
optimizer settings.

For multi-GPU training, activation checkpointing, RAM offloading, schedules and CTOK input,
see [Training on two GPUs](docs/multi-gpu.md).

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

### Instruction tuning (identity)

The pretraining model continues text; it does not answer. `chimera_sft_build` turns one C++
table of facts into a chat corpus (ShareGPT-style `facts.jsonl` plus the same records in the
`User: ...\nAssistant: ...` template the trainer reads), and `chimera_generate --eval file.tsv`
scores a checkpoint greedily so before/after are comparable:

```sh
./build/chimera_sft_build --out data/sft-identity-core --identity-core

./build/chimera_generate --model configs/chimera-6m.json --checkpoint base.ckpt \
  --tokenizer data/bytegram-4096.tok --eval data/sft-identity-core/identity-eval.tsv

./build/chimera_train --model configs/chimera-6m.json \
  --data data/sft-identity-core/facts-train.txt --tokenizer data/bytegram-4096.tok \
  --checkpoint sft.ckpt --resume --batch 8 --sequence 64 \
  --steps 130000 --lr 3e-5 --lr-schedule constant --save
```

The shipped 6M identity checkpoint (`chimera-141226.ckpt`, step 130,200) was produced this way:
485 records, 1,000 steps, lr 3e-5 constant, ~35 s on one GTX 1080. Measured on held-out
phrasings: 0/22 -> 8/22 contain the answer; training phrasings 0/22 -> 12/22. It answers "Who
made you?" with "I was created by Starlight.", explains 141226 as the base model's training date
(14 December 2026), refuses capitals it was never taught, and corrects "Are you ChatGPT?".
Story writing degrades — that is the 6.09M capacity trade, documented in `docs/sft.md`.

Two options make the recipe cleaner once the base matters more than the benchmark did here:
`--schedule-origin N` anchors a cosine schedule at the resume step (without it, a resumed cosine
spends the run at the floor LR), and `--loss-mask chat` supervises only assistant tokens on a
line-exact tokenizer such as raw bytes. Both are default-preserving and covered by the CPU suite;
the GPU parity gate for the mask passed on real hardware at 5.4e-6 worst relative deviation.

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

Full training remains unverified. A single resident FP32 copy of the training state costs
9.84 GiB before activations. Multiple GPUs can now divide layer weights and AdamW state.
Every GPU still holds gradients, shared weights and its own scratch space. The planner uses
each device's free memory and can replay layers or offload to host RAM. See the
[dual GTX 1080 instructions](docs/multi-gpu.md) for a starting configuration.

CPU decode is 345-480 tokens/s at 6M; the 3-6 tokens/s figure at 660M
is a bandwidth calculation, not a measurement.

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

`tests/test_main.cpp` runs 2,128 checks covering tensor storage/views, broadcasting, softmax edge
cases, RMSNorm, matmul (scalar/parallel/non-contiguous), the DeltaNet streaming-state contract
against an independent scalar reference, sparse-attention causality, Engram hashing against an
independent reference, the parameter ledger, autograd finite differences, a **whole-model
finite-difference gradient check** over 32 sampled parameters spanning every component (worst
deviation 1.8e-4), learning-rate schedule endpoints, non-finite accumulation recovery, a tiny-batch
overfit run (loss 2.277 -> 0.269), and checkpoint save/load/resume plus truncated and corrupted
file rejection.

## Documentation

The **handover set** describes the pre-sharding baseline and answers “what is Chimera, what works, what was
measured, what is still open”:

- [docs/handover/MASTER_PROJECT_SUMMARY.md](docs/handover/MASTER_PROJECT_SUMMARY.md) — start here
- [docs/handover/ARCHITECTURE_SPECIFICATION.md](docs/handover/ARCHITECTURE_SPECIFICATION.md) — exact geometry, tensors, equations, memory
- [docs/handover/ENGINEERING_REQUIREMENTS.md](docs/handover/ENGINEERING_REQUIREMENTS.md) — engine, kernels, build, verification
- [docs/handover/TRAINING_PLAN.md](docs/handover/TRAINING_PLAN.md) — data, tokenizer, hyperparameters, hardware
- [docs/handover/ROADMAP.md](docs/handover/ROADMAP.md) — staged plan with acceptance tests
- [docs/handover/DECISIONS_AND_OPEN_QUESTIONS.md](docs/handover/DECISIONS_AND_OPEN_QUESTIONS.md) — confirmed decisions, rejected ideas, unknowns

[docs/architecture.md](docs/architecture.md) is the original design audit and is kept as a
historical record (it carries a banner saying so).

## CUDA backend

The GPU backend is build-gated so CPU-only machines never need a toolkit.

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DCHIMERA_ENABLE_CUDA=ON
cmake --build build-gpu -j
./build-gpu/chimera_gpu_probe
```

The default fat binary under a pre-13 toolkit targets `60;61;70;75;80;86;89;90`; CUDA 13 removes
Maxwell/Pascal/Volta, so CMake switches to a 75+ list (see `CMakeLists.txt`). Narrow the list to
your card to cut build time substantially:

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

### GPU training: `chimera_gpu_train`

The GPU trainer has its own forward and backward kernels. Use `--check` to compare loss and
gradients with CPU autograd. Add `--devices 0,1 --replicate` for data-parallel training on two
GPUs, or plain `--devices 0,1` to shard layers when the model does not fit one card. The global
batch can span multiple passes per device. [Memory policies and examples](docs/multi-gpu.md)
cover the settings. The measurements below were collected on the earlier single-GPU trainer.

```sh
# On the rented box, from the repository root.
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release \
    -DCHIMERA_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build-gpu -j4

# One step, both paths, identical weights: must print PASS before any training.
./build-gpu/chimera_gpu_train --model configs/chimera-6m.json \
    --data /workspace/stories.txt --batch 2 --sequence 32 --check

# Train the 6M model. --steps is the total step to stop at, so resuming with a
# larger --steps continues rather than restarts.
./build-gpu/chimera_gpu_train --model configs/chimera-6m.json \
    --data /workspace/stories.txt --batch 8 --sequence 128 \
    --lr 1e-3 --clip 1.0 --steps 20000 \
    --checkpoint run.ckpt --checkpoint-every 250 --resume
```

The run prints per-phase timings (forward, backward, optimizer) and tokens/s every ten steps.
`--profile` adds a per-section device split for the same step.

Stop a run with Ctrl-C, never Ctrl-Z: Ctrl-Z suspends the process instead of ending it, and a
suspended process keeps its whole CUDA context allocated. `nvidia-smi` then shows the card full
with no process listed under it and 0% utilisation, and the next run fails to allocate. If that
happens, `jobs -l` in the shell that suspended it and `kill %1`, or `pkill -INT -f
chimera_gpu_train`; the memory is back as soon as the process is gone. `kill -9` works too;
signals to avoid are 7 (SIGBUS) and anything above 15.

Two guards exist because both failures are silent rather than loud. The trainer takes a `<checkpoint>.lock`
file holding its pid and refuses to start if that pid is still alive, so a second trainer cannot
halve the throughput and take turns with the first over the same file. And `save` refuses to
replace a checkpoint whose recorded step is ahead of the run, printing `checkpoint refused`
once instead of discarding the newer steps.

### Moving a run to another GPU

`run.ckpt` is the model. It is a plain little-endian FP32 container with the configuration JSON,
every parameter, both AdamW moments, the step, the corpus position, the token sequence count and
the tokenizer blob — no CUDA-specific state, no device pointers, no architecture dependency. Copy
it to the new box and resume with the same command; nothing is retrained and the loss curve
continues where it stopped.

```sh
sha256sum run.ckpt                      # on the old box
scp run.ckpt newbox:/workspace/        # then check the same hash there
```

Only two things must change on a different card:

* `-DCMAKE_CUDA_ARCHITECTURES` must include the new compute capability. A binary built only for
  `61` does not run on `sm_86` or `sm_89`; build on the new box with `-DCMAKE_CUDA_ARCHITECTURES=native`
  or list several (`"61;80;89"`) to carry one binary between machines. CUDA 12.x still compiles
  `sm_60`/`61`, which is why the toolkit stayed on 12.8;
* `--batch` should be re-measured, not assumed. The step time is dominated by per-block memory
  latency, so a card with more SMs wants more blocks in flight: raise `--batch` until the
  reported tok/s stops improving, then keep the value before the peak. `--profile` says which
  section to blame if it does not scale.


`--check` runs the CPU autograd tape and the device path from identical weights on the same
batch, then compares the loss and every parameter gradient. The verdict is `PASS` when the loss
relative error is below 2e-3 and each tensor is either within 2e-3 relative or 1e-4 absolute;
FP32 summation order differs between the two, so exact equality is not the bar.

The device sources were also compiled as single-threaded host C++ against a faithful
column-major SGEMM, so the whole forward and backward could be diffed against the tape before
spending GPU time. On the 1M geometry the loss matched to all nine printed digits and the worst
gradient error was 6e-6 at batch 1 x 5, batch 2 x 8 and batch 2 x 12 with a padded row. That
harness found the one algebra bug the type check could not: `gemm_tn` passed `ldb = k` instead
of `m`, which corrupts every `A^T B` weight gradient whenever the contraction length differs
from the output width. It is fixed; the shim is not a substitute for `--check` on the card.

Measured on the GTX 1080 (sm_61, 20 SMs), CUDA 12.8, 6M geometry, batch 2 x sequence 32:

```
parameters          : 6089237 (device resident)
cpu loss            : 8.36198235
gpu loss            : 8.36198139
loss relative error : 0.00000011
worst gradient      : token_embedding
max abs difference  : 0.00000399
max relative error  : 0.00001040
verdict             : PASS
```

The twelve worst tensors are all DeltaNet projections and the controller, at 6e-6 to 1e-5
relative -- the size of FP32 accumulation-order noise, and none of them on the loss.

Fidelity details that are easy to get silently wrong, and are therefore explicit:

* the CPU tape accumulates norms and the DeltaNet gate reductions in `double`; the device
  path accumulated them in `double` too until the profile showed those chains on the critical
  path, where Pascal runs FP64 at 1/32 rate. They are `float` on the device now, and `--check`
  is what bounds the difference: the gate reductions are 32- and 1024-term sums whose relative
  error stays far under the 2e-3 verdict threshold. Everything else is FP32 on both sides;
* the DeltaNet state keeps the CPU `[di * head_dim + dv]` layout and the same reverse adjoint,
  recomputing the previous state from the saved history;
* the GQA position set is the same sorted, de-duplicated window plus historical blocks;
* the Engram row mapping calls `model::EngramMemory::hash_ngram` itself, so it cannot drift;
* the trainer takes a per-row length for every batch row, and attention, the convolution and the
  DeltaNet recurrence never read a position past it, so a short trailing corpus window cannot
  leak padding into the loss or any gradient. An empty length list means every row is full.

Documented limits:

* the DeltaNet recurrence is sequential over positions and cannot be parallelised
  across them: position p+1 reads the state written by position p. It is parallel over
  the state columns instead -- one block per `(batch, head)`, one lane per column -- and
  the per-position matvecs are independent across columns, so the partition is exact.
  The first version used one thread per `(batch, head)`, which made every 4-byte state
  load a separate memory round trip; `--profile` measured it at 95% of the step and the
  rewrite exists because of that measurement;
* DeltaNet backward stages the adjoint and previous state with padded row pitch
  (`head_dim + 1`). The current state comes from global history. At head width 64
  this uses 35,584 bytes of dynamic shared memory per block.
* the two DeltaNet gate scalars (`d_beta`, `d_decay`) are sums over the whole
  `head_dim x head_dim` state block. Each lane holds one column, so they are completed with a
* the gate scalars the DeltaNet backward needs are two sums over the whole `head_dim x
  head_dim` block. At 16 or 32 lanes the reduction is `__shfl_down_sync` with an explicit
  width, so it is correct for the 1M geometry's half-warp and costs no barriers; a 64-lane
  block (600M) still uses the doubling tree in shared memory because it spans two warps;
* `head_dim` is capped at 64 because the per-row scratch vectors are fixed 64-wide. The
  shipped geometries run 16 (1M), 32 (6M) and 64 (600M);
* the DeltaNet adjoint needs every intermediate state, i.e.
  `batch * heads * sequence * head_dim^2` floats per DeltaNet layer. At 6M with batch 8
  and sequence 128 that is 32 MiB per DeltaNet layer (160 MiB across the five of them);
  at 600M with batch 2 and sequence 32 it is 20 MiB per DeltaNet layer (360 MiB across
  eighteen);
* the attention backward is three passes rather than one, because the one-pass form has each
  thread own a whole head vector and `atomicAdd` its way into `dq`/`dk`/`dv`: three atomics per
  key and per key dimension, i.e. 48M contended float atomics per attention layer per step at
  6M. The measured signature is the tell -- `abwd` grew 3.2x when the batch grew 1.875x
  (10.8 ms at 1024 tokens, 34.4 ms at 1920), which is contention and not arithmetic. The three
  passes write probabilities and softmax gradients densely as `[b][head][i][j]` and then gather,
  so no element is written twice and each 32-float vector read is one coalesced transaction. The
  dense buffers cost `batch * heads * sequence² * 8` bytes. Position and score scratch
  adds `batch * heads * sequence * max_keys * 8` bytes.
* Backward layers share scratch and the loss gradient overwrites logits. The planner sizes
  the arena per local microbatch. `--arena-mb` sets its upper bound.

### GPU training: measured step time

`--profile` splits one step into device sections. On the GTX 1080, 6M geometry, batch 8 x
sequence 128 (1024 tokens), before and after the DeltaNet rewrite:

```
                       before        after
forward             0.0567 s      0.0117 s
  DeltaNet          0.0526 s      0.0076 s
  attention         0.0033 s      0.0034 s
backward            0.3123 s      0.1197 s
  DeltaNet          0.3011 s      0.1080 s
  attention         0.0113 s      0.0108 s
  embedding tail    0.0008 s      0.0008 s
gradient norm       0.0019 s      0.0019 s
AdamW               0.0023 s      0.0023 s
                 ------------   -----------
                   0.3732 s      0.1338 s
                    2756 tok/s     7659 tok/s
```

Two things to read off it. First, one change -- one thread per block became one lane per state
column -- removed 2.8x of the step, and 95% of what remains is still inside the DeltaNet
backward. Second, every other section together is under 30 ms, so the attention path, the
Engram tables, the gradient-norm reduction and AdamW were not worth touching at that size.

The next measurement was at a different shape, so it is quoted per token. Both changes below are
verified against the tape, not just timed:

```
                        batch 8       batch 10      batch 15
forward                11.4 us       9.5 us        10.0 us
backward               116.9 us      32.7 us       35.6 us
  of which DeltaNet    105.5 us      not split     16.9 us
  of which attention    10.5 us      not split     17.9 us
gradient norm + AdamW   4.1 us       3.1 us        2.2 us
step total             130.7 us      44.1 us       47.7 us
tokens/s               7,659         22,840        21,398
```

Batch 10 was timed for the step total only, so its two backward components are left blank rather
than interpolated. The 3x from batch 8 to batch 10 is the gate-scalar change: the two per-position
scalars the DeltaNet backward needs are sums over the whole `head_dim x head_dim` block, and they
were still being computed by a `head_dim^2` serial loop on lane 0 while the rest of the warp
idled.

The batch sweep is the other result, and it contradicts the wave-fill reasoning that predicted it.
Raising the batch from 8 to 10 tripled throughput, but 10 to 15 lowered it 6%: `abwd` grew 1.7x
per token while `dbwd` fell, which is contention rather than arithmetic. Every thread in the old
attention backward `atomicAdd`ed three times per key, so more threads meant more collisions on the
same addresses. That is what the three-pass rewrite removes; until it is measured on the card,
batch 10 is the setting to keep.

#### Current numbers (2026-12-14, two GTX 1080s)

6M, sequence 128, activations kept, FP32. One card, batch 16: **36.2 ktok/s**, 55 ms per step
(forward 14 ms, backward 41.5 ms, AdamW 1 ms). Inside that: DeltaNet forward 8.9 ms and backward
30.6 ms (both across the five DeltaNet layers), the one attention layer 3.8 ms forward and
10.0 ms backward, gradient norm 0.19 ms.

Four changes since the first 26.6 ktok/s measurement, each gated by `--check`:

| change | step | why it mattered |
|---|---:|---|
| baseline | 76.9 ms | 26.65 ktok/s |
| template the DeltaNet kernels on `head_dim` | 70.6 ms | every inner loop gets a compile-time trip count, so nvcc unrolls it and folds the addressing; at 6.4 warps per SM a dependent chain of indexed shared loads has nothing to hide behind |
| stage S_pos in shared memory | 64.8 ms | reading it row-wise from global history cost a 128-byte line per lane per element |
| `float4` attention forward and score backward | 58.4 ms | 4-byte gathers pulled a sector each; the single attention layer was 9.8 ms of the forward alone |
| adjoint column in registers, written out once per position | 55.4 ms | the column loads, stores and read-modify-writes were ~192 of ~544 shared accesses per position; registers can hold only the column, so the row read still goes through shared |

Two cards in `--replicate` mode (full model per card, batch split, one contiguous all-reduce):

| global batch | per card | two cards | before these changes | speed-up |
|---:|---:|---:|---:|---:|
| 16 x 128 | 8 rows | **40.9 ktok/s** | 31.7 ktok/s | 1.29x |
| 32 x 128 | 16 rows | **54.1 ktok/s** | 42.6 ktok/s | 1.27x |

The 46 MB all-reduce and weight publish take ~9 ms per step, so scaling is below 2x. Layer
sharding (`--devices` without `--replicate`) is the mode for models that do not fit one card;
at 6M it reaches only 2.4 ktok/s because per-layer peer transfers dominate.

The DeltaNet backward is instruction-bound, not occupancy-bound: quadrupling resident blocks
(batch 16 to 64) leaves time per token flat at 15.3-16.0 us/1k tokens. That rules out more
threads as the next lever and points at fewer shared-memory instructions per position instead.

`--profile` is per step and now also splits the backward into activation setup, FFN, the layer
kernel (DeltaNet or attention plus convolutions) and the projections. An attention layer's
backward is further split into its score, query-gradient and key/value-gradient kernels: at 6M,
batch 16 × 128, `abwd` is 9.81 ms and those three are 3.85, 1.85 and 0.49, the rest being the
o-projection, the two RoPE passes and the dense scratch zeroing.

### BPE training: two methods, two backends

`chimera_bpe_gpu` has two algorithms, each with a host and a device implementation.
`--backend auto` (the default) selects the GPU only when the binary actually contains
code for the installed card; otherwise it runs the host path and says why. `--backend
cpu` and `--backend gpu` force one side. `--verify` trains the host path with the same
method and diffs the blobs byte for byte.

| method | algorithm | CPU | GPU |
|---|---|---|---|
| `word` (default) | pre-tokenize into unique words, count pairs weighted by frequency | yes | yes |
| `stream` | rescan the whole symbol sequence per merge | yes | yes |

`stream` is the algorithm the original GPU kernels were verified against. GTX 1080
(sm_61), CUDA 12.8.93, 2,000,000-byte slice, vocab 4096, 3840 merges:

```
device              : NVIDIA GeForce GTX 1080 (sm_61)
corpus              : 2000000 bytes
cpu train           : 81.15 s
gpu train           : 14.44 s (3840 merges)
verify vs cpu       : IDENTICAL
round trip          : exact
```

**5.6x faster and byte-identical**, including the merge tie-break rule and the wrap-around carry
between rewrite windows. Its cost is the algorithm, not the card: each merge rescans the
whole sequence, so work stays O(text x vocabulary).

`word` exists because that cost is avoidable. Pre-tokenizing the corpus turns the merge
loop into counting over unique words, roughly a million symbol positions for a 200 MB
corpus instead of 200 million. Measured on the host, single core, 20,971,521-byte
TinyStories slice, vocab 4096:

```
word method, CPU (single core):
  train time          : 52.29 s (3840 merges)
  bytes per token     : 4.37016
  round trip          : exact
```

The GPU `word` path uses the same pre-tokenization and the same merge rule (one atomic
per symbol weighted by word frequency), and `--backend gpu --verify` compares it against
the CPU word trainer byte for byte. On a machine whose toolkit supports the card it is
the fast path; the number above is the CPU floor, not a GPU measurement.

`chimera_bpe` has the same two methods, so a tokenizer can be trained with no CUDA
toolkit at all. On a 200 MB corpus prefer `--limit-bytes 33554432`: 32 MB is enough to
estimate 4096 merges and cuts the host runtime proportionally.

### ByteGram tokenizer

The CPU tool also supports two modes based on
[ByteLevelTokenizer](https://github.com/StarlightShade15/ByteLevelTokenizer).
Both CPU and CUDA training accept the resulting vocabulary. For the 6M configuration,
fit a vocabulary on the first 2 MiB of TinyStories and start a fresh training run.

```sh
build/chimera_bpe --method bytegram-word --input stories.txt --limit-bytes 2097152 \
  --vocab 4096 --output bytegram-word.tok
build/chimera_gpu_train --model configs/chimera-6m.json --data stories.txt \
  --tokenizer bytegram-word.tok --devices 0,1 --replicate --batch 16 --sequence 32 \
  --seed 1234 --lr 0.003 --min-lr 0.0001 --weight-decay 0.01 --schedule cosine --warmup 10 \
  --steps 100 --checkpoint chimera-6m-bytegram-word.ckpt --checkpoint-every 50 --save
```

`--vocab` includes the 256 raw byte IDs. Both modes take the longest available
match and preserve every byte, including invalid UTF-8.

- `--method bytegram-word` learns pieces up to 16 bytes long within whitespace
  boundaries, allowing a leading space. It allocates up to half of the learned
  IDs to frequent words, counting punctuation variants together. The remaining
  IDs go to fragments ranked by how many current tokens they would save.
  It repeats the scoring after every 128 additions. Version 2 vocabularies
  store each learned piece as hexadecimal bytes in ID order.
- `--method bytegram` retains the version 1 algorithm. It ranks overlapping
  2–6 byte patterns by frequency times log length. For 4,096 total IDs, it
  tries 6,144 candidates and keeps the 3,840 with the greatest savings,
  measured as greedy matches times (length − 1).

The CLI reports the sample's packed 16-bit payload size, excluding the vocabulary.
The trainer uses 32-bit IDs in memory and in its text cache.

The checkpoint embeds the ordered vocabulary. Omit `--tokenizer` on resume
or generation to reuse it. Changing vocabularies requires a fresh model because
the same ID can represent different text. For cross-tokenizer comparisons,
score the same held-out bytes and divide summed negative log likelihood in
nats by the byte count and by ln(2) to get bits per byte.
