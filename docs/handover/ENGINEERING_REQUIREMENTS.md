# Chimera — Engineering Requirements and Engine Specification

**Scope:** what the C++ engine is required to be, what it is, how each part works, how it is
built and verified, and what is still missing.
**Code state described:** commit `52d0934`, tests 2,128 / 0 failures.
**Evidence:** every behavioural claim below is tied to a file, a header or a commit. Nothing in
this document is a plan presented as an implementation.

---

## 1. Product definition

The engine is **model-specific**. It is not a general LLM runtime that loads arbitrary
architectures; it implements the Chimera graph (DeltaNet + sparse GQA + Engram + controller) with
hand-written forward and backward passes on both a CPU and a CUDA path.

The deliverable is a single C++20 tree with:

- a training path that runs on a rented GPU without Python;
- an inference path that generates text from a checkpoint on a CPU with no dependencies;
- a tokenizer (byte-level and trained BPE) shared by both;
- a checkpoint format that carries everything a resumed run or a fresh machine needs;
- a parity gate that proves the GPU path computes the same thing as the CPU path.

Python is permitted only as an out-of-tree data-preparation convenience on a workstation. It is
not linked, invoked or required by any product binary.

---

## 2. Hard requirements (the owner's constraints)

These are treated as acceptance criteria, not preferences.

| # | Requirement | How the tree satisfies it | Where |
|---|---|---|---|
| R1 | C++ runtime only; no Python, no existing inference engine in the product path | Every target is C++; no Python headers, no ONNX, no llama.cpp, no PyTorch | `CMakeLists.txt` |
| R2 | No fakes, stubs or silent substitution | Unsupported features are named in the README and in this document; the CUDA path is a literal second implementation, not a renamed host call | §19, `README.md` |
| R3 | 600M geometry exact | 24 layers `[D,D,D,A]×6`, H 1280, V 64000, I 3712, 20 Q / 4 KV heads, d 64, RoPE, RMSNorm, SwiGLU, tied embeddings; ledger = 660,329,035 | `configs/chimera-600m.json`, `src/model/chimera.cpp` |
| R4 | CUDA 12.x, Pascal supported, no warp-synchronous-only designs | Arch default includes 60/61 under toolkits < 13; gate reductions use a shared-memory tree, not `__shfl_down_sync`; per-row scratch is 64 floats | `CMakeLists.txt` L77-83, `cuda_trainer.cu` |
| R5 | Both CPU and GPU paths exist; neither is forced | CPU: `chimera_train`, `chimera_generate`. GPU: `chimera_gpu_train`, `chimera_bpe_gpu` | §16 |
| R6 | Every arithmetic change passes the CPU-vs-GPU `--check` gate before a run is recommended | `--check` compares loss and every parameter gradient; the gate is documented in §17 | `tools/chimera_gpu_train.cpp` |
| R7 | Never train on the owner's PC; local work is build/test/benchmark only | Local gates are `chimera_tests` and the host emulator; all timed runs were on rented cards | §18 |
| R8 | Payloads are honest about precision | FP32 everywhere; no BF16/FP16 path exists to mislabel | §10.9 |

---

## 3. Status matrix

| Component | CPU | CUDA | Status |
|---|---|---|---|
| Tensor storage, views, dtype conversions | yes | n/a (raw buffers) | done |
| Elementwise, reductions, softmax, RMSNorm | yes | yes | done |
| Blocked GEMM + row-vector matvec | yes | cuBLAS SGEMM | done |
| Autograd tape with custom-op hook | yes | no (separate trainer) | done on CPU |
| Chimera forward (all components) | yes | yes (trainer) | done |
| Chimera backward | yes (tape) | yes (hand-written kernels) | done |
| AdamW, clipping, non-finite recovery | yes | yes | done |
| Learning-rate schedule (constant/linear/cosine + warmup) | yes | yes | done (`22d99c4`) |
| Byte tokenizer | yes | n/a | done |
| BPE trainer, `word` method | yes | yes, vocab ≤ 4096 | done |
| BPE trainer, `stream` method | yes | yes, vocab ≤ 4096 | done |
| ByteGram trainer, `bytegram` / `bytegram-word` | yes | **no** | CPU-only; resulting blob loads on both |
| BPE / ByteGram encode (inference/training corpus) | yes | no | gap |
| Corpus id cache | yes | shared via `TextCorpus` | done |
| Checkpoint save/load/resume | yes | yes | done |
| Checkpoint replay / activation recompute | yes (`--checkpoint-layers`) | yes (`--activations keep|recompute|host`) | done |
| KV cache (FP32 ring buffer) | yes | **no** | gap |
| Streaming single-sequence generation | yes | **no** | gap |
| Batched inference, continuous batching | no | no | gap |
| Quantized weight matmul (int8/int4/int2) | operator only | no | not wired into model |
| Quantized KV / recurrent state | codec only | no | not wired |
| Engram lookup (trainer) | yes | yes | done |
| Engram lookup (inference kernels) | yes | **no** | gap |
| HTTP / OpenAI-compatible server | no | no | gap |
| Python client bindings | no | no | gap |
| AMD GPU | no | no | not planned in code |
| BF16 / FP16 compute | no | no | gap (replay storage may be fp16/bf16; compute is FP32) |
| Distributed / multi-GPU | no | yes (single host; `--replicate` data-parallel or layer sharding, no NCCL) | done; both parity PASS on 2× GTX 1080 |
| Replicated data-parallel step | n/a | yes: contiguous all-reduce/publish | done; 42.6 ktok/s at 6M on 2× GTX 1080 (1.84×) |
| Host offload (optimizer moments / weights) | n/a | yes (pinned RAM, optional int8 moments) | done, 600M gate PASS |
| Gradient checkpointing (recompute) | yes | yes | done; see `TRAINING_PLAN.md` §13 |

“Gap” means unimplemented and named as such. It does not mean half-built.

---

## 4. Build system

`CMakeLists.txt`, C++20, no external package except an optional CUDA toolkit.

### 4.1 Options

| Option | Default | Effect |
|---|---|---|
| `CHIMERA_BUILD_TESTS` | ON | builds `chimera_tests` |
| `CHIMERA_BUILD_BENCHMARKS` | ON | builds `chimera_cpu_bench` |
| `CHIMERA_BUILD_TOOLS` | ON | builds the CPU CLIs |
| `CHIMERA_ENABLE_CUDA` | OFF | enables CUDA language, `chimera_cuda`, GPU CLIs |
| `CMAKE_BUILD_TYPE` | — | `Release` required for any performance claim |
| `CMAKE_CUDA_ARCHITECTURES` | toolkit-dependent | override per card |

### 4.2 Targets

| Target | Type | Links | Purpose |
|---|---|---|---|
| `chimera_core` | static lib | — | tensor, backend, autograd, model, training, data, checkpoint, quantization |
| `chimera_tests` | exe | core | 2,128 checks |
| `chimera_cpu_bench` | exe | core | GEMM microbenchmark |
| `chimera_train` | exe | core | CPU training CLI |
| `chimera_generate` | exe | core | CPU streaming generation |
| `chimera_bpe` | exe | core | BPE training on the host |
| `chimera_cuda` | static lib | cudart, cublas, core | allocator, blas, elementwise, BPE, device trainer |
| `chimera_gpu_probe` | exe | cuda | device query + kernel PASS/FAIL + GFLOP/s |
| `chimera_bpe_gpu` | exe | cuda | BPE on GPU with CPU verify |
| `chimera_gpu_train` | exe | cuda | device-resident training + `--check` |

### 4.3 Build commands

```sh
# CPU only (works on Windows/MinGW and Linux)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# CUDA on the rented box, narrowed to the card
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release \
    -DCHIMERA_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build-gpu -j4
```

### 4.4 CUDA architecture policy

CUDA 13 removed Maxwell, Pascal and Volta from `nvcc` entirely; sm_75 PTX cannot run on sm_61.
The CMake default therefore depends on the toolkit version:

- toolkit `< 13.0` → `60;61;70;75;80;86;89;90`
- toolkit `>= 13.0` → `75;80;86;89;90;100;120`

A Pascal card requires a 12.x toolkit and an explicit `-DCMAKE_CUDA_ARCHITECTURES=61` (or 60).
The `auto` BPE backend additionally checks at runtime whether the binary contains code for the
installed card and falls back to the host path with a printed reason.

### 4.5 Compiler notes

- MinGW-w64 GCC 16.2 builds the CPU tree on Windows (`-O3 -DNDEBUG`).
- `CHIMERA_RESTRICT` maps to `__restrict__` on GCC/Clang and `__restrict` on MSVC.
- CUDA translation units cannot be compiled on the workstation (no `nvcc`); see §17.3 for the
  host emulator used as the local gate.

---

## 5. Core runtime

`include/chimera/core/thread_pool.hpp`, `src/core/thread_pool.cpp`.

`ThreadPool` is a fixed-size worker set with a FIFO job queue.

- `submit(fn)` wraps the callable in `std::packaged_task`, enqueues it, returns `std::future`.
- `parallel_for(begin, end, grain, fn)` splits the range into at most `workers` chunks and joins
  them; the first exception is rethrown after all chunks complete.
- `ThreadPool(0)` uses `hardware_concurrency()`.
- Submitting to a stopped pool throws.

Measured cost of a dispatch is roughly 30 µs (packaged task + condition-variable wake). That is
why decode does **not** use the pool: see §7.3.

A second, private thread team lives in the CPU backend (`SliceTeam`) for the decode matvec. It is
not part of the public API.

---

## 6. Tensor layer

`include/chimera/tensor/tensor.hpp`, `tensor.cpp`, `dtype.hpp`, `dtype.cpp`.

### 6.1 Storage model

```
Tensor = shared_ptr<vector<float>> storage
       + shape[]
       + strides[]
       + storage_offset
       + writable flag
```

- Views (`transpose`, `permute`, `slice`, `broadcast_to`, `reshape` when possible) share storage
  and never copy.
- `contiguous()` materialises a row-major copy when strides require it.
- `reshape` is free only for contiguous tensors; otherwise it throws or copies according to the
  documented contract.
- `Tensor::zeros` zero-initialises. There is no uninitialised constructor in the public API,
  which removes a whole class of nondeterminism.
- `data()` returns `span<const float>`; `mutable_data()` returns `span<float>` and is the fast
  path used by every hot loop. `value_linear` / `set_linear` / `at2` are the checked accessors.

### 6.2 dtypes

`DType { Float32, Float16, BFloat16, Int8, Int4, Int2 }`.

A `Tensor` is **always FP32 on the CPU** (`dtype()` returns `Float32`, `device()` returns
`CPU`). The other encodings exist as conversion/packing helpers used by
`quantization::QuantizedMatrix`, the quantized-vector codec and checkpoint payloads.

Conversions:

- `float_to_half` / `half_to_float`: IEEE binary16, round-to-nearest-even, overflow to infinity,
  subnormals to zero, NaN payload preserved.
- `float_to_bfloat16` / `bfloat16_to_float`: truncated binary32 with RNE.
- `pack_int4` / `unpack_int4`: two values per byte, low nibble first.
- `pack_int2` / `unpack_int2`: four per byte.
- `encode_storage` / `decode_storage`: little-endian buffers.

### 6.3 Operators

| Op | Contract |
|---|---|
| `broadcast_shape` | right-aligned; size-1 dimensions expand |
| `add`, `multiply` | broadcasting; no silent rank promotion beyond documented rules |
| `sum(axis, keep_dimensions)` | reduction |
| `softmax(axis)` | max-subtracted, numerically stable |
| `rms_norm(input, weight, eps)` | per row over the last dimension; contiguous fast path added in `b486391` |

The contiguous RMSNorm path is two linear passes over the row instead of two bounds-checked
accessor calls per element. Measured 16.3 µs → 0.9 µs per 256-wide call.

---

## 7. CPU backend

`include/chimera/backend/cpu.hpp`, `src/backend/cpu.cpp`.

### 7.1 API

```cpp
Tensor matmul(const Tensor& left, const Tensor& right, core::ThreadPool* pool = nullptr);
class CpuBackend { explicit CpuBackend(size_t threads = 0); Tensor matmul(...); };
```

Rank-2 only. Inner dimensions must match. Output is contiguous.

### 7.2 Paths

| Condition | Implementation |
|---|---|
| both operands contiguous, `rows > 1`, no pool | `fast_rows`: 64×64 cache blocking per output row, 4 columns per iteration |
| both contiguous, `rows > 1`, pool | same, `parallel_for` over rows with grain 1 |
| either operand non-contiguous | 32×32 blocked accessor reference (`multiply_rows`) |
| `rows == 1`, weight < 512 KiB | single-thread `matvec` |
| `rows == 1`, weight ≥ 512 KiB | `matvec` with columns sliced across `SliceTeam` |

`matvec` walks the weight matrix strictly in row order (`stride` parameter allows a thread to own
a contiguous column slice without copying) and keeps the output row in L1. Inner loop is 8-wide.
Sum order is unchanged by slicing because each output column is an independent dot product over
`k`; the new test asserts exact equality, not tolerance.

### 7.3 SliceTeam

Decode is one row against every weight. The shared `ThreadPool` costs ~30 µs per dispatch, which
made a parallel decode **slower** than single-threaded (80 tok/s vs 180). `SliceTeam` replaces it
with:

- `min(hardware_concurrency() - 1, 7)` workers, created on first use;
- a generation counter, an atomic finished counter, a raw job pointer;
- workers spin with `yield()` for 200,000 iterations, then park on a condition variable;
- `run()` sets the job, increments the generation, notifies, runs slice 0 on the caller, then
  yields until the others finish;
- dispatch cost is a few hundred nanoseconds.

The `notify_all()` on every run is required: workers that have parked would otherwise never see
the generation change. This was a latent hang and is fixed.

The team is only used when the matrix is at least 512 KiB, because below that the dispatch and
wake cost exceeds the arithmetic.

### 7.4 Measured bandwidth

Single-thread matvec on the workstation, 12-core CPU:

| Shape (reduction × columns) | GB/s |
|---|---:|
| 256 × 48 | 15.9 |
| 256 × 96 | 15.2 |
| 256 × 256 | 17.6 |
| 256 × 608 | 14.3 |
| 256 × 4096 | 13.8 |

Team-sliced: 4.7 µs at 256×48 up to 73 µs at 256×4096 (57 GB/s aggregate on the 1M-row case,
i.e. *not* linear in threads — the shared memory bus saturates).

---

## 8. Autograd

`include/chimera/autograd/tape.hpp`, `src/autograd/tape.cpp`.

- `Tape::variable`, `Tape::constant` create nodes.
- Ops: `add`, `multiply`, `matmul`, `silu`, `rms_norm`, `softmax`, `sum`, `cross_entropy`.
- `Tape::apply(inputs, output, backward)` is the extension point for composite ops: the callback
  receives the upstream gradient and one zero-initialised buffer per input. The tape accumulates
  them, so custom ops never touch node internals.
- `backward(scalar_loss)` walks the node list in reverse insertion order.
- Gradients accumulate (`+=`), so a tensor used twice sums correctly.
- `cross_entropy` accepts `ignore_index = -1`; ignored rows contribute no loss and no gradient.

Every differentiable Chimera operation is registered through `apply`: embedding gather, causal
depthwise convolution, DeltaNet recurrence, RoPE, sparse GQA, Engram lookup, controller gates and
residual mixing. Backward passes are hand-derived, not numerical.

Gradient correctness is enforced two ways:

1. finite differences over individual ops (`test_autograd_finite_differences`);
2. a whole-model finite-difference check over 32 sampled parameters spanning every component,
   worst deviation 1.8e-4 (`test_trainable_gradient_check`).

---

## 9. Model implementation

`include/chimera/model/model.hpp`, `config.hpp`, `kv_cache.hpp`;
`src/model/config.cpp`, `linear.cpp`, `sequence_layers.cpp`, `engram.cpp`, `chimera.cpp`,
`kv_cache.cpp`, `model_internal.hpp`.

### 9.1 Configuration

`ChimeraConfig` holds every geometric field (see `ARCHITECTURE_SPECIFICATION.md` §2). JSON
parsing and serialisation are hand-written; `validate()` enforces the invariants listed there,
including `head_dim ≤ 64` and `delta_heads · head_dim == hidden_size`.

`parameter_count_from_config()` computes the ledger analytically; `ChimeraModel::count_parameters()`
sums the instantiated registry. A test asserts the two agree, which is what prevents a silent
shape change from passing.

### 9.2 Parameter registry

`ParameterStore` owns every `Parameter` (name + FP32 `Tensor`). Initialisation is seeded and
deterministic. Duplicate names throw: tying is not achieved by name aliasing but by using the same
parameter tensor in the logits matmul, which is why `token_embedding` appears once in the registry
and receives one gradient.

### 9.3 Linear / RMSNorm / SwiGLU

- `Linear`: bias-free `x @ W`, W stored `[in, out]`.
- `RMSNorm`: `x / sqrt(mean(x²) + eps) * w`, `w` initialised to 1.
- `SwiGLU`: `down(silu(gate(x)) * up(x))`, in-place multiply over the gate buffer.

### 9.4 DeltaNet

One `DeltaNetLayer` holds `q, k, v, z, o` (`H×H`), `beta, decay` (`H×A_h`), and
`q_conv, k_conv, v_conv` (`H×K`). Forward:

1. project all six;
2. causal depthwise convolution over the sequence (kernel 4) for q/k/v;
3. per head, normalise q and k to unit length with a 1e-6 floor, apply the sigmoid gates, run
   the recurrence and the SiLU-gated readout;
4. concatenate heads, project with `o`.

State is `[batch, heads, d, d]` floats and is serialisable; `DeltaNetState` also keeps the last
`K-1` q/k/v rows so a streamed decode can resume mid-sequence.

Padding: positions past `valid_lengths[b]` do not update the state and produce zero output, so a
padded row cannot leak into a real one.

### 9.5 Sparse GQA

`SparseGqaAttention` holds `q` (`H×H`), `k`, `v` (`H×A_kv·d`), `o` (`H×H`). Forward applies
RoPE to q/k, builds the key set for each query position, computes scaled dot-product attention
with a max-subtracted softmax, and projects.

The key set is the union of the local window and the historical blocks, sorted and de-duplicated
(`attention_key_positions`). It is recomputed per query position; at 600M the set is at most 1,024
keys.

`forward_step` is the decode path: it appends the new k/v to the `KvCache`, reads the retained
keys for the query, and returns one token's output.

### 9.6 Engram

`EngramMemory` holds the bigram and trigram tables plus a `[F, H]` projection. Lookup hashes the last
two ids into the bigram table and the last three into the trigram table (FNV-1a + splitmix64), reads
one row from each, sums them, and projects. The result is computed once per token and shared by all
layers.

Note: `EngramMemory::lookup` **rejects a sequence longer than `context_length`**. The device
`feature_gather_kernel` has no such check, so a config that declares 64 but is trained at 128 runs
on the GPU and would throw on the CPU tape. This is a CPU/GPU behavioural difference, not just
metadata; see `DECISIONS_AND_OPEN_QUESTIONS.md` C5.

The sentinel `0xFFFFFFFF` fills missing history at sequence start. Tables are dense, uniformly
initialised ±0.01, and receive gradients through a scatter-add.

### 9.7 Controller

`MemoryController::gates(normalized, layer)` computes one scalar score
`dot(h, scorer)/sqrt(H)`, then three independent sigmoids
`σ(slope[c] * score + bias[layer][c])`. Not a softmax; gates are not normalised. The layer calls it
twice: components 0/1 are scored from `norm1(x)`, component 2 from `norm2(x_after_mix)`.

### 9.8 ChimeraModel forward

For a batch of token rows:

1. gather embeddings into `[batch, seq, H]`;
2. compute Engram output once;
3. for each block: `h = norm1(x)`, gates, mixer, residual mix with Engram, `h2 = norm2(x)`,
   FFN, residual;
4. final RMSNorm and tied logits.

`make_decode_state()` allocates per-layer `DeltaNetState` and `KvCache`. `forward_step` runs one
token through the same blocks (controller called twice per layer) and returns `[1, H]`, which
`project_logits` turns into `[V]`.

### 9.9 KV cache

Ring buffer, one row per batch element, `capacity` slots, a parallel `slot_positions` array.
`append` writes at `pos % capacity`; `lookup` returns a miss once the absolute position has been
evicted. FP32 only. `capacity` may exceed the trained context (commit `e5b4729`); the CLI prints
an extrapolation note.

---

## 10. Training system (CPU)

`include/chimera/train/*.hpp`, `src/train/*.cpp`, `include/chimera/training/optimizer.hpp`,
`src/training/optimizer.cpp`.

### 10.1 Forward/backward model

`TrainableModel` wraps `ChimeraModel`'s parameters as tape variables and runs the differentiable
forward. One step:

1. build the batch (ids + targets);
2. forward through the tape;
3. cross-entropy with ignored padding;
4. `backward`;
5. accumulate gradients over `gradient_accumulation` micro-batches;
6. global-norm clip;
7. AdamW update;
8. clear gradients.

Non-finite loss or gradient norm discards the whole accumulation group and increments
`skipped_steps` rather than poisoning the weights.

### 10.2 AdamW

`AdamW(lr, β1=0.9, β2=0.999, ε=1e-8, wd=0)`:

```
m ← β1·m + (1-β1)·g
v ← β2·v + (1-β2)·g²
m̂ = m / (1-β1^t),  v̂ = v / (1-β2^t)
θ ← θ - lr·(m̂ / (√v̂ + ε) + wd·θ)
```

State is serialisable (`AdamWSnapshot`) and checkpointed.

### 10.3 Schedule

`LearningRateSchedule` supports constant, linear and cosine decay with warmup. It is evaluated
from the **absolute** step, so a resumed run reproduces exactly the rate the uninterrupted run
would have used. `--lr-min`, `--warmup`, `--lr-schedule` expose it on the CPU CLI.

The GPU trainer reuses the same `ScheduleConfig` (`--schedule`, `--warmup`, `--min-lr`); decay is
anchored to the absolute optimizer step, so a resume continues the same curve.

### 10.4 CLI (`chimera_train`)

```
--model path --steps N --batch N --sequence N --accum N
--lr F --lr-schedule constant|linear|cosine --lr-min F --warmup N
--weight-decay F --clip F --alphabet N --seed N --log-interval N
--data path --tokenizer path --checkpoint path --checkpoint-every N
--shard path --shard-weight F --checkpoint-layers
--parameter-budget-mb N --dry-run --save --resume
```

`--dry-run` instantiates the model and prints the ledger without training. `--save`/`--resume`
use `--checkpoint`. `--data` accepts a text file tokenized by the byte tokenizer (default) or by a
learned blob (`BpeTokenizer` or `ByteGramTokenizer`) via `--tokenizer`; `--shard` reads a
memory-mapped CTOK shard instead. `--checkpoint-layers` replays layer inputs from the checkpoint
instead of retaining the whole activation history.

---

## 11. CUDA backend and device trainer

### 11.1 `chimera_cuda` sources

| File | Contents |
|---|---|
| `src/backend/cuda/allocator.cu` | caching device allocator, pinned host memory, live/reserved accounting |
| `src/backend/cuda/blas.cu` | cuBLAS FP32 matmul + add/scale/SiLU/GELU/sum/softmax/RMSNorm |
| `src/backend/cuda/elementwise.cu` | elementwise kernels |
| `src/data/bpe_cuda.cu` | GPU BPE, word and stream methods |
| `src/train/cuda_trainer.cu` | the full device training path |

### 11.2 Allocator

Free-list caching allocator. Block sizes are tracked **host-side**; tracking them in device
memory caused a SIGSEGV (`08fa135`). `bytes_live()` and `bytes_reserved()` are the observable
state; `trim()` releases cached blocks. Pinned host memory is exposed as
`host_allocate`/`host_release`.

### 11.3 Device trainer structure

`CudaTrainer` owns device buffers for parameters, gradients, AdamW moments, activations and the
saved forward state. Public surface (`include/chimera/train/cuda_trainer.hpp`):

```
available(), device_name(), memory_summary()
config(), parameter_count(), optimizer_step()
load_parameters(records), parameters(), first_moments(), second_moments(), restore_optimizer()
step(ids, targets, ignore_index, lengths)
gradients_for(ids, targets, ignore_index, &loss, lengths)
parameter_names(), zero_gradients()
```

`CudaTrainConfig` carries geometry, batch, sequence, AdamW hyperparameters, clip, seed,
`arena_bytes`, `profile_sections`, plus the planner fields added in `22d99c4`: `devices`,
`micro_batch`, `device_budget`, `host_budget`, `activations` (`auto|keep|recompute|host`),
`checkpoint_storage` (`fp32|fp16|bf16` replay), `auto_offload`, `offload_optimizer`,
`offload_weights` and `compress_moments` (int8 host moments).

A step uploads ids/targets once, runs every section on device, and downloads one loss scalar and
one gradient-norm scalar.

With more than one device the trainer shards layers across GPUs in one process: each layer tensor
has one owner, embeddings/Engram/controller/final norm are replicated, two staging slots prefetch
the next layer, gradients stay resident on every GPU and the owner reduces them with bounded
transfers. There is no NCCL and no multi-node path. See `docs/multi-gpu.md`.

### 11.4 Kernel inventory

Declared in `src/train/cuda_trainer.cu` (53 functions, 33 `__global__`):

| Group | Kernels |
|---|---|
| utility | `sum_chunk`, `checkpoint_convert`, `zero_kernel`, `scale_kernel` |
| embedding / Engram | `embed_gather_kernel`, `embed_scatter_kernel`, `feature_gather_kernel`, `feature_scatter_kernel` |
| norm / activation | `rmsnorm_forward_kernel`, `rmsnorm_backward_kernel`, `silu_forward_kernel`, `silu_backward_kernel`, `multiply_forward_kernel`, `multiply_backward_kernel` |
| loss | `xent_forward_kernel` |
| convolution | `conv_forward_kernel`, `conv_backward_kernel` |
| RoPE | `rope_forward_kernel`, `rope_backward_kernel` |
| attention | `attention_forward_kernel`, `attention_score_backward_kernel`, `attention_query_grad_kernel`, `attention_key_value_grad_kernel` |
| DeltaNet | `deltanet_forward_kernel`, `deltanet_backward_kernel` |
| controller / residual | `controller_forward_kernel`, `controller_backward_kernel`, `residual_mix_forward_kernel`, `residual_mix_single_forward_kernel`, `residual_mix_backward_kernel`, `residual_mix_single_backward_kernel` |
| optimizer | `adamw_kernel`, `grad_stats_kernel` |

BLAS wrappers: `gemm_nn`, `gemm_nt`, `gemm_tn` (row-major views over column-major cuBLAS).
`gemm_tn`'s leading dimension was wrong (`ldb = k` instead of `m`), which corrupts every `AᵀB`
weight gradient when contraction length ≠ output width; fixed in `58c1159`.

### 11.5 DeltaNet on device

- Forward: one lane per **state column**; each lane owns a column of the `d×d` state, so the
  `Sᵀx` read needs no cross-lane exchange. The two per-position gate scalars are reduced with a
  shared-memory tree, not a warp shuffle (the 1M geometry has `head_dim` 16, so a full warp does
  not exist).
- The recurrence is unrolled 8 deep (`d17cd0a`); the state update and output projection are
  fused into one traversal (`5f4e214`).
- Backward double-buffers the state staging: only `S_{pos-1}` is re-read (`c34ee29`).
- Every intermediate `Sₜ` is retained for the adjoint; there is no recomputation.

### 11.6 Attention on device

Forward writes context and the probability row. Backward is three passes:

1. `attention_score_backward_kernel` — dense `[b][head][i][j]` probabilities and softmax
   gradients;
2. `attention_query_grad_kernel` — gather into `dq`;
3. `attention_key_value_grad_kernel` — gather into `dk`/`dv`.

No atomics. The one-pass form had three `atomicAdd`s per key dimension and showed contention, not
arithmetic: `abwd` grew 3.2× when the batch grew 1.875×.

### 11.7 Memory and the arena

`arena_bytes` is a per-step scratch budget, reset every step. The dominant term is the DeltaNet
adjoint history:

```
batch · delta_heads · sequence · head_dim² · 4 bytes   per DeltaNet layer
```

At 600M, batch 2 × seq 32: `2·20·32·4096·4 = 20,971,520 B = 20 MiB` per layer, 360 MiB across
18 layers. At 6M, batch 16 × seq 128: 64 MiB per layer, 320 MiB across 5. When the arena is
exhausted the trainer reports the exact `--arena-mb` that would fit instead of spilling to host.

### 11.8 Profiling

`--profile` sets `profile_sections`, which synchronises at each boundary and fills `CudaProfile`:
`clear_gradients, engram_and_embedding, deltanet_forward, attention_forward, head, tail_backward,
deltanet_backward, attention_backward, embedding_backward, gradient_norm, optimizer`. It costs a
few ms per step and is a diagnostic, not a run mode.

---

## 12. Data and tokenization

### 12.1 Byte tokenizer

`ByteTokenizer`: id = byte value, vocabulary 256, exact round trip for arbitrary UTF-8 (including
invalid sequences). Used when no learned-tokenizer blob is supplied.

### 12.2 BPE

`BpeTokenizer` (`include/chimera/data/bpe.hpp`):

- ids 0–255 are raw bytes; merge `i` introduces id `256+i`;
- encoding applies the **lowest-ranked** available merge repeatedly, which is deterministic and
  guarantees `decode(encode(x)) == x`;
- `max_vocabulary_size = 65536`;
- `RankTable` is an open-addressed flat table (`uint64` key + `uint32` value) — the node-based
  `unordered_map` it replaced was a cache miss per symbol.

Two training algorithms:

| Method | Algorithm | Complexity |
|---|---|---|
| `word` (default) | pre-tokenize into unique words (optional leading space + non-whitespace run); count pairs weighted by frequency; merges never cross word boundaries | O(unique words × length × merges) |
| `stream` | rescan the whole symbol sequence per merge | O(text × merges) |

Both round-trip exactly. The tables differ on corpora with spaces; that is expected, not a bug.

`tokens_avoid(byte)` reports whether any learned token contains a byte. Newline is used by
`TextCorpus` to cut parallel encoding; this is **exact** only because no learned token contains a
newline, which is asserted before the parallel path is taken.

### 12.2b ByteGram (port of the owner's ByteLevelTokenizer)

`ByteGramTokenizer` (`include/chimera/data/bytegram.hpp`), commit `52d0934`. Two CPU training modes;
both produce blobs that the CPU and CUDA trainers load through `--tokenizer`.

- ids 0–255 are raw bytes; learned pieces start at 256, maximum vocabulary 65,536.
- Encoding is greedy longest match over a sparse byte trie, so `decode(encode(x)) == x` for arbitrary
  bytes, including invalid UTF-8. Case, `<unk>`, `@-@` and newlines are preserved; the Python
  script's corpus cleaning (lowercase, strip markers, normalise en dash) is deliberately **not**
  applied — it is a data-pipeline decision, and lowercasing is lossy.
- `bytegram` scores every 2–6-byte n-gram by `count × log(length)`, keeps the best
  `(wanted·8+4)/5` candidates in a bounded min-heap, then re-segments the corpus with those
  candidates and reranks by **realized savings** `hits × (length − 1)`. The rerank is required:
  overlapping n-grams have high raw counts but lose every longest match to a longer neighbour.
- `bytegram-word` takes unique words (the same pre-tokenizer as BPE `word`), learns stems up to 16
  bytes, gives up to half the budget to frequent whole words and the rest to realized savings,
  re-segmenting after each group of at most 128 additions.
- Tie-breaks are deterministic: higher score, longer piece, earlier first occurrence.
- Blob: `chimera-bytegram <1|2>` then a piece count and one piece per line — version 1 packs the
  bytes big-endian into a decimal integer, version 2 writes hex. `LearnedTokenizer::from_blob`
  dispatches on the prefix (`chimera-bytegram` vs BPE); malformed blobs throw `invalid_argument`.

Measured locally on TinyStories (2 MiB train, 2 MiB held-out, vocabulary 4,096):

| Method | Train time | Held-out bytes/token |
|---|---:|---:|
| `bytegram-word` | 0.30 s | 4.4509 |
| BPE `word` | 6.70 s | 4.3421 |
| `bytegram` | 0.71 s | 4.0664 |

GPU training of ByteGram vocabularies is **not implemented**; the tokenizer trainer is CPU-only.
The resulting blob is accepted by both trainers and by `chimera_generate`.

### 12.3 Corpus

`TextCorpus`:

- `from_file(path)` — byte tokenized;
- `from_file(path, tokenizer)` — tokenized by a `LearnedTokenizer` (BPE or ByteGram);
- `from_file_cached(path, tokenizer, stride, cache)` — ids cached at `cache` with a header
  (magic + tokenizer hash + source byte count); a mismatch or truncation re-encodes and rewrites;
- `window(example, length)` — up to `length+1` ids, truncated at EOF;
- `next_batch(corpus, cursor, batch, length)` — cursor-compatible loader; `cursor.example` is the
  resumable position.

Parallel corpus encoding cuts at newlines and runs on all cores. Measured on the rented box:
45,845,582 BPE tokens from 200,278,016 bytes, 4.36892 bytes/token.

### 12.4 Synthetic and shards

- `synthetic.cpp` — deterministic synthetic corpus for tests and smoke runs.
- `TokenShard` — 32-byte header (`CTOK`, version 1, encoding 1, count, vocabulary, reserved,
  FNV-1a checksum) + int32 ids, memory-mapped read-only.
- `TokenDataset` — fixed-length windows over one or more shards, oversampling weights,
  validation split, deterministic shuffle. **Library only**; both CLIs accept raw `--shard` CTOK
  files, but not `TokenDataset` mixtures or its validation split.

### 12.5 GPU tokenizer constraints

The GPU BPE histogram is dense `vocab × vocab` counters. At vocab 4096 that is 67 MB; above 4096 it
exceeds 1 GB, so the GPU path **falls back to the CPU trainer** for larger vocabularies. The
`chimera_bpe_gpu` CLI documents "max 4096 on GPU". This matters for the 600M model, whose
vocabulary is 64,000: a 64k tokenizer can only be trained on the host with the current kernels.
ByteGram has no GPU trainer at all; its CPU trainer supports the full 65,536-token range, so it is
the viable route to a 64k vocabulary today.

Measured on the Titan X: 32 MB, vocab 4096, `word` method, 2.45 s GPU vs 43.38 s CPU, blobs
byte-identical, `round trip : exact`.

---

## 13. Checkpoints

`include/chimera/checkpoint/checkpoint.hpp`, `src/checkpoint/checkpoint.cpp`.

Format: magic `CHMKPKT1`, version 2, length-prefixed JSON, named FP32 tensors, AdamW moments,
step, data position, seed, tokens seen, skipped steps, tokenizer blob, trailer with byte count
and magic. Version 1 files load (they carry no counters or tokenizer).

Write protocol: `path.tmp` → flush → replace `path`, keeping `path.bak` until the replacement
succeeds. A reader therefore never sees a torn file.

Concurrency: `<checkpoint>.lock` holds a pid; a second trainer refuses to start. A writer refuses
to replace a checkpoint whose recorded `stored_step` is ahead of its own optimizer step. Stale
locks from dead pids are detected.

Not in the format, and documented as such: RNG state, quantized payloads, optimizer
hyperparameters, schedule state (recomputed from the absolute step), data-loader shuffle state.

---

## 14. Quantization

`include/chimera/quantization/quantize.hpp`, `src/quantization/quantize.cpp`.

- `QuantizedMatrix`: int8/int4/int2 storage, symmetric (scale) or asymmetric (scale + zero point),
  per-tensor / per-channel / per-group along rows.
- `quantize`, `dequantize`, `relative_error`, `matmul` (dequantize then dense), `matmul_fused`
  (decode on the fly, reference cross-check).
- `QuantizedVector`: one scale per vector, int8/int4, for a KV row or a recurrent-state row.

**Status:** operator and codec are implemented and tested. They are **not** wired into `Linear`,
the KV cache or the model loader. There is no quantized checkpoint and no quantized generation
path. Do not describe the engine as running int8 weights.

FP32 is the only compute precision anywhere.

---

## 15. Inference and generation

### 15.1 Library sampler

`chimera::inference::Sampler` supports temperature, top-k, top-p, repetition penalty, frequency
and presence penalties with a window, and a seeded RNG. `truncate_at_stop` handles stop strings.

**Status:** implemented and unit-tested, but **`chimera_generate` does not use it**. The CLI has
its own temperature + top-k sampler (rewritten as a k-element min-heap in `b486391`). Top-p and
the penalty family are therefore library-only today.

### 15.2 `chimera_generate`

```
--model path --checkpoint path [--prompt text | --prompt-file path]
[--tokens N] [--temperature F] [--top-k N] [--seed N]
[--kv-capacity N] [--tokenizer path] [--profile]
```

Behaviour:

- loads the checkpoint, rebuilds the model from the embedded JSON, restores parameters;
- uses the checkpoint's tokenizer blob; an explicit `--tokenizer` must be **byte-identical** to it
  or the tool refuses, so ids are never silently reinterpreted;
- prefill loop, then one `forward_step` + `project_logits` per generated token;
- stdout is flushed per token **only when it is a terminal**; when redirected, the reported rate
  is compute, not console;
- exit line: wall time, tokens/s, absolute position, KV evictions, forward+head ms/token and
  decode tok/s;
- `--profile`: per-layer and per-token split of `norm1, gates1, mixer, norm2, ffn, gates2, mix`.

`--kv-capacity` extends decoding past the trained context; the tool prints that this is
extrapolation. Evictions are counted and reported.

### 15.3 Measured decode (6M, CPU, FP32)

Same checkpoint (`run.ckpt`, byte-level 6M), 12-core workstation:

| Change | tok/s | ms/token |
|---|---:|---:|
| baseline before `d17cd0a` | ~105 | 9.5 |
| `d17cd0a` + fused kernels | ~180 | 5.5 |
| `b486391` (team matvec, RMSNorm, heap top-k) | **345–480** | **2.1–2.9** |

The spread is real and reproducible: identical commands alternate between ~350 and ~470 tok/s,
which matches the `SliceTeam` spin/park state and host frequency scaling. Report a range, not a
single best run.

Profile at 6M, per token across 6 layers: mixer 0.9 ms, FFN 1.0 ms, norms/gates <0.05 ms, head
~0.18 ms. Weight bytes per token: 24.36 MB, so 2.2 ms/token is ~11 GB/s effective — the step is
memory-bandwidth bound on one socket.

---

## 16. Tool reference (complete flags)

| Tool | Flags |
|---|---|
| `chimera_train` | `--model --steps --batch --sequence --accum --lr --lr-schedule --lr-min --warmup --weight-decay --clip --alphabet --seed --log-interval --data --tokenizer --checkpoint --checkpoint-every --parameter-budget-mb --dry-run --save --resume` |
| `chimera_generate` | `--model --checkpoint --prompt --prompt-file --tokens --temperature --top-k --seed --kv-capacity --tokenizer --profile` |
| `chimera_bpe` | `--input` (repeatable) `--vocab --output --limit-bytes --method word\|stream\|bytegram\|bytegram-word` |
| `chimera_bpe_gpu` | `--input --output --vocab --limit-bytes --method --backend auto\|cpu\|gpu --verify --phases` |
| `chimera_gpu_train` | `--model --data --tokenizer --shard --shard-weight --devices --replicate --micro-batch --vram-mb --ram-mb --activations --checkpoint-dtype --auto-offload --offload-optimizer --offload-weights --moments-int8 --batch --sequence --steps --lr --schedule --warmup --min-lr --weight-decay --clip --seed --checkpoint --checkpoint-every --report-every --resume --save --check --profile --arena-mb --memory-detail` |
| `chimera_gpu_probe` | none (device query + kernel PASS/FAIL + GFLOP/s) |
| `chimera_cpu_bench` | positional `[matrix_size] [samples] [threads]` (defaults 384, 7, hardware) |

`chimera_gpu_train --check` exits 0 on PASS, 3 on FAIL. `--steps` is the total step to stop at,
so a resume with a larger value continues rather than restarts. `--report-every N` sets the log
interval. `<checkpoint>.lock` prevents two trainers on one file. `--devices 0,1` defaults to layer
sharding; `--replicate` switches to data-parallel (full model per GPU, batch split, all-reduce)
when the model fits one card. The two modes share the optimizer, scheduler, checkpoint and
`--check` code paths.

---

## 17. Verification strategy

### 17.1 Test suite

`tests/test_main.cpp`, no framework, 2,128 checks, 0 failures at `52d0934`. The 28 test functions,
in file order:

```
1  tensor_storage_and_views             15 nonfinite_training_batch_discards_accumulation_group
2  elementwise_and_reductions           16 training_overfits_tiny_batch
3  softmax                              17 checkpoint_roundtrip_and_resume
4  rms_norm                             18 adamw_update_algebra
5  matrix_multiplication                19 autograd_and_adamw_training
6  model_configuration_and_parameter_ledger  20 attention_selection_and_kv_cache
7  engram_lookup_reference              21 cached_decode_matches_full_forward
8  deltanet_streaming_state             22 byte_tokenizer_and_text_corpus
9  deltanet_against_scalar_reference    23 bpe_tokenizer
10 attention_causality_and_model_forward  24 checkpoint_counters_and_tokenizer
11 autograd_finite_differences          25 thread_pool
12 trainable_forward_matches_inference  26 token_dataset
13 trainable_gradient_check             27 dtype_encoding
14 learning_rate_schedule_endpoints     28 quantization
```

The decode-past-context guarantee (commit `e5b4729`) is asserted inside
`test_cached_decode_matches_full_forward`, not as a separate function. The BPE work (word method,
blob round trip, corpus cache) lives inside `test_bpe_tokenizer` and
`test_byte_tokenizer_and_text_corpus`.

The `matrix_multiplication` test now includes an exact assertion that column-sliced row-vector
matmul equals plain dot products, because that path is every decode step.

### 17.2 What the tests pin

- ledger arithmetic vs instantiated registry;
- DeltaNet recurrence vs an independent scalar implementation;
- Engram hashes vs an independent reference;
- attention causality (a future token cannot change an earlier output);
- cached decode == full forward;
- checkpoint corruption/truncation rejection;
- AdamW algebra;
- BPE round trip for arbitrary bytes, both methods, blob round trip, cache invalidation;
- quantized matmul vs the fused reference.

### 17.3 CPU-vs-GPU gate

`chimera_gpu_train --check`:

1. build the CPU tape model and the device trainer from the same seed;
2. one batch, identical ids and targets;
3. CPU step (forward + backward, no update) and GPU `gradients_for`;
4. compare loss and **every** parameter tensor.

Gate: loss relative error ≤ 2e-3; each tensor within 2e-3 relative **or** 1e-4 absolute.
FP32 summation order differs, so exact equality is not the bar.

Measured results:

| Card | Geometry / batch | Loss rel. err | Worst gradient | Verdict |
|---|---|---:|---|---|
| GTX 1080 sm_61 | 6M, batch 2 × 32 | 1.1e-7 | `token_embedding`, max abs 3.99e-6, rel 1.04e-5 | PASS |
| Titan X sm_61 | 6M, batch 2 × 32 | 0.0 | rel 2.2e-6 | PASS |

### 17.4 Host emulator

The workstation has no `nvcc`. To gate kernel algebra locally, the device sources are compiled
as single-threaded host C++ against a faithful column-major SGEMM, then diffed against the tape.
On the 1M geometry the loss matched to all printed digits and the worst gradient error was 6e-6
at batch 1×5, 2×8 and 2×12 with a padded row.

This found the `gemm_tn` leading-dimension bug that a type check could not. It is **not** a
substitute for `--check` on the card, and its timings mean nothing.

### 17.5 Probe

`chimera_gpu_probe` runs each kernel against a host reference and prints PASS/FAIL plus GFLOP/s.
On the GTX 1080: matmul 256³ 1,376.7 GFLOP/s, 1280×3712×1280 6,110.4 GFLOP/s,
1280³ 5,960.1 GFLOP/s; softmax/RMSNorm/SiLU/sum all PASS.

---

## 18. Performance requirements and measurement practice

### 18.1 What must be measured, not assumed

Every optimisation claim in the README is a measured number on named hardware. The practice:

- CPU changes: `chimera_generate` forward+head line, repeated runs, report the range.
- GPU changes: `--profile` section split, same shape before/after.
- BPE changes: wall time plus `--verify` byte comparison.
- Any arithmetic change: `--check` before timing is trusted.

### 18.2 Baseline targets

| Metric | Value | Status |
|---|---:|---|
| CPU decode 6M | 345–480 tok/s | measured |
| CPU decode 660M | 3–6 tok/s | **calculated**, never measured |
| GPU training 6M (GTX 1080) | 27,750 tok/s batch 10 | measured |
| GPU training 6M (Titan X) | 16.13 steps/s ≈ 33.0 ktok/s, batch 16 | measured |
| GPU training 6M (2× GTX 1080) | 17.66–18.2 steps/s, 2,418–2,485 tok/s, batch 4 × 32 | measured |
| GPU 600M step, batch 1 × 4, moments in RAM | 0.31 steps/s (fwd 26–28 ms, bwd 0.31–0.34 s, opt 2.88 s) | measured |
| 600M `--check`, one GTX 1080 | PASS, loss rel 8e-8, worst grad rel 3.4e-5, batch 1 × 4 | measured |
| GPU BPE 32 MB / vocab 4096 | 2.45 s | measured |
| CPU BPE 32 MB / vocab 4096 | 43.38 s | measured |
| 6M pretrain 30k steps | ~1,860 s (~31 min) at 16.13 steps/s; last progress line 28,500 steps in 1,766 s | measured |

### 18.3 Known bottlenecks

- CPU decode: memory bandwidth. 24.36 MB per token at ~11 GB/s. Further gains require reading
  fewer bytes (quantization) or batching, not faster arithmetic.
- GPU training: DeltaNet backward dominated every profile; after the three rewrites it remains
  the largest section. Attention backward was 21% at the last measured shape.
- 600M training: 16·N = 9.84 GiB of state before activations. It fits an 8 GiB card only with
  moment (and optionally weight) offload to pinned host RAM, and fits two cards through `--devices`.
  BF16 compute does not exist.

---

## 19. What the owner asked for that does not exist

Stated plainly so no one plans against a fiction:

1. **GPU inference.** No decode kernels. `chimera_generate` is CPU FP32 only. A CUDA forward
   exists inside the trainer (training shapes, retained history), not as an inference path.
2. **Batched / continuous inference.** One sequence per process.
3. **Paged or quantized KV cache.** FP32 ring buffer only.
4. **Quantized model execution.** Operators exist; nothing loads or runs a quantized model.
5. **HTTP / OpenAI-compatible API, Python client.** Nothing.
6. **AMD GPUs.** Nothing, not even a HIP build file.
7. **BF16 / FP16 / TF32 compute.** Replay storage may be fp16/bf16 and host moments may be int8;
   arithmetic is FP32.
8. **Multi-node distributed training or ZeRO.** Single-host GPU sharding exists (`--devices`);
   there is no NCCL, no parameter server and no cross-machine path.
9. **Tokenizer training above vocab 4096 on GPU.** Dense-histogram BPE limit; host fallback.
   ByteGram training is host-only at any size.
10. **BPE/ByteGram encoding on GPU.** Encoding is host-only.
11. **Model serialization other than `CHMKPKT1`.** No safetensors/GGUF export.
12. **Evaluation harness.** No held-out perplexity, no benchmark suite; loss and samples only.
13. **`TokenShard`/`TokenDataset` in the training CLI.** Both CLIs accept `--shard` CTOK files;
    the mixture weights and validation split of `TokenDataset` are still library-only.

Each of these is a candidate milestone, not a hidden feature.

---

## 20. Invariants a contributor must not break

1. **`--check` before any training run.** If a kernel changes arithmetic, run the gate.
2. **No silent fallback that changes results.** Falling back from GPU to CPU is allowed only when
   it is announced; falling back from a requested precision or algorithm is not.
3. **Padding never leaks.** Positions past `valid_lengths[b]` contribute no state update and no
   gradient.
4. **Tied embeddings stay one parameter.** The logits matmul must use `token_embedding` itself
   (`matmul_transpose_b` / `gemm_nt`); adding a second `token_embedding` must throw.
5. **The ledger must equal the registry.** A shape change that is not reflected in both is a bug.
6. **Checkpoint writes are atomic** and never replace a newer step.
7. **One trainer per checkpoint** via the pid lock.
8. **`head_dim ≤ 64` on the device path** until its scratch vectors are widened (the CPU path has
   no such limit).
9. **No warp-synchronous assumptions** in kernels that must run at `head_dim` 16.
10. **FP32 is the only compute precision.** Label any future low-precision path explicitly.
11. **Tests do not depend on timing.** Performance numbers live in the README, not in assertions.
12. **No third-party runtime dependency** is added to `chimera_core`.

---

## 21. Definition of “engine complete”

A defensible v1.0 requires, in order:

1. `--check` PASS on the target card for the geometry being trained (exists);
2. an LR schedule on the GPU trainer (missing);
3. a GPU decode path that matches CPU logits on the same checkpoint (missing);
4. a held-out perplexity number for the 6M model (missing);
5. a 6M run that reaches a loss consistent with its capacity (missing: 4.7 vs ~3.3 expected);
6. a batched server with an OpenAI-compatible surface (missing);
7. quantization wired into `Linear` and the KV cache, gated by `--check` (operators only).

Until then the honest description is: **a verified training engine and a working CPU inference
engine, with a documented list of gaps.**
