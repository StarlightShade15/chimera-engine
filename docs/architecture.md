# Chimera design notes and implementation roadmap

> **Status: historical design record.** This file preserves the original architecture audit and
> milestone plan. It is accurate about the CPU design, but its implementation-status statements
> predate the CUDA work: a device-resident trainer, GPU BPE and a CPU decode optimisation pass
> now exist. For the current state read `docs/handover/MASTER_PROJECT_SUMMARY.md`; for exact
> geometry read `docs/handover/ARCHITECTURE_SPECIFICATION.md`. Where this file and the handover
> documents disagree, the handover documents and the code are authoritative.

This document records the architecture audit, explicit decisions where the brief leaves details open, and implementation status. The CPU FP32 tensor core, the forward CPU model path for the configured Chimera components, a CPU FP32 autograd/training path (backward passes, AdamW, accumulation, clipping, schedules, checkpoints), byte and BPE tokenizers, memory-mapped CTOK token shards, a weighted fixed-window dataset API, a bounded KV cache and streaming generation are implemented and tested. The token-shard dataset API is not integrated into the training CLI. CUDA, hybrid/offloaded execution, quantized caches, inference serving and HTTP APIs remain plans, not claims of implemented support.

## Architecture arithmetic

All matrix projections below are bias-free, matching the supplied estimates. The only parameters beyond these matrices are the specified norms, controller, and residual gates. Tied token input/output embeddings are counted once.

| Component | Calculation | Parameters |
|---|---:|---:|
| Token embedding | 64,000 × 1,280 | 81,920,000 |
| SwiGLU FFN | 24 × (3 × 1,280 × 3,712) | 342,097,920 |
| One DeltaNet block | 5 × 1,280² + 2 × 1,280 × 20 + 3 × 1,280 × 4 | 8,258,560 |
| DeltaNet blocks | 18 × 8,258,560 | 148,654,080 |
| One GQA block | 2 × (1,280²) + 2 × (1,280 × 256) | 3,932,160 |
| GQA blocks | 6 × 3,932,160 | 23,592,960 |
| RMSNorm scales | (24 × 2 + 1) × 1,280 | 62,720 |
| Shared memory controller | 1,280 shared scorer weights + 3 shared gate slopes | 1,283 |
| Per-block residual gate logits | 24 × 3 scalar logits | 72 |
| **Backbone** | Sum above | **596,329,035** |
| Engram tables + projection | 99,488×256 + 149,232×256 + 256×1,280 | **64,000,000** |
| **Combined** | Backbone + Engram | **660,329,035** |

The RMSNorm estimate means two scale vectors in each of the 24 blocks and one final scale vector (49 × 1,280). A mistaken reading as 25 pairs would yield 64,000 and is not used. DeltaNet's 15,360 depthwise-convolution coefficients (3 × 1,280 × kernel 4) are required to reach the given per-layer count. No projection or convolution biases are included. Future additions such as biases, per-head norms, learned RoPE scales, or extra Engram gates must appear in the instantiated-tensor count and explain any delta from this baseline.

The 1,283 memory-controller interpretation is explicit: a shared hidden-size scoring vector and three shared slopes. For hidden vector `x`, `s = dot(w, RMSNorm(x))/sqrt(1280)`. Three per-layer learned base logits `b[l,c]` (72 total) and shared slopes `a[c]` (3 total) produce `g[l,c] = sigmoid(a[c]*s + b[l,c])`, where `c` is memory, sequence mixer, or FFN. This interpretation matches the parameter budget but is a design choice, not specified by the brief.

## Layer order and block pipeline

The brief fixes 18 DeltaNet and 6 GQA blocks but does not specify their order. The initial deterministic schedule is six repetitions of `[DeltaNet, DeltaNet, DeltaNet, GQA]`, giving exactly 18 recurrent and 6 attention blocks. It is serialized as the explicit 24-element `layer_pattern`; it is not inferred or silently changed by implementation code.

For each token position, `E_l` is the shared Engram lookup contribution from its preceding token IDs. A block first applies its first RMSNorm to `h_l`, then its selected sequence operator. The residual integration is `u_l = h_l + g[l,memory] * E_l + g[l,mixer] * M_l`, where `M_l` is exactly the configured DeltaNet or GQA result. The block then applies its second RMSNorm and SwiGLU, followed by `h_(l+1) = u_l + g[l,ffn] * FFN(RMSNorm2(u_l))`. Thus there is no attention operation in a DeltaNet block and no recurrent operation in a GQA block. This extends the conceptual `h + g_e E + g_d D + g_a A` equation with the standard FFN residual. Whether Engram should be injected at every layer or only at selected layers remains a model-quality choice; the initial design uses every layer and shares its table/projection.

## DeltaNet recurrence (specified before implementation)

For input `x_t`, the bias-free projections form `q,k,v,z ∈ R^1280` and per-head beta/decay logits `b,d ∈ R^20`. Apply the causal, learned depthwise convolution to Q/K/V only, then split Q/K/V into 20 heads of width 64. For each batch item and head, the recurrent matrix is `S_t ∈ R^(64×64)` (key-feature rows, value-feature columns). Normalize query and key independently with `x / max(||x||_2, eps)` (eps=1e-6). Let `β_t = sigmoid(b_t)` and `γ_t = sigmoid(d_t)`, where `b_t,d_t` are the per-head beta and decay projection outputs. The gated delta rule is:

```
p_t       = k_t^T S_(t-1)                 # predicted value, row-vector convention
r_t       = v_t - p_t                     # prediction residual
S_t       = γ_t S_(t-1) + β_t k_t r_t     # rank-one delta write after gated decay
 y_t      = q_t^T S_t
 o_t      = W_o( SiLU(z_t) elementwise-multiplied by y_t )
```

Flatten the per-head outputs before elementwise gating with `SiLU(z_t)` and the bias-free O projection. The state starts at zero after reset. This is a mathematically defined, gated online delta-rule memory, not ordinary attention and not a claim to reproduce a particular paper's exact parameterization. The per-head scalar gates are intentionally stated here; alternative per-channel decay or a different gate parameterization would change the model and must be versioned/configured. The Q/K/V causal depthwise convolution has 4 taps, left-zero initial history, and no bias in the baseline parameter ledger. At inference, each sequence retains its 20×64×64 FP32 recurrent matrix and the last three pre-convolution inputs for each of Q/K/V channels. Batched variable-length input updates only valid positions; reset initializes both convolution history and recurrent matrices. Training backward must differentiate through the recurrence and causal convolutions, accumulate in FP32, and be checked against an independent scalar reference and finite differences before it is claimed complete.

## GQA and sparse-selection semantics

For hidden width 1,280, query projection output is 20×64=1,280 and key/value outputs are 4×64=256 each. Queries map to KV heads by `kv_head = query_head / 5`. The initial attention block applies RoPE with theta=10,000 to adjacent even/odd coordinate pairs of Q and K before scaled dot-product attention (`1/sqrt(64)` scale); V is not rotated. The initial mask includes causal tokens in the configured last-512-token window and, if enabled, a configurable set of older blocks. Historical block selection is an interface/configuration policy, not implicitly a fixed universal set: candidate policies will include fixed anchors, recent-block summaries, and caller-selected indices, each tested against exact mask construction. Selection must never admit a future token. The base architecture permits attention cache reuse by explicit sequence identity and position; quantized/paged cache representations are later milestones.

## Engram lookup and collisions

Bigram and trigram entries use the ordered preceding token IDs, with BOS sentinels at sequence starts. Hashing is deterministic and versioned: hash token IDs encoded as unsigned 32-bit little-endian words with a fixed-seed 64-bit FNV-1a pass, then apply the SplitMix64 finalizer; reduce modulo that n-gram table's row count. Bigram and trigram use separate versioned seeds. Multiple n-grams may map to one row; this is intentional parameter sharing, not collision-free key storage. Lookup sums the two 256-wide factors, applies the shared 256×1,280 projection, then a learned scalar/vector gate as configured. For exact 64M parameter parity, the initial gate is the shared controller already counted above rather than extra uncounted table parameters. Sparse gradients coalesce repeated row indices before optimizer updates. Collision telemetry (unique n-grams versus unique rows, per-row hit counts) is required; a later keyed/open-addressing variant would need a new format and explicit memory/parameter accounting.

## Tensor and device abstraction

The public Tensor owns shared storage and carries dtype, device, shape, strides, and storage offset. Views (slice/transpose/broadcast) share storage and can be non-contiguous. Operations dispatch through a backend interface; the implemented arithmetic backend is CPU FP32. The current softmax uses max subtraction; rows of all negative infinity (e.g. fully masked rows) map to zeros, and positive-infinity ties split probability uniformly. Unsupported dtype/device combinations must return a clear error and must not silently cast or copy. Contiguous materialization is explicit. Reductions use FP32 accumulation. CPU kernels have a scalar-correct path; parallel kernels partition independent output ranges using a persistent thread pool. CPU FP32 autograd/training is implemented and tested; CUDA kernels, low-precision arithmetic, and disk-backed tensor storage are not.

## Memory-manager design for later milestones

A central manager will account for allocations by device and category (weights, gradients, optimizer state, activations, KV cache, recurrent state, Engram cache, pinned staging). Requests carry size, alignment, placement preference, lifetime, and evictability. Budget reservation must precede allocation and fail with a diagnostic containing requested/used/reserved bytes. CPU/GPU copies use explicit transfer objects and streams, with prefetch completion tracked before use. The CPU-only milestone uses ordinary owned buffers and does not claim GPU offload. Later policies will choose layer residency using measured peak activation/cache reserves rather than blindly filling VRAM, and disk-backed storage will be opt-in.

## Highest risks

1. DeltaNet recurrence/state convention, convolution history, and gradients must agree exactly between full-sequence training and token-at-a-time inference.
2. GQA historical-block selection, paging/eviction, and variable-length cache offsets are correctness hazards as well as performance concerns.
3. Engram hash collisions and optimizer state can dominate memory/quality; sparse update correctness and table offload need independent benchmarks.
4. A 660M model plus gradients and AdamW moments is far beyond many consumer GPU budgets; CPU/offload behavior must be measured, not assumed.
5. C++ CUDA portability across Windows, Linux, compiler/toolkit versions and BF16 hardware varies; CPU-only builds must remain clean.
6. Autograd through recurrent scans and optimizer/checkpoint recovery are major correctness tasks; compiling alone does not validate training.
7. Full-model parameter construction and training tests are not feasible as the first milestone; use tiny deterministic fixtures and an exact formula ledger before large allocations.

## Milestone roadmap

1. **Core tensor engine (implemented):** CMake, C++20 CPU FP32 tensor/storage/views, broadcast arithmetic, reductions, softmax, RMSNorm, matrix multiplication, thread pool, deterministic tests, CPU GEMM benchmark.
2. **Chimera architecture (forward-only CPU path implemented):** model config JSON validation/serialization, instantiated parameter registry/counter, embeddings/RMSNorm/SwiGLU, documented DeltaNet recurrence and causal sparse GQA, Engram lookup/controller, scalar/reference and forward tests. Backward propagation, tokenizer/vocabulary mapping, production checkpointing, and a streaming ChimeraModel API are not part of this milestone.
3. **Autodiff/training (CPU FP32 implemented):** differentiable composite ops with hand-derived backward passes, whole-model finite-difference gradient checks, causal LM cross-entropy with ignored labels, AdamW with gradient accumulation/clipping and non-finite group recovery, constant/linear/cosine LR schedules with warmup, checksummed checkpoint save/resume, synthetic and text-file training inputs, and the `chimera_train` CLI. Still missing from this milestone: BF16 mixed precision and FP32 master weights, activation checkpointing, sparse Engram optimizer state, per-group optimizer settings, CTOK shard/mixture integration in the CLI, and a validation loop.
4. **CUDA:** optional CMake CUDA target, actual device allocator/kernels, cuBLAS(Lt), mixed precision and numerical agreement tests.
5. **Hybrid execution:** real placement, transfers/prefetch, budget tracking, parameter/activation offload and transfer benchmarks.
6. **Inference:** quantized KV cache/state, sampling, streaming token API, per-sequence state and memory measurements.
7. **Data/tokenizer (partial):** byte/BPE tokenizers, memory-mapped CTOK shards, weighted fixed-window dataset API and resumable positions exist. Integrating token-shard mixtures and validation into the training CLI, and document-boundary-aware packing/sampling remain.
8. **Production:** HTTP/OpenAI API, conversion/checkpoint formats, metrics, profiling and end-to-end benchmarks.

Each milestone must have a runnable demonstration and passing tests before it is considered complete. Performance claims require reproducible benchmark output from the target hardware.

## Milestone 3 implementation: differentiable Chimera and training (CPU FP32)

### Autograd extension point

`Tape::apply(inputs, output, backward)` is the only way composite ops enter the graph. The
backward callback receives the upstream gradient plus one zero-initialised buffer per input; the
tape then accumulates those buffers into the graph. `train::TrainableChimera` wraps an existing
`model::ChimeraModel`, so the training pass uses the *same* parameter objects, tensor names and
initialisation order as the inference pass (one `Tape::variable` per parameter per pass, so a
weight used several times - tied embeddings, shared Engram projection, shared controller -
receives one complete gradient).

### Backward passes

RMSNorm, SwiGLU product and the O/FFN projections reuse the tape's `rms_norm`, `silu`,
`multiply`, `matmul` and `sum` nodes. The new composites are:

- **Causal depthwise convolution:** `y_t = sum_{k<K, k<=t} c_k x_{t-k}`. Gradients are
  `dc_k += sum_t g_t x_{t-k}` and `dx_{t-k} += g_t c_k`; history is zero at each sequence start,
  exactly as in inference.
- **DeltaNet recurrence:** with per-head scalars `β_t = sigmoid(b_t)`, `γ_t = sigmoid(d_t)`,
  normalised `q̂_t`, `k̂_t`, state `S_t = γ_t S_{t-1} + β_t k̂_t (v_t - k̂_t^T S_{t-1})^T`, and
  output `y_t = q̂_t^T S_t`, the adjoint `G_t = dL/dS_t` is propagated backwards as
  `G_t += q̂_t dy_t^T`, then `dγ_t = <G_t, S_{t-1}>`, `dβ_t = k̂_t^T G_t r_t`,
  `dr_t = β_t G_t^T k̂_t`, `dk̂_t = β_t G_t r_t - S_{t-1} dr_t`, `dv_t = dr_t`,
  `G_{t-1} = γ_t G_t - k̂_t dr_t^T`, followed by the derivative of `x / max(||x||, eps)` for the
  queries and keys. The forward states needed by the backward pass are recomputed per
  `(batch, head)` inside the backward pass, so the extra memory is `O(sequence * head_dim^2)` and
  independent of batch size; the cost is one extra forward scan per head.
- **Sparse GQA:** standard softmax-attention backward with
  `ds_j = p_j (g·v_j - sum_m p_m g·v_m)`, accumulating key/value gradients into the shared KV
  head slice. The causal/local/historical key selection is rebuilt in the backward pass with the
  same routine the forward pass uses, so the mask cannot silently diverge.
- **RoPE:** the gradient is rotated by the negated angle (`d_even = g_e cos + g_o sin`,
  `d_odd = -g_e sin + g_o cos`).
- **Engram:** features are `B[row]+T[row]` for hashed rows; the backward pass scatter-adds the
  upstream gradient into only the touched rows (repeated rows accumulate, which is the correct
  sum for shared factors). The gradient buffer for a table is dense, so sparse *optimizer* state
  is still missing.
- **Controller and residual mixing:** the three sigmoid gates, their per-layer offsets, the
  shared slope/scorer vectors and both residual contributions receive gradients analytically
  (`d_gate = g·contribution`, logit derivative `g(1-g)`).

### Training semantics

- Loss is the mean cross-entropy over every non-ignored target token. Padding rows are zeroed by
  `mask_rows`, matching the inference forward, and padded positions never enter attention or the
  recurrence.
- Each `Trainer::accumulate` runs one microbatch: forward, backward, then adds the parameter
  gradients into persistent buffers. When `gradient_accumulation` microbatches are pending, the
  buffers are divided by that count, the global norm is clipped, AdamW steps, and the buffers are
  zeroed.
- A non-finite loss or a non-finite accumulated gradient discards the pending microbatches,
  increments the skipped counter, and reports `skipped_nonfinite` instead of stepping.
- Determinism comes from SplitMix64 parameter initialisation, a deterministic synthetic corpus
  indexed by example number, and single-threaded autograd kernels.

### Checkpoint layout (version 2; version 1 remains readable)

`magic(CHMKPKT1) | u32 version=2 | u64 json length + model JSON | u64 step | u64 data position |
u64 seed | u64 tokens seen | u64 skipped steps | u64 tokenizer length + tokenizer bytes |
u64 tensor count | per tensor: u64 name length, name, u8 dtype, u64 rank, u64 dims, u64 element
count, float32 data | u64 optimizer step | u64 moment count | per parameter: u64 count, first
moments, second moments | u64 FNV-1a checksum | trailing magic`. Version 1 checkpoints omit
`tokens_seen`, `skipped_steps`, and tokenizer bytes; these load with default values. Saving writes
`path.tmp`, flushes and closes it, moves any previous file to `path.bak`, publishes the new file,
then removes the backup. Loading rejects a wrong magic/version, out-of-range counts, shapes whose
product disagrees with the element count, truncated payloads, trailing bytes, and checksum
mismatches. RNG state and quantized payloads are not part of the format. A trainer refuses to
save mid-gradient-accumulation rather than silently dropping pending gradients.

### Verified behaviour

- `tests/test_main.cpp` compares the differentiable forward against the inference forward plus
the tied output embedding (max deviation < 2e-5) and checks 32 parameter entries across every
component with central finite differences (worst deviation 1.8e-4).
- A two-sequence overfit run drops the loss from 2.277 to 0.269 in 150 AdamW steps.
- `configs/chimera-1m.json` (1,021,711 parameters) trains from the uniform baseline
  `ln(1024) = 6.93` to 1.21 in 8 steps at ~320-350 tokens/s on this 12-core CPU, and resumes from
  the checkpoint with identical parameter and optimizer state.
- Remaining limitations: CPU FP32 only (no BF16/FP16, no loss scaling), no activation
  checkpointing (the tape retains every activation), dense Engram/embedding gradients, a single
  optimizer group, no CTOK dataset integration in the training CLI or validation loop, no RNG
  state in checkpoints, and no HTTP API, CUDA, offloading or quantized compute.

## Full Chimera-600M configuration (verified on CPU)

`configs/chimera-600m.json` is the complete brief geometry and is read by the same loader as the
development configs. Its explicit fields are: hidden 1280, vocab 64,000, FFN 3712, context 2048,
target context 8192, 20 DeltaNet heads and 20 query / 4 KV attention heads at head dim 64,
DeltaNet kernel 4, local attention window 512, historical block size 128, Engram
`99,488x256 + 149,232x256 + 256x1280`, and six repetitions of `[D,D,D,A]` for 18 DeltaNet and 6
GQA layers. Historical block selection is a configuration field; the shipped selection is
`{0,16,32,48}`, and the built-in `ChimeraConfig::chimera_600m()` default was aligned to it so
code and config describe one model.

`chimera_train --model configs/chimera-600m.json --dry-run` reports the per-component ledger
without allocating weights and totals **660,329,035** parameters (596,329,035 backbone +
64,000,000 Engram). The model has also been instantiated for real with a 4 GiB budget: the
registry matches the ledger, a 4-token forward pass is finite, and the final RMSNorm output has
RMS 0.999998. FP32 parameter storage is 2.46 GiB; parameters + gradients + both AdamW moments
are 9.84 GiB before activations.

**Correction (this statement was true when written, and is not any more):** there is now a CUDA
backend with a device-resident trainer, and the 6M geometry has trained on rented Pascal cards. At
600M the geometry has still only been forward-executed on the CPU; the practical blocker is that
parameters + gradients + both AdamW moments are 9.84 GiB before activations, so a 16 GiB card is
the realistic minimum and there is no BF16 or sharding path. The CPU extrapolation below describes
the host path only.
