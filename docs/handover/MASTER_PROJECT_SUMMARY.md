# Chimera — Master Project Summary

**Status:** living handover document
**Repository:** `C:\Users\PCP-ELEVE\dossier-f217dca2\Chimera` (git, remote pushed)
**Last code state described:** commit `52d0934` (`feat: import ByteGram tokenizer with LearnedTokenizer interface`)
**Document written:** December 2026

This document is the entry point. It states what Chimera is, what exists, what was measured,
what was decided, and what is still open. Every numeric claim is labelled with its source:
a file in the repository, a git commit, or a measurement taken on named hardware.
Where the repository and an earlier document disagree, the disagreement is recorded in
`DECISIONS_AND_OPEN_QUESTIONS.md` rather than smoothed over.

---

## 1. What Chimera is

Chimera is a **hybrid sequence model** for language modelling plus a **native C++ training and
inference engine** written specifically for that model — not a generic LLM runtime with a Chimera
plugin.

Three architectural ideas distinguish it:

1. **DeltaNet as the backbone.** 18 of the 24 layers in the 600M geometry are gated DeltaNet
   layers with a per-head `head_dim × head_dim` recurrent state. They carry long-range information
   with O(1) state per token instead of a growing KV cache.
2. **Sparse GQA attention as the global layer.** 6 of the 24 layers are grouped-query attention
   with RoPE, a 512-token sliding window and four fixed "historical" blocks (positions 0, 16, 32,
   48 × 128 tokens) that give every query a cheap view of the distant past.
3. **Hashed Engram memory.** A separate 64M-parameter table pair (bigram over the last two ids,
   trigram over the last three) is hashed by those token ids, summed, projected to the hidden width
   and mixed into the residual stream through a learned gate. It is content-addressed memory, not
   attention.

The residual stream itself is composed by a **memory controller**: three sigmoid gates per layer
(memory, mixer, feed-forward) scored from one shared vector plus per-layer slopes and biases. It is
evaluated twice per layer — the first two gates from `norm1(x)`, the feed-forward gate from
`norm2(x)` after the mix — so the FFN gate sees the post-mix state.

The model is deliberately small-compute and long-context: the 600M geometry has a 2,048-token
training context and an 8,192-token target context at 660M total parameters.

### Why it is being developed

The engineering goal is a **self-contained C++20 engine** that trains and serves the model with no
Python in the product path and no third-party runtime dependency. Python is allowed only as an
external tool for data preparation on a workstation; it is not part of the engine.

The practical goal is to demonstrate that a model in the 6M–600M range with a hybrid
recurrent/attention design can be trained on rented consumer GPUs and served at interactive speed
on a CPU, with every arithmetic change gated by a CPU-vs-GPU parity check.

---

## 2. Status at a glance

| Area | State | Evidence |
|---|---|---|
| Architecture definition + parameter ledger | **DONE** | `configs/chimera-600m.json`, `src/model/config.cpp`, `src/model/chimera.cpp` |
| Tensor core, views, autograd tape, AdamW, schedules | **DONE** (CPU FP32) | `src/tensor`, `src/autograd`, `src/training`, `src/train/schedule.cpp` |
| CPU forward for all Chimera components | **DONE** | `src/model/*.cpp`, tests `test_attention_causality_and_model_forward` |
| CPU training CLI | **DONE** | `tools/chimera_train.cpp` |
| Byte tokenizer | **DONE** | `src/data/text.cpp` |
| BPE tokenizer, word + stream methods, CPU + GPU | **DONE** (GPU byte-identical on Titan X) | `src/data/bpe.cpp`, `src/data/bpe_cuda.cu`, commit `bad746f` |
| ByteGram tokenizer, `bytegram` and `bytegram-word`, CPU | **DONE**, 4.45 bytes/token at vocab 4096 on held-out TinyStories | `src/data/bytegram.cpp`, commit `52d0934` |
| GPU device-resident trainer | **DONE**, gated by `--check`; 1–2 GPUs, cosine/linear schedule, activation replay, host offload | `src/train/cuda_trainer.cu`, `tools/chimera_gpu_train.cpp`, commits `22d99c4`, `52d0934` |
| CPU streaming generation | **DONE**, 345–480 tok/s at 6M | `tools/chimera_generate.cpp`, commit `b486391` |
| 6M model trained on TinyStories-BPE | **DONE at 30,000 steps**, loss ≈ 4.7–4.9, undertrained | run on Titan X, 1,800 s, see §7 |
| 6M run on TinyStories-ByteGram | **DONE, 129,000 steps**, ~295M tokens (1.0 epoch), loss 1.8–2.2 band, 40 ktok/s on 2× GTX 1080 replicate | `/workspace/data/6m-bytegram.ckpt`, stopped by the user before the 144,200 cosine horizon; step-time history in §7 |
| 6M identity fine-tune | **DONE**, `chimera-141226.ckpt` at step 130,200 | 485-record identity corpus, 1,000 steps, lr 3e-5 constant, 0/22 → 8/22 held-out and 12/22 seen on greedy eval; `docs/sft.md`, D24 |
| 600M GPU parity gate | **DONE, one step PASS** on a single 8 GiB GTX 1080 | `--check` at batch 1 × 4, 5.04 GiB device + 5.04 GiB host, §7 |
| 600M model trained | **NOT STARTED** | no checkpoint exists |
| GPU inference (kernels for forward decode on device) | **NOT IMPLEMENTED** | CUDA path is training-only; `chimera_generate` is CPU FP32 |
| Quantization | **int8 matrix path + tests only**, not wired into model | `src/quantization/quantize.cpp` |
| HTTP / OpenAI-compatible API | **NOT IMPLEMENTED** | — |
| Continuous batching, paged KV, BF16 | **NOT IMPLEMENTED** | — |
| AMD GPU | **NOT IMPLEMENTED, no plan recorded** | — |

Test suite: **2,128 checks, 0 failures** on the last commit (`chimera_tests`, 2,128 checks).

---

## 3. Chronological history (reconstructed from git)

The repository history is the primary evidence. Commit subjects are quoted verbatim.

### Phase 0 — CPU engine first
`65fec62` *"Chimera engine: CPU training/inference stack plus CUDA backend foundation"*,
`f990eb5` (MIT licence, CUDA build docs), `112f8fe` (publish helper).
At this point the tensor core, autograd tape, AdamW, schedules, CPU forward, byte/BPE tokenizers,
checkpoint format and streaming generation existed. The CUDA side was an allocator plus
elementwise kernels — no model layer.

### Phase 1 — CUDA foundation measured on a real card
`08fa135` fixed an allocator SIGSEGV (block sizes tracked host-side). `2605187` recorded probe
results on a **GTX 1080, sm_61**.

### Phase 2 — GPU BPE
`116bde9` added a GPU BPE trainer, `ec43745` recorded results, `4b8f67c` parallelised the rewrite
across every SM, `bbb67cd` fixed array sizing, `c47c774`/`e4de956` fixed warnings.
The `stream` method (whole-corpus scan per merge) is O(text × merges) and was later measured at
**hours** on a 200 MB corpus — this is what hung a run and forced the `word` method.

### Phase 3 — Device-resident training
`d89e59e` *"cuda: device-resident training path with a CPU-vs-GPU step check"* — the `--check`
gate was born here: one step on the CPU tape, one step on the GPU from identical weights, compare
loss and every gradient.
`58c1159` fixed a `gemm_tn` leading-dimension bug and per-row lengths; `98a1d8e` recorded the gate
result on the 1080. `80b885d` added `--profile` (per-section device timings).

### Phase 4 — DeltaNet and attention performance (GTX 1080 → Titan X)
- `ba6c1fa` parallelised DeltaNet over state columns: each lane owns one state column, so the
  per-position `Sᵀx` needs no cross-thread exchange. 2,756 → 22,840 tok/s at batch 10.
- `378d9c8` replaced the lane-0 serial reduction of the two gate scalars with a shared-memory
  tree — the old form issued 2·head_dim² double FMAs predicated off in every lane but one.
- `d4f7ffa` rewrote attention backward as three gather passes with dense `[b][head][i][j]`
  P/W buffers, removing every atomic. Measured **27,750 tok/s** at batch 10 on the 1080.
- `d9f1df4` removed dead state and recorded step time.

### Phase 5 — New box, CUDA 13 trap
A Titan X (Pascal, sm_61) instance shipped with CUDA 13, which **dropped Maxwell/Pascal/Volta
compilation entirely**. `a923d5f` made the CMake arch default depend on the toolkit version
(CUDA ≥ 13 → 75/80/86/89/90/100/120; older → includes 60/61/70). `c9c8a7c` replaced the removed
`clockRate` field with `cudaDeviceGetAttribute`. The real fix was installing CUDA 12.8 on the box
(§7).

### Phase 6 — BPE rework and data path
- `bad746f` added **word-frequency BPE** on CPU and GPU plus `--method word|stream` and
  `--backend auto|cpu|gpu`. GPU word training on 32 MB: **2.45 s vs 43.38 s CPU**, blobs
  byte-identical.
- `8f28bb4` added `--report-every`.
- `26860ed` cached corpus ids (`<corpus>.tokens`), parallelised corpus encoding by cutting at
  newlines (safe because a learned token can never contain a newline — tested), and moved BPE
  link arrays from `size_t` to `uint32`.
- `e5b4729` made the KV cache capacity, not the trained context, the decode limit.

### Phase 7 — Whole-engine CPU optimisation
- `d17cd0a` unrolled the DeltaNet recurrence 8 deep, moved AdamW to fp32 with precomputed
  `1/bias` and float4 loads, replaced the BPE `unordered_map` rank table with an open-addressed
  flat table (same blob byte-for-byte).
- `5f4e214` fused the DeltaNet forward state-update and output projection into one traversal;
  fused the backward adjoint update with the `dk` projection; made the arena-exhausted error name
  the `--arena-mb` value that would fit.
- `c34ee29` double-buffered the DeltaNet backward state staging: only `S_{pos-1}` is re-read, not
  both states, halving global state traffic in the kernel that was 53% of the step.
- `b486391` **2.6× CPU decode** (105 → 345–480 tok/s) via a column-sliced row-vector matvec on a
  custom spin-then-park team, a contiguous RMSNorm fast path (16.3 → 0.9 µs), a k-element heap
  top-k sampler, and terminal-only per-token flush. Added `--profile` to `chimera_generate`.

Each kernel change in Phases 4 and 7 was verified before being committed. The CUDA ones were
verified with a **host emulator** of the kernel code (single-threaded C++ that compiles the same
function bodies) diffed against the CPU autograd tape, because the workstation has no `nvcc`.
The emulator results are real parity results for the same algebra, not GPU timings; GPU timings
come only from the rented box.

### Phase 8 — Multi-GPU trainer, schedule, offload (`22d99c4`)

- `22d99c4` *"Shard CUDA training across GPUs and add memory planning, offload and checkpoint
  replay"*: synchronous data/tensor hybrid across visible GPUs in one process, one checkpoint.
  Layer tensors have one owner; embeddings, Engram, controller and final norm are replicated;
  two staging slots prefetch each layer; gradients stay on every GPU and the owner reduces them
  with bounded transfers. No NCCL.
- Cosine/linear schedules with warmup now exist in the GPU trainer (the CPU schedule code is
  reused; `--schedule`, `--warmup`, `--min-lr`).
- Activation policies `keep`/`recompute`/`host`, AdamW-moment and weight offload to pinned RAM,
  int8 host moments, fp16/bf16 replay storage, `--memory-detail`.
- Checkpoint save/load is streamed one tensor at a time (`save_streamed`/`load_streamed`), so a
  600M checkpoint (~7.38 GiB) never needs a second full copy in RAM.
- Strided CTOK shards are now wired into both training CLIs (`--shard file.ctok --shard-weight F`),
  and the CPU trainer gained `--checkpoint-layers` replay.

### Phase 9 — ByteGram tokenizer import (`52d0934`)

The owner's `StarlightShade15/ByteLevelTokenizer` was ported as a second learned tokenizer:

- `bytegram`: greedy longest-match over 2–6-byte pieces, candidates scored by
  `count × log(length)` and then **reranked by realized savings** (`hits × (length − 1)`) after a
  trial segmentation — the rerank is what stops overlapping n-grams from never winning.
- `bytegram-word`: half the budget for whole word stems (up to 16 bytes), the rest by realized
  savings, with re-segmentation after each group.
- Both use a byte trie, preserve case/newlines/arbitrary bytes, round-trip exactly, and serialize
  to a deterministic blob (`chimera-bytegram 1|2`) that `LearnedTokenizer::from_blob` dispatches.
- The port deliberately does **not** copy the Python corpus cleaning (strip `<unk>`/`@-@`,
  normalise en dash, lowercase ASCII); that is a data-pipeline step, and lowercasing is lossy.
- A candidate-selection bug in the first import was found on the rented box (the heap comparator
  kept the worst candidates, producing 255 arbitrary bigrams and 1.04 bytes/token); fixed, with a
  regression test.

---

## 4. Architecture at a glance (details in `ARCHITECTURE_SPECIFICATION.md`)

**Chimera-600M (configuration v0.2 as supplied by the project owner):**

| Field | Value |
|---|---|
| Layers | 24, pattern `[D,D,D,A] × 6` (18 DeltaNet, 6 sparse GQA) |
| Hidden size | 1280 |
| Vocabulary | 64,000 |
| FFN intermediate | 3712 (SwiGLU) |
| Attention heads | 20 query / 4 KV heads, head_dim 64 |
| DeltaNet heads | 20, head_dim 64, causal depthwise conv kernel 4 |
| Positional encoding | RoPE, theta 10000, on the 6 attention layers only |
| Local attention window | 512 tokens |
| Historical blocks | `[0, 16, 32, 48]` × 128 tokens |
| Context | 2,048 training / 8,192 target |
| Engram | 99,488 × 256 bigram + 149,232 × 256 trigram + 256 × 1280 projection |
| Embeddings | tied input/output |
| Norm | RMSNorm, ε = 1e-5 |
| Activation | SiLU (SwiGLU) |
| **Total parameters** | **660,329,035** (596,329,035 backbone + 64,000,000 Engram) |
| FP32 parameter bytes | 2,641,316,140 (2.46 GiB) |

The ledger is not hand-derived for the document: it is the engine's own instantiated registry —
332 tensors whose sizes sum to exactly 660,329,035, which equals `count_parameters()` and matches
the design ledger in `README.md`. The per-tensor table is in `ARCHITECTURE_SPECIFICATION.md`.

Smaller geometries exist and are the ones actually trained:
`configs/chimera-6m.json` (92 tensors, 6,089,237 parameters) and
`configs/chimera-1m.json` (62 tensors, 1,021,711 parameters). The 6M geometry is the current
training target because it fits an 11 GiB card with a 1 GiB arena at batch 16 × 128.

---

## 5. Engine stack (details in `ENGINEERING_REQUIREMENTS.md`)

```
include/chimera/...             public headers, 25 files
src/core/thread_pool.cpp        persistent pool (parallel_for)
src/tensor/                     shared-storage tensors, views, dtype, rms_norm
src/backend/cpu.cpp             GEMM (blocked, float4, row-vector path, SliceTeam)
src/autograd/tape.cpp           reverse-mode tape, ~307 raw access sites
src/training/optimizer.cpp      AdamW (CPU)
src/model/                      config, linear, sequence_layers, kv_cache, engram, chimera
src/train/                      schedule, ops, trainable_model, trainer
src/data/                       synthetic, text (byte corpus + cache), bpe, bytegram, bpe_cuda.cu
src/checkpoint/checkpoint.cpp   CHMKPKT1 v2 format, checksummed
src/backend/cuda/blas.cu        cuBLAS wrapper + add/scale/SiLU/GELU/sum/softmax/RMSNorm
src/train/cuda_trainer.cu       full device trainer: forward, backward, AdamW, clip, sharding,
                                data-parallel replicas, offload, activation policy, schedules
tools/                          chimera_train, chimera_generate, chimera_bpe,
                                chimera_bpe_gpu, chimera_gpu_train, chimera_gpu_probe
tests/test_main.cpp             2,128 checks, no external framework
```

Design rules that constrain everything:

- **C++20, no third-party runtime dependency.** No Python import, no PyTorch, no ONNX.
- **CUDA 12.x** for Pascal support. CUDA 13 cannot compile sm_60/61/70 at all (proven on the
  rented box: `nvcc fatal : Unsupported gpu architecture 'compute_61'`).
- **No warp-synchronous assumptions.** The DeltaNet gate reduction is a shared-memory tree, not a
  shuffle, because `__shfl_down_sync` is only defined for a full warp and the 1M geometry runs
  head_dim 16.
- **The GPU trainer is a second implementation of the maths, not a backend for the tape.** The
  tape is a closure graph over host tensors; making it device-aware would mean rewriting every raw
  access site. A duplicated path that can be diffed against the tape is the smaller risk — which
  is exactly what `--check` does.
- **No fake implementations.** Anything not implemented is named as not implemented, in the README,
  this document and the engine spec.

---

## 6. Training system (details in `TRAINING_PLAN.md`)

- **Objective:** next-token prediction, cross-entropy with ignored labels for padded positions.
- **Corpus actually used:** TinyStories, single file `stories.txt`, **200,278,016 bytes**, downloaded
  on the rented box.
- **Tokenizer:** BPE vocabulary 4,096 (3,840 merges), word-frequency method, trained on a **32 MB
  sample** (`--limit-bytes 33554432`) — 44.2 s on one CPU core, 2.45 s on the Titan X, blobs
  byte-identical. Result: 4.36892 bytes/token, exact round trip, corpus = 45,845,582 tokens.
  ByteGram is now an alternative: `bytegram-word` at vocab 4,096 reaches **4.4509 bytes/token on
  held-out TinyStories** and trains in 0.27 s on 2 MiB (BPE `word`: 4.3421, 6.70 s; `bytegram`:
  4.0664, 0.53 s). Both blobs load through the same `--tokenizer` flag.
- **GPU trainer:** device-resident parameters, gradients, AdamW moments and activations; one step
  uploads ids/targets and downloads one loss scalar and one gradient-norm scalar. `--devices 0,1`
  layer-shards the model; `--replicate` instead keeps the whole model on every card and splits the
  batch, which is the fast mode when the model fits. With `--offload-optimizer` / `--auto-offload`
  the moments and optionally the layer weights live in pinned host RAM. Measured on two 1080s at
  6M: replicas reach **54.1 ktok/s at global batch 32** (16 rows per card) and 40.9 ktok/s at
  batch 16; one card reaches **36.2 ktok/s at batch 16** (55.4 ms per step), which is **+36%**
  over the same shape before the 2026-12-14 kernel work (templated DeltaNet kernels, staged
  S_pos, fused gradient norm, `float4` attention gathers). The 46 MB all-reduce costs ~9 ms per
  step. Sharding is correct but slow at this size (batch 4 × 32: 17.7–18.2 steps/s) and exists
  for models that do not fit one card. A 600M gate at batch 1 × 4 fits a single 8 GiB card with
  5.04 GiB of moments in RAM; that shape runs at 0.31 steps/s because the offloaded optimizer
  takes 2.88 s of each 3.23 s step.
- **Optimizer:** AdamW, β = (0.9, 0.999), ε = 1e-8, no weight decay in the runs so far (flag
  exists), global-norm clip 1.0.
- **Schedule:** constant/linear/cosine with warmup on both paths. The GPU trainer reuses the CPU
  `ScheduleConfig` and anchors decay to the absolute optimizer step, so a resume continues the
  same curve. The 6M run of record used a constant 3e-4 because the schedule did not exist then.
- **Precision:** FP32 everywhere, devices and host. Checkpoint replay storage can be fp16/bf16
  (weights are still materialised in FP32 on the device), host optimizer moments can be compressed
  to int8 per block; no BF16 compute, no loss scaling.
- **Checkpoints:** every 500 steps, a single `.ckpt` holding config JSON, parameters, AdamW moments,
  step, corpus position, tokens seen and the tokenizer blob. A `<checkpoint>.lock` file holding a
  pid enforces one trainer per checkpoint; `save` refuses to replace a checkpoint whose recorded
  step is ahead.

**Measured 6M run (Titan X, sm_61, 11 GiB):** batch 16 × 128 = 2,048 tokens/step, 30,000 steps,
61.4M tokens ≈ 1.34 epochs. The last progress line before completion recorded 28,500 steps in
1,766 s, i.e. **16.13 steps/s ≈ 33.0 ktok/s**; 30,000 steps at that rate is ~1,860 s (~31 min).
Run notes also quote 1,766 s for 30,000 steps and "35.6 ktok/s", which cannot both be true with
16.13 steps/s — the step-rate derivation is the reliable one. Loss 8.27 → ~4.7–4.9, last 500
steps flat. Samples are English-shaped with sentence and dialogue structure but drift in content.
Conclusion recorded at the time: **undertrained, not broken**; the next run needs a lower LR
and/or more capacity, not more steps at 3e-4.

---

## 7. Hardware and infrastructure (details in `TRAINING_PLAN.md` §infra)

| Machine | Card | Role | Result |
|---|---|---|---|
| Workstation | none (12-core CPU, MinGW-w64 GCC 16.2) | build, tests, CPU benchmarks | 2,128 checks pass; 6M decode 345–480 tok/s |
| Rented #1 | GTX 1080 8 GiB, sm_61, CUDA 12.8 | kernel development, first 6M run | 27,750 tok/s at batch 10 after `d4f7ffa` |
| Rented #2 | **TITAN X (Pascal) 11 GiB, 28 SMs, sm_61**, Ubuntu 24.04, 4 vCPU | BPE + 6M training | BPE 2.45 s; training 16.13 steps/s ≈ 33.0 ktok/s |
| Rented #3 | **2× GTX 1080 8 GiB, sm_61**, Ubuntu 24.04, 4 vCPU, CUDA 12.8 installed from the NVIDIA apt repo (the image ships CUDA 13.0, which cannot build sm_61), 15 GiB RAM | 6M multi-GPU + parity, 600M gate and step timing, kernel profiling | 6M two-GPU `--check` PASS in both modes (shard 9e-8 / 7.2e-6; replicate 1.1e-7 / 2.2e-5); replicate **54.1 ktok/s at batch 32**, 40.9 at batch 16; one card **36.2 ktok/s at batch 16** (+33% from the kernel work); shard 17.66–18.2 steps/s; **600M one-step `--check` PASS** on one GPU (loss rel 8e-8, worst grad 3.7e-5); 600M batch 1 × 4 at 0.31 steps/s with offloaded moments |

Operational facts learned the hard way, recorded so they are not relearned:

- **CUDA 13 on Pascal is a dead end.** No PTX fallback: sm_75 code cannot run on sm_61. Install
  CUDA 12.8 (`cuda-toolkit-12-8`) or rent a Turing/Ampere+ card.
- The provider's bootstrap `apt-get` can hold the dpkg lock for hours. A zombie process
  (`STAT Z`) holds nothing; `dpkg --configure -a` then install.
- `--verify` on a 200 MB corpus was pathological: the old stream trainer is O(text × merges)
  ≈ 768 G hash operations. Use `--method word --limit-bytes 33554432` and verify on that.
- `std::cout` is block-buffered to files; use `stdbuf -oL` or expect bursts.
- `pkill` truncates names at 15 characters — use `pkill -f`.

---

## 8. Decisions that shape the project (full list in `DECISIONS_AND_OPEN_QUESTIONS.md`)

Confirmed, with evidence:

1. **Hybrid DeltaNet + sparse GQA, not pure attention.** `configs/chimera-600m.json` layer pattern.
2. **Engram is factorized** (row of 256 summed from two tables, then 256→1280 projection), not a
   full 1280-wide table pair. Saves 4.98× on Engram parameters.
3. **Tied embeddings.** `config.chimera.tie_word_embeddings = true`; ledger counts the matrix once.
4. **Bias-free projections.** Only norms, controller vectors and gate biases exist.
5. **Three independent sigmoid gates**, not a softmax over components.
6. **GPU trainer is a separate device-resident implementation**, gated by `--check` against the
   CPU tape. Justified in `README.md`.
7. **`--check` is mandatory before any training run.** Gate: loss relative error ≤ 2e-3 and every
   gradient ≤ 2e-3 relative or 1e-4 absolute. Achieved: GTX 1080 6M loss rel 1.1e-7 / worst grad
   rel 1.04e-5; Titan X loss rel 0.0 / 2.2e-6; two-GPU 6M loss rel 9e-8 / 7.2e-6; 600M single-GPU
   loss rel 8e-8 / 3.4e-5 (batch 1 × 4, with host-offloaded moments). The host emulator matched
   the tape to 6e-6 on the 1M geometry.
8. **BPE `word` method is the default**, `stream` is kept as the bit-identical reference.
   ByteGram (`bytegram` / `bytegram-word`) is the second learned tokenizer family.
9. **Corpus ids cached next to the corpus**, keyed by tokenizer hash + source byte count.
10. **Decode limit is the KV cache capacity**, not the trained context; the CLI warns when the
    request exceeds the trained width.
11. **Batch 10 was the measured optimum on the 1080** (batch 15 was 6% slower); the 6M Titan X run
    used batch 16. The multi-GPU run used a global batch of 4 × 32 with one row per GPU per pass.
12. **The 600M correctness gate is a real GPU run, not a narrow subset.** It passes on an 8 GiB
    card with moments in host RAM; a full 600M step fits 15 GiB host + 8 GiB device with offload.

Rejected or superseded:

- **Pure-attention Chimera** (superseded by the hybrid pattern).
- **A device backend for the autograd tape** (rejected: 307 raw access sites; duplicated path +
  parity gate chosen instead).
- **Warp-shuffle gate reduction** (rejected for portability: invalid at head_dim 16).
- **Atomics in attention backward** (rejected after measuring 3.2× growth when batch grew 1.875×).
- **`--verify` on the full corpus** (rejected: hours).
- **CUDA 13 on Pascal** (impossible, not merely slow).

---

## 9. Known risks and unresolved items (full list in `DECISIONS_AND_OPEN_QUESTIONS.md`)

1. **The 6M model is undertrained.** Loss 4.7 at 1.34 epochs. The 6M/4,096-vocab combination may
   be capacity-limited, not schedule-limited. The next experiment (lower LR, 60k steps) was
   proposed but **not run**.
2. **No GPU inference path.** Generation is CPU-only; a 600M decode on CPU is estimated at a few
   tokens/s (see engine spec §memory) and has never been measured.
3. **The 6M flat tail is still unexplained.** The GPU trainer now has cosine/linear schedules, so
   the schedule-vs-capacity experiment can finally be run, but has not been.
4. **600M passes `--check`; it has no training run and only a tiny-batch step time.** Parity and
   throughput were measured at batch 1 × 4 with the moments in host RAM, on one 8 GiB card:
   0.31 steps/s, with 2.88 s of the 3.23 s step spent in the offloaded optimizer. The per-step
   throughput at batch 2 × 32, and the two-GPU 600M plan, are unmeasured. The benchmark matrix
   (6M two-GPU throughput vs global batch and activation policy; BPE vs ByteGram training run) was
   not completed on the rented box.
5. **Engram tables are dense and fully trained**; no sparse optimizer state, no eviction, no
   sharing. At 600M they are 64M parameters of AdamW state (768 MB fp32 incl. moments) — affordable,
   but the tables see few gradients per step and may be undertrained.
6. **Historical-block attention is fixed, not learned, and mostly unreachable.** Blocks
   `{0,16,32,48}` were chosen by hand; with a 512-token window and a 2,048 training context, blocks
   16, 32 and 48 first contribute at t = 2,560 / 4,608 / 6,656, so only block 0 is ever active
   during pretraining. Extending to the 8,192 target context introduces key positions the model
   never trained on. See `DECISIONS_AND_OPEN_QUESTIONS.md` Q15.
7. **No evaluation beyond loss and eyeballed samples.** No held-out perplexity, no benchmark suite.
8. **`docs/architecture.md` is a historical design record** (it predates the CUDA trainer and its
   DeltaNet-adjoint memory figure is 2× the recomputed one). It now carries a banner saying so;
   `ARCHITECTURE_SPECIFICATION.md` is the authority.
9. **`README.md` had stale claims** ("no model layer runs on the GPU", "810 checks", "~50 tok/s"
   used as a decode rate). Corrected in this documentation pass; the measured numbers now match
   the run record.

---

## 10. Where to read what

| Question | Document |
|---|---|
| What is Chimera, what happened, what works | this file |
| Exact tensors, shapes, equations, memory formulas | `ARCHITECTURE_SPECIFICATION.md` |
| What the C++ engine does and how it is built/tested | `ENGINEERING_REQUIREMENTS.md` |
| Data, tokenizer, hyperparameters, hardware, commands | `TRAINING_PLAN.md` |
| What to build next, in what order, with what acceptance test | `ROADMAP.md` |
| What was decided, rejected, assumed, still unknown | `DECISIONS_AND_OPEN_QUESTIONS.md` |

Code entry points, in reading order:

1. `configs/chimera-600m.json` — the geometry.
2. `src/model/config.cpp` — validation and JSON.
3. `src/model/chimera.cpp` — parameter ledger, controller, forward loop.
4. `src/model/sequence_layers.cpp` — DeltaNet and sparse GQA, including the exact key-position set.
5. `src/model/engram.cpp` — hashing and lookup.
6. `src/train/cuda_trainer.cu` — the device trainer (large; start at `deltanet_forward_kernel`).
7. `tools/chimera_gpu_train.cpp` — the `--check` gate.
8. `tests/test_main.cpp` — the invariants the project actually enforces.
