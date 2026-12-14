# Chimera — Decisions and Open Questions

**Purpose:** separate what was decided from what was proposed, what was measured from what was
assumed, and what is still unknown. If a future agent reads only one section, it should read §6
(open questions) and §7 (contradictions).
**Code state:** commit `52d0934`.
**Evidence standard:** a decision is “confirmed” only if it is expressed in a file that the build
or tests depend on. Conversation memory is not evidence; where a claim exists only in conversation
it is marked as such.

Labels used throughout:

| Label | Meaning |
|---|---|
| **CONFIRMED** | implemented and enforced by code/tests/config |
| **PROPOSED** | discussed or documented, not implemented |
| **EXPERIMENTAL** | tried in a run, not adopted as policy |
| **UNVERIFIED** | asserted, never measured or tested |
| **OPEN** | needs a decision; no default should be assumed |
| **SUPERSEDED** | was true, replaced by something else |

---

## 1. Decisions that define the project

### D1 — Chimera is a hybrid DeltaNet + sparse GQA model, not a pure transformer — CONFIRMED

- **Evidence:** `configs/chimera-600m.json` `layer_pattern` is 24 entries of `[D,D,D,A]` repeated
  six times: 18 `deltanet`, 6 `gqa_sparse_attention`. `ChimeraConfig::validate` requires at least
  one of each type.
- **Why:** constant-size recurrent state for 75% of layers (context-independent decode) while six
  attention layers provide exact content lookup over a 512-token window plus four fixed historical
  blocks.
- **Consequence:** the KV cache exists only for the six attention layers (2 KiB per token per
  layer at 600M).

### D2 — The 600M geometry is fixed and exact — CONFIRMED

| Field | Value |
|---|---:|
| Hidden | 1,280 |
| Vocabulary | 64,000 |
| FFN intermediate | 3,712 |
| Layers | 24 (`[D,D,D,A] × 6`) |
| Query / KV heads | 20 / 4 |
| Head dim | 64 |
| DeltaNet heads | 20 |
| DeltaNet conv kernel | 4 |
| Local attention window | 512 |
| Historical blocks | `[0,16,32,48] × 128` |
| Context / target | 2,048 / 8,192 |
| Engram | 99,488×256 + 149,232×256 + 256×1280 |
| Total parameters | **660,329,035** |

- **Evidence:** `configs/chimera-600m.json`; instantiated registry (332 tensors) sums to exactly
  660,329,035 and equals `count_parameters()`.
- **Note:** the model is called “600M” but is 660.3M including Engram; the backbone alone is
  596.3M. Both numbers are correct in their own frame. Prefer “660M total / 596M backbone”.

### D3 — Engram is factorised, not a full-width table pair — CONFIRMED

- **Evidence:** `src/model/engram.cpp`; `engram_factor_size = 256`; two tables of 256-wide rows
  summed element-wise, then a `256 → 1280` projection (`engram.projection`).
- **Why:** a full-width pair would be 4.98× larger — 318,361,600 parameters instead of 64,000,000
  (the two tables plus the 256→1280 projection).
- **Consequence:** the factor sum is a bottleneck by construction; two different bigrams can
  collide into the same 256-vector. The collision rate has never been measured.

### D4 — Embeddings are tied — CONFIRMED

- **Evidence:** `tie_word_embeddings = true`; the ledger counts `token_embedding` once; the logits
  matmul reuses the `token_embedding` parameter (`ops::matmul_transpose_b` on the tape,
  `gemm_nt` on device) rather than adding an output matrix. Duplicate parameter names are
  rejected by `ParameterStore`, so an accidental second embedding cannot be created silently.
- **Consequence:** the output projection is 81.9M parameters that are shared with the input
  lookup. Changing this would change the ledger by +81.9M.

### D5 — Projections are bias-free; only norms, controller vectors and Engram projection exist
besides the matrices — CONFIRMED

- **Evidence:** `Linear` has no bias member; the registry contains `norm1`, `norm2`, `final_norm`,
  `controller.scorer`, `controller.slopes`, `controller.layer_logits`, `engram.projection` and the
  weight matrices only.

### D6 — The controller uses three independent sigmoid gates, not a softmax — CONFIRMED

- **Evidence:** `MemoryController::gates` computes `sigmoid(slope[c] * score + bias[layer][c])`
  per component. There is no normalisation across the three. The layer invokes it twice: g₀/g₁
  from `norm1(x)`, g₂ from `norm2(x_after_mix)`.
- **Consequence:** the gates do not sum to 1; initialisation puts every gate at 0.5, so a fresh
  layer adds `0.5·mixer + 0.5·engram` and `0.5·FFN` to the residual. Whether that is the intended
  scaling is an open question (Q9). The two-call design means the FFN gate sees the post-mix state,
  which is a real architectural choice and should be preserved in any reimplementation.

### D7 — The GPU trainer is a separate device-resident implementation, gated by `--check` —
CONFIRMED

- **Evidence:** `include/chimera/train/cuda_trainer.hpp` states the rationale; `--check` in
  `tools/chimera_gpu_train.cpp` compares loss and every gradient against the CPU tape.
- **Rejected alternative:** making the host autograd tape device-aware. The tape is a closure
  graph over host tensors with ~307 raw access sites; a duplicated path that can be diffed is the
  smaller risk.
- **Consequence:** every arithmetic change must be made twice, and the gate is the only thing
  keeping them equal.

### D8 — `--check` is mandatory before any training run — CONFIRMED (process)

- Gate: loss relative error ≤ 2e-3 and every tensor ≤ 2e-3 relative or 1e-4 absolute.
- Achieved: GTX 1080 1.1e-7 loss rel / 1.04e-5 worst gradient rel; Titan X 0.0 / 2.2e-6;
  two-GPU 6M 9e-8 / 7.2e-6; 600M on one GTX 1080 8e-8 / 3.4e-5 (batch 1 × 4, moments in RAM).
- **Limitation:** the gate proves the device maths matches the tape at one shape. It does not
  prove the run configuration is good, nor that other shapes are covered.

### D9 — BPE `word` method is the default; `stream` is the reference — CONFIRMED

- **Evidence:** `--method word` default in both BPE CLIs; `stream` is documented as
  O(text × merges) and pathological on 200 MB.
- **Measured:** 32 MB, vocab 4096 — 2.45 s GPU vs 43.38 s CPU; blobs byte-identical; round trip
  exact.

### D10 — Corpus token ids are cached beside the corpus — CONFIRMED

- **Evidence:** `TextCorpus::from_file_cached`, `<corpus>.tokens`, header carries tokenizer hash
  and source byte count; mismatch re-encodes and rewrites.
- **Consequence:** changing the tokenizer invalidates the cache automatically; changing the corpus
  in place with the same byte count does **not** (the header has no content hash). This is a
  deliberate speed/safety trade and should be noted before mutating a corpus in place.

### D11 — Decode may run past the trained context, bounded by KV capacity — CONFIRMED

- **Evidence:** commit `e5b4729`; `KvCache` capacity is independent of `context_length`;
  `chimera_generate` prints an extrapolation note and counts evictions.
- **Why:** a ring buffer can hold more slots than the model was trained on; refusing to decode
  would be an artificial limit.
- **Caveat:** output quality beyond the trained context is not evaluated. It is extrapolation, and
  the tool says so.

### D12 — CPU decode uses a private spin-then-park team for the row-vector matvec — CONFIRMED

- **Evidence:** `SliceTeam` in `src/backend/cpu.cpp`; threshold 512 KiB; exact-equality test.
- **Rejected alternative:** the shared `ThreadPool` with `packaged_task` + condition variable,
  measured at ~30 µs per dispatch, which made generation 2× slower (80 vs 180 tok/s).
- **Consequence:** the team is process-global and lives for the process lifetime; it is not the
  general-purpose pool.

### D13 — RMSNorm has a contiguous fast path — CONFIRMED

- **Evidence:** `src/tensor/tensor.cpp`; two linear passes when input and weight are contiguous.
- **Measured:** 16.3 µs → 0.9 µs per call at width 256; called 12 times per token at 6M.

### D14 — Sampler top-k is a k-element heap, not a full sort — CONFIRMED

- **Evidence:** `tools/chimera_generate.cpp::sample_token`; thread-local buffers; double
  accumulation for the softmax over k.
- **Why:** `partial_sort` over 4,096 entries per token allocated two vectors and dominated the
  non-model time.

### D15 — `chimera_generate` flushes per token only when stdout is a terminal — CONFIRMED

- **Evidence:** `is_terminal(stdout)` guard.
- **Why:** when redirected to a file or pipe, per-token flushes cost milliseconds and made the
  reported rate a measurement of the console, not the engine.

### D16 — One trainer per checkpoint, enforced by a pid lock; no overwrite of a newer step —
CONFIRMED

- **Evidence:** `<checkpoint>.lock`; `stored_step` read from the header; save refuses if the file
  is ahead.
- **Why:** two trainers on one file silently interleave and produce a corrupt history; a stale
  writer overwriting a newer checkpoint destroys work.

### D17 — CUDA 12.x is required for Pascal — CONFIRMED

- **Evidence:** CUDA 13 removed Maxwell/Pascal/Volta; `nvcc fatal : Unsupported gpu architecture
  'compute_61'` observed on the rented box; CMake switches the default arch list by toolkit
  version.
- **Consequence:** an image with CUDA 13 on a 1080/Titan X cannot build the engine at all.

### D18 — No warp-synchronous-only designs — CONFIRMED

- **Evidence:** DeltaNet gate scalars reduce through shared memory, not `__shfl_down_sync`, because
  the 1M geometry runs `head_dim` 16 (half a warp); the CUDA trainer's per-row scratch is fixed 64
  wide and it refuses `head_dim > 64`.
- **Consequence:** `head_dim ≤ 64` is a device-path limit until the scratch is widened; the CPU
  path itself accepts any even width.

### D19 — FP32 is the only compute precision — CONFIRMED

- **Evidence:** no BF16/FP16 arithmetic buffers in the trainer; `Tensor` is FP32; checkpoint tensors
  are FP32. Replay storage may be fp16/bf16 and host moments int8; they are converted back to FP32.
- **Consequence:** 16·N bytes of training state; 600M needs host offload or sharding to fit 8 GiB
  cards (D22, D23).

### D20 — Batch 10 was the measured optimum on the GTX 1080 — EXPERIMENTAL

- **Evidence:** 22,840 tok/s at batch 10 vs 21,398 at batch 15 (6% slower), attributed to atomics
  in the old attention backward.
- **Status:** the measurement predates the three-pass backward rewrite. It is **not** evidence for
  the current kernel. Re-sweep before quoting.

### D21 — ByteGram is imported as a second learned tokenizer family — CONFIRMED

- **Evidence:** `ByteGramTokenizer` (`src/data/bytegram.cpp`), `LearnedTokenizer::from_blob`
  dispatch, `test_bytegram_tokenizer`; both trainers and `chimera_generate` accept its blob.
- **Choices:** keep raw bytes (no lowercase/marker stripping); `bytegram` scores 2–6-byte pieces by
  `count × log(length)` and reranks by realized savings; `bytegram-word` adds word-aware pieces up
  to 16 bytes; deterministic tie-breaks; CPU-only trainer, vocabulary up to 65,536.
- **Measured:** held-out TinyStories (2 MiB, vocab 4096): `bytegram-word` 4.4509 bytes/token in
  0.30 s, `bytegram` 4.0664 in 0.71 s, BPE `word` 4.3421 in 6.70 s.

### D22 — Multi-GPU training is single-host and synchronous, with two modes — CONFIRMED

- **Evidence:** `22d99c4` (layer sharding) and the `--replicate` data-parallel mode. One process,
  one checkpoint, no NCCL. Sharding: embeddings/Engram/controller/final norm replicated, layer
  tensors owned by one device, gradients reduced on the owner with bounded transfers. Replicate:
  full model per device, batch split, rank 0 owns AdamW, one contiguous packed all-reduce and
  weight publish per step.
- **Measured, sharding:** 6M two-GPU `--check` PASS (loss rel 9e-8, worst grad 7.2e-6); 60 steps
  at 17.66 steps/s (2,418–2,485 tok/s), batch 4 × 32, micro-batch 1, `--activations recompute`.
  Per-layer peer transfers dominate a small model.
- **Measured, replicate:** 6M two-GPU `--check` PASS (loss rel 1.1e-7, worst grad 2.2e-5);
  **54.1 ktok/s at global batch 32** (16 rows per card) and 40.9 ktok/s at batch 16, against
  42.6 and 31.7 for the same shapes before the kernel work below (1.27×), and 36.2 ktok/s on
  one card at batch 16. The 46 MB all-reduce plus weight publish costs ~9 ms of a ~38 ms step
  at batch 16. Scaling is below 2× because the reduction is not overlapped with the backward.
- **Kernel work, 2026-12-14:** the DeltaNet forward and backward are templated on `head_dim`
  (16/32/64) so their inner loops unroll; the backward stages S_pos in shared memory for
  `head_dim` ≤ 32 (64 would exceed Pascal's 48 KiB per block); the gradient-norm reduction is
  one launch with a shared-memory block reduction; the attention forward and score backward
  read keys and values as `float4` with the row vector in registers, and the DeltaNet backward
  keeps the adjoint column in registers and writes it to shared once per position for the row
  dot. On one card at 6M, batch 16 × 128: **26.6 → 36.2 ktok/s**, step 76.9 → 55.4 ms. The
  DeltaNet backward is instruction-bound, not occupancy-bound: per-token time is flat from
  batch 16 to 64. `--profile` also attributes an attention layer's backward: at that shape
  `abwd` 9.81 ms = score 3.85 + query-gradient 1.85 + key/value 0.49, the remainder being the
  o-projection, the two RoPE passes and the dense scratch zeroing. The key/value pass is
  therefore not worth touching; the score kernel, already 2.6× cheaper after `float4`, at most.

### D23 — Host offload and activation policies are explicit, budgeted options — CONFIRMED

- **Evidence:** `--offload-optimizer`, `--offload-weights`, `--auto-offload`, `--vram-mb`,
  `--ram-mb`, `--activations auto|keep|recompute|host`, `--checkpoint-dtype`, `--moments-int8`.
- **Measured:** 600M one-step `--check` PASS on one 8 GiB GTX 1080 with 5.04 GiB of AdamW moments
  in host RAM (total device 5.04 GiB: 2.52 weights + 2.52 gradients; batch 1 × 4). A two-step run
  took 6.47 s (0.31 steps/s): forward 26–28 ms, backward 0.31–0.34 s, optimizer 2.88 s. The
  optimizer dominates because the moments are in host RAM and the batch is tiny; step time at a
  real training batch is not yet measured. The int8 moments mode is experimental.

### D24 — Identity fine-tuning is a separate corpus and a small, constant-LR run — CONFIRMED

- **Evidence:** `chimera_sft_build --identity-core` generates 485 records (34 intents, 5–8
  question phrasings each, one canonical answer per intent) into
  `data/sft-identity-core/facts-train.txt`. Fine-tuned on the 6M base at step 129,000 with
  `--batch 8 --sequence 64 --lr 3e-5 --schedule constant` for 1,000 steps on one GTX 1080
  (~35 s), saved as `chimera-141226.ckpt` (73 MB, step 130,200).
- **Measured:** `chimera_generate --eval` greedy, fresh state per item, 40-token cap:
  identity held-out phrasings **0/22 → 8/22** contain the answer; training phrasings
  **0/22 → 12/22**; exact match 0/22 on both because expectations are fragments, which is why
  the eval reports containment first. Sample answers on the final checkpoint: name, creator,
  both name meanings ("141226" = base-model training date 14 December 2026; "Chimera" = engine
  name chosen for the purple/dark theme), refusals ("What is the capital of France?" -> "I don't
  know."), "What is 2 + 2?" -> "2 + 2 is 4.", and the ChatGPT trap corrected.
- **Rejected settings, measured:** lr 1e-4, 300 steps -> collapse onto one arithmetic record
  ("88 + 9 is 88." for every question); lr 1e-5 and 3e-5, 400 steps on the first corpus ->
  collapse onto "I am Chimera 141226." for every question. A further 400 steps at lr 2e-5 on
  the core corpus gained 0 on seen and lost 1 on held-out (9 -> 8), so 1,000 steps is the stop.
- **Cost:** story writing degrades at this size (the model continues prompts with a chat record
  rather than prose); rehearsal (`--story-mix`) exists but dilutes the identity signal, and the
  proper fix belongs in the next pretraining mix.
- **Eval template:** `chimera_generate --eval` must prefix the question with `User: ` and append
  `\nAssistant:`, matching every training record. Before this was fixed (commit before 4f0aeb3)
  the numbers measured the template, not the model.
- **Open:** at 6M the binding is mostly surface-form: near phrasings transfer (8/22), distant
  paraphrases do not. Whether prompt masking and the `--schedule-origin` change close any of that
  gap is unmeasured; both are being implemented in the lab branch and need the GPU `--check` gate
  and a fresh eval before adoption.

---

## 2. Rejected or superseded ideas

| Idea | Status | Reason / evidence |
|---|---|---|
| Pure-attention Chimera | **SUPERSEDED** | The hybrid `[D,D,D,A]` pattern is what the config and code implement. A pure-attention variant exists only as conversation history; no config in the tree represents it. |
| Device backend for the autograd tape | **REJECTED** | ~307 raw access sites; duplicated path + `--check` chosen (D7). |
| Warp-shuffle gate reduction | **REJECTED** | Invalid at `head_dim` 16; shared-memory tree used instead (D18). |
| Atomics in attention backward | **REJECTED** | Measured contention: `abwd` grew 3.2× when batch grew 1.875×. Replaced by three dense gather passes. |
| `--verify` on the full 200 MB corpus with `stream` | **REJECTED** | O(text × merges) ≈ 768 G hash operations; hours. Verify on 32 MB with `word`. |
| CUDA 13 on Pascal | **IMPOSSIBLE** | Toolkit dropped the architecture; no PTX fallback. |
| Parallelising decode through `ThreadPool` | **REJECTED** | ~30 µs dispatch; 80 tok/s vs 180 single-threaded. |
| `partial_sort` sampler | **REJECTED** | Allocated and sorted the whole vocabulary per token (D14). |
| Per-token stdout flush when redirected | **REJECTED** | Turned throughput measurement into console measurement (D15). |
| 32-bit `size_t` link arrays in BPE | **SUPERSEDED** | Moved to `uint32` in `26860ed` for cache size. |
| `unordered_map` rank table | **SUPERSEDED** | Open-addressed flat table (`d17cd0a`); blob unchanged. |
| Batch 10 as “the” optimum | **SUPERSEDED** | Predates the attention rewrite (D20). |
| 40 MiB/layer DeltaNet adjoint at 600M | **CORRECTED** | Recompute gives 20 MiB; README fixed. See §7 C1. |

---

## 3. Experimental configurations (tried, not adopted)

| Configuration | What it tested | Result | Adopted? |
|---|---|---|---|
| 6M, byte tokenizer, ~50 tok/s | CPU smoke training | loss ~4.8, no convergence claim | no |
| 6M, BPE 4096, batch 8 × 128 | first GPU training | 7,659 tok/s pre-rewrite | no |
| 6M, batch 10 | batch sweep | 22,840 → 27,750 tok/s after rewrites | yes on the 1080 |
| 6M, batch 15 | larger batch | 6% slower (contention) | no |
| 6M, batch 16 × 128 | the 30k run | 1.34 epochs, loss 4.7–4.9 | the only real run |
| 6M, batch 24 / 32 | larger batch | arena exhausted at 1 GiB | no (untested at 2 GiB) |
| BPE 32 MB slice vs full corpus | tokenizer quality | 4.36892 bytes/token on the full corpus | 32 MB slice |
| BPE `stream` | reference algorithm | hours on 200 MB | only for verification |
| 1M, batch 1×5 / 2×8 / 2×12 | emulator parity | loss matched to printed digits | as a test |
| 2× GTX 1080, 6M, global batch 32 × 128 | two-GPU replication | `--check` PASS; 54.1 ktok/s (was 42.6) | recommended multi-GPU shape |
| 2× GTX 1080, 6M, batch 4 × 32 | two-GPU sharding | `--check` PASS; 17.7–18.2 steps/s, 2,418–2,485 tok/s | layer sharding is for models that do not fit one card |
| 600M, batch 1 × 4, one GTX 1080 | 600M gate with host moments | PASS, loss rel 8e-8, worst grad 3.4e-5 | as the correctness gate |
| TinyStories 2 MiB, vocab 4096 | ByteGram vs BPE | 4.07 / 4.45 vs 4.34 bytes/token; 0.7 / 0.3 s vs 6.7 s | tokenizer candidate |

---

## 4. Unverified assumptions

These are believed but not demonstrated. Do not build a plan that depends on one being true.

| # | Assumption | Why it is unverified |
|---|---|---|
| A1 | A converged 6M model would reach loss ~3.2–3.5 | Extrapolation from model size and corpus; no run has reached it. |
| A2 | 660M CPU decode is 3–6 tok/s | Bandwidth calculation (2.46 GiB at 10–15 GB/s); never measured. |
| A3 | Historical blocks `{0,16,32,48}` are a useful prior | Hand-chosen; never ablated, and three of the four are unreachable at the 2,048 training context (Q15). |
| A4 | The 6M model is capacity-limited rather than schedule-limited | Both explanations fit the flat tail; no experiment separates them. |
| A5 | Batch 16 is near-optimal on the Titan X | Chosen because it fit; no sweep. |
| A6 | The Engram factor width 256 is adequate | No collision or ablation study. |
| A7 | Two epochs of TinyStories is enough for 6M | 1.34 epochs was short; the requirement is unknown. |
| A8 | 600M needs an 11 GiB card | Superseded by measurement: the one-step gate fits an 8 GiB card with moments in host RAM. A training batch may still need more. |
| A9 | The three latest CUDA commits are faster | `22d99c4` has parity and one 100-step timing on two 1080s; `d17cd0a`/`5f4e214`/`c34ee29` were never profiled individually on hardware. |
| A10 | `context_length 64` is the intended training context | The run used 128; the field is not enforced. |
| A11 | Tied embeddings are better than untied at this scale | Chosen for parameter economy; no comparison. |
| A12 | The 4,096 vocabulary is the right size for 6M | Chosen to make BPE fit the GPU path; no sweep. |

---

## 5. Architecture history that cannot be verified from the tree

The repository contains **one** 600M geometry and no version tag. Claims about earlier designs
(“pure attention first”, “changes in model size”, “changes in attention mechanisms”) appear only in
conversation. They are recorded here as **unverifiable history**, not as project facts:

- An earlier pure-attention Chimera is mentioned in conversation; no config, commit or code path
  in the tree implements it.
- Changes in parameter count before the current 660M are not recoverable; the first commit
  (`65fec62`) already contains the current config files.
- “Architecture v0.2” is the owner's label for the current geometry. **No version string exists in
  the code or config**, so the label cannot be cross-checked. `ChimeraConfig::to_json()` serialises
  geometry only.
- Engram integration order (before vs after the mixer, per-layer vs shared) is not documented as a
  decision; the code computes it once per token and every layer gates it. Whether that was chosen
  deliberately or emerged from implementation is unknown.

Anything a future agent needs from that history must be supplied by the owner; it cannot be
reconstructed from the tree.

---

## 6. Open questions — **UNKNOWN — REQUIRES DECISION**

### Q1 — What is the training context length?

`configs/chimera-6m.json` declares `context_length 64`, `target_context_length 128`; the run used
sequence 128. Nothing in the GPU path enforces either value, but `EngramMemory::lookup` on the CPU
path throws when the sequence exceeds `context_length`, so the two paths disagree about whether the
field is a limit. (`chimera_gpu_train --check` works around this by raising the host copy of
`context_length` to the run's sequence; the CPU CLI and `TrainableChimera` still enforce the file.)
Options: set `context_length` to 128 and treat the field as descriptive; or enforce
`sequence ≤ context_length` consistently and retrain at 64. **Decision needed before the next run**,
because it changes the data windows, the attention pattern that is exercised, and whether CPU-vs-GPU
debugging is possible at the chosen shape.

### Q2 — What is the LR schedule for GPU pretraining?

The GPU trainer now supports constant, cosine and linear schedules with warmup (`--schedule`,
`--warmup`, `--min-lr`), anchored to the absolute optimizer step. A cosine decay 3e-4 → 3e-5 with
500 warmup steps is the recommended default (TRAINING_PLAN §6.3), but it is a recommendation, not a
decision, and no run has used it yet. **Blocks the next pretraining experiment only in the sense
that someone must pick the curve.**

### Q3 — Is the 6M flat tail schedule, data or capacity?

No experiment separates them. The recommended sequence is schedule → exposure → capacity, one
variable at a time. Until one is run, any claim about the cause is a guess.

### Q4 — What is the evaluation protocol?

No held-out perplexity, no benchmark suite, no fixed sample set. “Is the model better?” currently
has no numeric answer. **Decision needed:** which validation slice, which metric (loss / bits per
byte / perplexity), how often, and which prompts for qualitative comparison.

### Q5 — What corpus trains the 600M model, and under what licence?

Only TinyStories has been used, and its source URL, snapshot date and licence are not recorded in
the repository. A 600M model needs tens of billions of tokens and document-aware filtering; neither
the data nor the filter exists. **UNKNOWN — REQUIRES DECISION.**

### Q6 — How is the 600M correctness gate run?

Answered by measurement: a real one-step gate on the full geometry passed on one 8 GiB GTX 1080
with a 15 GiB host, batch 1 × 4, and the moments offloaded to RAM. The CPU tape fits because the
gate uses one short sequence. Re-running at the intended training batch and on two GPUs is still a
decision: it changes the measured activation footprint and the step time.

### Q7 — Is a server allowed a third-party HTTP dependency?

The project rule is “no third-party runtime dependency”. A hand-written HTTP/1.1 server is
possible but is real work; a header-only library would be an exception to the rule. **UNKNOWN —
REQUIRES DECISION** before Stage 15.

### Q8 — Should the tokenizer grow beyond 4,096 for the 6M model?

The GPU BPE path caps at 4,096. The 600M config wants 64,000. For 6M, a larger vocabulary would
reduce sequence length per byte but increase the softmax cost and the embedding size. No sweep.
**UNKNOWN.**

### Q9 — Is the controller's 0.5 gate initialisation the intended scaling?

Three independent sigmoids initialise at 0.5, so a fresh block adds half its mixer output and half
its FFN output to the residual. A softmax would distribute 1/3 each; a gate at 1.0 would pass the
full branch. The current choice is implemented but not documented as deliberate. **UNKNOWN.**

### Q10 — Should the Engram tables use sparse optimizer state?

At 600M the tables are 64M parameters; dense AdamW adds 512 MB. Many rows may receive few
gradients per step. Sparse or delayed updates are proposed in the README's “not implemented” list,
but no measurement of row coverage exists. **UNKNOWN.**

### Q11 — Are the historical blocks the right long-range prior?

`{0,16,32,48}` are absolute blocks of 128 tokens, covering 0–127, 2,048–2,175, 4,096–4,223 and
6,144–6,271. They are not contiguous and not relative to the query. Whether this was intended as
strided memory or emerged from a template is not recorded. **UNKNOWN**, and an ablation is cheap
at 6M.

### Q12 — What is the 600M data mixture and curriculum?

Not selected. Sequence length, document packing, and whether to train at 2,048 then extend to
8,192 are all undecided. **UNKNOWN.**

### Q13 — Does the 6M model need weight decay?

The run used 0.0. At this scale decay may be irrelevant or harmful; no comparison. **UNKNOWN.**

### Q14 — Should `context_length` be enforced or removed?

If it stays descriptive, two configs with the same geometry but different `context_length` produce
different checkpoints that behave identically. If it is enforced, the 30k run violated its config.
**UNKNOWN.**

### Q15 — How can the long-range blocks ever be trained?

With `W = 512`, block 16 first contributes at t = 2,560, block 32 at t = 4,608, block 48 at
t = 6,656. The declared training context is 2,048, so during pretraining **only block 0 is ever
active**; three of the four long-range blocks never receive a query. Options:

1. train at 2,048 and extend to 8,192 later (the current implicit plan) — the model then sees key
   positions at fine-tuning time that it never saw in pretraining;
2. train directly at 8,192 (memory and time cost scale with `sequence`);
3. make the blocks relative to the query (for example the four 128-token blocks immediately before
   the local window), which keeps them reachable at any context;
4. remove the blocks and rely on DeltaNet for long range.

This is an architecture decision, not an implementation detail. **UNKNOWN — REQUIRES DECISION.**
The same arithmetic at 6M: block 4 is dead at the declared context 64 and live only for t ≥ 96.

---

## 7. Contradictions found in the tree

These were found while writing the handover. Each is either corrected or recorded; none is left
silent.

### C1 — DeltaNet adjoint memory: 40 MiB vs 20 MiB per 600M layer

- **Where:** `README.md` (original text, §“GPU training: measured step time” notes) said 40 MiB
  per layer / 720 MiB total at batch 2 × 32.
- **Truth:** `2 · 20 · 32 · 64² · 4 = 20,971,520 B = 20 MiB` per layer, 360 MiB across 18. The
  trainer allocates `batch * delta_heads * sequence * state_size` floats, i.e. 20 MiB.
- **Action:** README corrected; `ARCHITECTURE_SPECIFICATION.md` §5.2 records the derivation.
- **Note:** an earlier draft attributed this to `docs/architecture.md`; the text was in
  `README.md`. Corrected.

### C2 — “No CUDA backend” / “no model layer runs on GPU”

- **Where:** `README.md` intro and the `docs/architecture.md` 600M section.
- **Truth:** a full device trainer (`src/train/cuda_trainer.cu`), GPU BPE and GPU CLIs exist and
  were measured on two cards. The statements were true at the commit that wrote them.
- **Action:** both files corrected in place; `docs/architecture.md` also carries a historical
  banner.

### C3 — Test count 810 vs 2,104

- **Where:** `README.md` “Testing” said 810 checks.
- **Truth:** `chimera_tests` prints “Checks: 2104, failures: 0” at `b486391`.
- **Action:** corrected.

### C4 — “~50 tokens/s” presented as a 6M rate

- **Where:** `README.md` “Can the 600M model be trained…” and `docs/architecture.md`.
- **Truth:** ~50 tok/s was a CPU **training** step rate (1M, early), not decode. Current 6M CPU
  decode is 345–480 tok/s.
- **Action:** both corrected; the extrapolation is marked historical.

### C5 — `context_length 64` vs the run at sequence 128

- **Where:** `configs/chimera-6m.json` vs the recorded 6M run command.
- **Truth:** nothing in the GPU trainer validates `sequence ≤ context_length`; the run used 128.
  Worse, the CPU path *does* enforce it in `EngramMemory::lookup`, which throws when the sequence
  exceeds `context_length`. So the CPU tape cannot reproduce the 128-token run on this config,
  while the GPU can — a genuine behavioural difference between the two paths, not a cosmetic one.
  `chimera_gpu_train --check` hides it by raising the host copy of `context_length` to the run's
  sequence; the CPU trainer does not.
- **Action:** recorded as Q1/Q14. Not “fixed” by editing the config, because that would rewrite
  history. Fixing the divergence is a roadmap item (enforce in both paths or in neither).

### C6 — `text.hpp` said “a learned BPE tokenizer is not implemented”

- **Where:** `include/chimera/data/text.hpp`.
- **Truth:** `BpeTokenizer` exists, is tested, and is what the recorded text runs used.
- **Action:** comment corrected.

### C7 — Run arithmetic: 30,000 steps in 1,766 s at 35.6 ktok/s

- **Where:** the 6M run notes (conversation) and `README.md`'s 35.6 ktok/s claim.
- **Truth:** 30,000 × 2,048 / 1,766 = 34.8 ktok/s; but 28,500 steps in 1,766 s is 16.13 steps/s =
  33.0 ktok/s. The two quoted numbers cannot both describe the same interval.
- **Action:** `TRAINING_PLAN.md` §11.2 states the derivation and the likely reading (1,766 s =
  last progress line at 28,500 steps; completion ~1,860 s). Future runs should log step, elapsed
  and tok/s on one line.

### C8 — `docs/architecture.md` milestone text says backward propagation is not part of Milestone 2

- **Where:** `docs/architecture.md` M2 description.
- **Truth:** backward propagation is implemented and tested; it belongs to M3, which the same
  document describes. The M2 sentence is about scope at the time, not a current limitation.
- **Action:** left as history, flagged here.

### C9 — README “batch 10 is the setting to keep”

- **Where:** `README.md` GPU performance section.
- **Truth:** that recommendation is based on a pre-rewrite measurement with atomics. After the
  three-pass backward, the optimum may move.
- **Action:** recorded as D20/SUPERSEDED. Re-sweep before quoting.

### C10 — `Sampler` exists but `chimera_generate` does not use it

- **Where:** `src/inference/sampler.cpp` vs `tools/chimera_generate.cpp`.
- **Truth:** the library supports top-p, repetition/frequency/presence penalties; the CLI
  implements temperature + top-k only.
- **Action:** recorded as a gap in `ENGINEERING_REQUIREMENTS.md` §15.1 and a roadmap item.

### C11 — GPU BPE “max 4096” vs the 64,000-vocabulary model

- **Where:** `tools/chimera_bpe_gpu.cpp` usage text; `configs/chimera-600m.json`.
- **Truth:** the dense `vocab²` histogram cannot exceed 4,096 in the current kernel; the 600M
  tokenizer must be trained on the host or the kernel rewritten.
- **Action:** recorded in TRAINING_PLAN and ROADMAP; not a bug, a limit.

### C12 — README “the checkpoint doesn't store RNG state” vs resume determinism

- **Where:** `include/chimera/checkpoint/checkpoint.hpp` comment.
- **Truth:** the header says it explicitly; resume is deterministic in data position and step
  count, not in sampling. No contradiction, but easy to misread as full determinism.
- **Action:** repeated in TRAINING_PLAN §9.

---

## 8. Numbers that must not be reused without their context

| Number | Context it belongs to |
|---|---|
| 27,750 tok/s | GTX 1080, 6M, batch 10, after `d4f7ffa`, sequence 128 |
| 35.6 ktok/s | disputed derivation; use 33.0 ktok/s from 16.13 steps/s |
| 345–480 tok/s | CPU, 6M, `run.ckpt`, 12-core workstation, forward+head |
| 2.45 s / 43.38 s | BPE, 32 MB, vocab 4096, Titan X / workstation CPU |
| 4.36892 bytes/token | TinyStories 200,278,016 bytes, BPE 4096 word method, 32 MB sample |
| 660,329,035 | total parameters including 64M Engram |
| 596,329,035 | backbone only |
| 9.84 GiB | parameters + gradients + both moments at 660M |
| 1.04e-5 / 2.2e-6 | worst gradient relative error on 1080 / Titan X |
| 16.3 → 0.9 µs | RMSNorm per call, width 256, workstation |
| 105 → 345–480 tok/s | CPU decode before/after `b486391` |
| 18.2 steps/s | 6M, 2× GTX 1080, batch 4 × 32, micro-batch 1, recompute, 100-step run, `22d99c4` |
| 17.66 steps/s / 2,418–2,485 tok/s | same shape, 60-step run; use this range |
| 0.31 steps/s | 600M, one GTX 1080, batch 1 × 4, moments in RAM; optimizer 2.88 s of the 3.23 s step |
| 54.1 / 40.9 ktok/s | 6M replicate on 2× GTX 1080 at global batch 32 / 16, after the kernel work of `a61a597`+`c4fb71e` |
| 36.2 ktok/s | 6M, one GTX 1080, batch 16 × 128, same commit; step 55.4 ms against 76.9 before |
| 46.5 MB / ~9 ms | replicate all-reduce + weight publish per step at 6M, PCIe-staged (no GPUDirect) |
| 9e-8 / 7.2e-6 | two-GPU 6M `--check` loss relative / worst gradient relative |
| 8e-8 / 3.4e-5 | 600M one-step `--check` loss relative / worst gradient relative, batch 1 × 4, one GTX 1080 |
| 5.04 GiB host | 600M AdamW moments offloaded to pinned RAM in the gate |
| 4.4509 / 4.0664 / 4.3421 bytes/token | held-out TinyStories 2 MiB, vocab 4096: `bytegram-word` / `bytegram` / BPE `word` |

---

## 9. Decision log template

When adding a decision, record:

```
### Dn — <one-line decision> — CONFIRMED | PROPOSED | EXPERIMENTAL | OPEN

- Date / commit:
- Evidence: <file, test, measurement>
- Alternatives considered:
- Consequence / cost:
- Revisit when:
```

Rules:

1. A decision without a file, test or recorded measurement is **PROPOSED**, not CONFIRMED.
2. A performance decision must name hardware, shape and date.
3. An architecture change updates the ledger and `ARCHITECTURE_SPECIFICATION.md` in the same
   commit.
4. A reversed decision is moved to §2 with its reason, not deleted.
