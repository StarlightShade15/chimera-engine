# Chimera — Roadmap

**Scope:** the engineering path from the current state to a production-capable Chimera engine, with
deliverables, dependencies, tests, acceptance criteria and blockers for every stage.
**Code state:** commit `52d0934`, tests 2,128 / 0 failures.
**Rule:** a stage is complete only when its acceptance test runs and passes on the target
hardware. A design document is not completion.

---

## 1. Status of the fifteen project stages

| # | Stage | Status | Evidence |
|---|---|---|---|
| 1 | Architecture validation | **DONE** | `ChimeraConfig::validate`, 660,329,035-parameter registry, 4-token CPU forward at 600M |
| 2 | Parameter and tensor verification | **DONE** | analytic ledger == instantiated registry, 332 tensors, tests |
| 3 | Tokenizer implementation | **DONE with limits** | byte + BPE `word`/`stream` on CPU + GPU; ByteGram `bytegram`/`bytegram-word` on CPU; GPU BPE capped at vocab 4096; encode is host-only |
| 4 | Model implementation | **DONE on CPU + device trainer** | all components forward/backward; no inference kernels |
| 5 | Forward-pass correctness | **DONE at 1M/6M/600M** | finite differences, parity gate, causality; 600M one-step `--check` PASS on one 8 GiB GTX 1080 |
| 6 | CPU inference | **DONE** | `chimera_generate`, ~350–480 tok/s at 6M, KV cache, profiling |
| 7 | GPU inference | **NOT STARTED** | no decode kernels; trainer only |
| 8 | Engram implementation | **DONE in training and CPU inference** | hashed lookup, project, gate, scatter-add; GPU decode lookup missing |
| 9 | Hybrid attention implementation | **DONE** | DeltaNet + sparse GQA on both paths; fixed historical blocks |
| 10 | Training pipeline | **DONE for 6M, with gaps** | schedules, sharding, data-parallel replicas, offload, replay on GPU; no validation split, no TokenShard CLI, no BF16 |
| 11 | Small-scale training experiments | **PARTIAL** | one 30k-step 6M run; no ablations; undertrained |
| 12 | Full pretraining | **NOT STARTED** | 600M never trained |
| 13 | Instruction tuning | **NOT STARTED** | no SFT, no chat format, no preference optimisation |
| 14 | Optimization and benchmarking | **ONGOING** | CPU decode 2.6×; 6M one card 35.4 / two cards 54.1 ktok/s; per-commit CUDA profiles still missing |
| 15 | Production-ready inference API | **NOT STARTED** | no HTTP, OpenAI API, batching or client |

The repository's own eight milestones (`docs/architecture.md`) map onto these: M1 tensor core →
stage 1; M2 forward model → stages 4/5/8/9; M3 autodiff/training → stage 10; M4 CUDA → stages 4/10;
M5 hybrid execution → not started; M6 inference → stages 6/7; M7 data/tokenizer → stage 3; M8
production → stage 15.

---

## 2. Stage detail

### Stage 1 — Architecture validation

- **Status:** done.
- **Deliverables:** JSON schema + validation; analytic parameter ledger; geometry constants for
  1M, 6M, 600M.
- **Dependencies:** none.
- **Tests:** `model_configuration_and_parameter_ledger`; rejection of invalid head/width/layer
  combinations; ledger equality with the registry.
- **Acceptance:** every shipped config instantiates; `parameter_count_from_config` equals
  `count_parameters()` to the unit; the 600M forward produces finite output.
- **Blockers:** none.
- **Residual:** the `context_length 64` / run-at-128 mismatch shows validation does not enforce
  the declared context, and the CPU Engram lookup enforces it while the GPU kernel does not.
  Decide and enforce in both paths (Stage 10).

### Stage 2 — Parameter and tensor verification

- **Status:** done.
- **Deliverables:** named registry, deterministic seeded initialisation, per-tensor dump tool,
  shape assertions.
- **Dependencies:** Stage 1.
- **Tests:** ledger test; tied embedding counted once; checkpoint tensor names match the registry.
- **Acceptance:** 332 tensors, 660,329,035 parameters, FP32 bytes 2,641,316,140; 6M 92 tensors /
  6,089,237; 1M 62 tensors / 1,021,711.
- **Blockers:** none.
- **Residual:** no automated check that a checkpoint's tensor set exactly matches a config beyond
  name matching (`load_parameters` keeps initialisation for missing names). A strict mode would be
  a small hardening task.

### Stage 3 — Tokenizer implementation

- **Status:** done, with explicit limits.
- **Deliverables:** byte tokenizer; BPE with `word` and `stream` methods on CPU and GPU; ByteGram
  `bytegram` / `bytegram-word` on CPU; `LearnedTokenizer` dispatch; blob format; corpus cache;
  parallel exact encoding; `tokens_avoid`.
- **Dependencies:** Stage 1 only for vocabulary size.
- **Tests:** `bpe_tokenizer`, `byte_tokenizer_and_text_corpus`, `test_bytegram_tokenizer`; round
  trip of arbitrary bytes; GPU-vs-CPU blob identity on 32 MB; cache invalidation on tokenizer or
  size change; malformed-blob rejection.
- **Acceptance:** `decode(encode(x)) == x` for adversarial byte strings; GPU and CPU learn the
  same table; 200 MB corpus encodes in one pass and reloads from cache in milliseconds.
- **Blockers:** none for vocab ≤ 4096 on GPU or any vocab ≤ 65,536 on the host.
- **Open work:**
  - GPU BPE above vocab 4,096 (dense `vocab²` histogram) — needed for the 600M vocabulary.
  - ByteGram training on the GPU (currently CPU-only; the blob loads on both sides).
  - GPU-side BPE **encoding** (currently host-only).
  - Streaming/incremental encoding for interactive use (currently whole-string).

### Stage 4 — Model implementation

- **Status:** done on CPU and in the device trainer.
- **Deliverables:** `Linear`, `RMSNorm`, `SwiGLU`, `DeltaNetLayer`, `SparseGqaAttention`,
  `EngramMemory`, `MemoryController`, `ChimeraModel` forward; hand-written device kernels.
- **Dependencies:** Stages 1–2.
- **Tests:** forward tests per component; batched vs single-row equality; cached decode vs full
  forward.
- **Acceptance:** 1M and 6M batch forward finite and matched between CPU and the host emulator;
  device trainer parity gate PASS.
- **Blockers:** none for training.
- **Open work:** a device **inference** forward (Stage 7) — the trainer's forward retains history
  and is shaped for training, not decode.

### Stage 5 — Forward-pass correctness

- **Status:** done at 1M, 6M and 600M.
- **Deliverables:** independent scalar references for DeltaNet and Engram; causality test;
  finite-difference gradient check over 32 parameters; CPU-vs-GPU `--check`.
- **Dependencies:** Stage 4.
- **Tests:** `deltanet_against_scalar_reference`, `engram_lookup_reference`,
  `attention_causality_and_model_forward`, `autograd_finite_differences`,
  `trainable_gradient_check`, `--check`.
- **Acceptance:** future tokens cannot change an earlier output; worst gradient error ≤ 2e-3
  relative; 1M loss matches to printed precision.
- **Blockers:** none. The 600M gate ran on a 15 GiB host with the CPU tape and one 8 GiB GTX 1080,
  batch 1 × 4, moments in host RAM.
- **Open work:** re-run the 600M gate at a larger batch and on two GPUs. One 600M step at batch
  1 × 4 is measured (0.31 steps/s, optimizer-dominated); training-batch step time is not.

### Stage 6 — CPU inference

- **Status:** done.
- **Deliverables:** `chimera_generate`; KV cache; sampling; `--profile`; decode past trained
  context.
- **Dependencies:** Stage 4 forward.
- **Tests:** `cached_decode_matches_full_forward`, `attention_selection_and_kv_cache`, exact
  column-sliced matvec test.
- **Acceptance:** CPU decode at 6M ≥ 300 tok/s on the 12-core workstation; generated text matches
  the model's training distribution; no correctness regression when `--kv-capacity` exceeds the
  trained context.
- **Blockers:** none.
- **Open work:**
  - Wire `chimera::inference::Sampler` (top-p, repetition/frequency/presence penalties) into the
    CLI; today it has temperature + top-k only.
  - Batched decode (one sequence per process today).
  - Measure 600M CPU decode; the 3–6 tok/s figure is calculated, not measured.

### Stage 7 — GPU inference

- **Status:** not started. **This is the largest functional gap.**
- **Deliverables:**
  - device-resident decode forward: embedding gather, RMSNorm, SwiGLU, DeltaNet single-token
    recurrence, GQA with KV cache, Engram lookup, controller, tied logits;
  - KV cache on device with the same ring-buffer semantics as `KvCache`;
  - a logits-parity test against the CPU path on an identical checkpoint (tolerance 2e-3);
  - a `chimera_generate_gpu` CLI, or a device flag on `chimera_generate`.
- **Dependencies:** Stage 4 device kernels (reusable), Stage 6 CPU semantics, a GPU on rent.
- **Tests:** token-by-token logits vs CPU for at least 32 steps; greedy decode produces the same
  token sequence as CPU greedy; memory report.
- **Acceptance:** identical greedy output for 64 tokens on 6M; ≥ 5× CPU decode throughput at
  600M-equivalent batch 1 (target to be measured, not assumed).
- **Blockers:** no GPU attached. The trainer's kernels assume `sequence > 1` in several places
  (history staging, attention P/W buffers) and need decode variants, not just reuse.
- **Risk:** this is where a “fake” path is tempting (calling the CPU through a device buffer).
  The parity test is the defence.

### Stage 8 — Engram implementation

- **Status:** done for training and CPU inference.
- **Deliverables:** FNV-1a + splitmix64 hashing; bigram/trigram tables; row sum; 256→1280
  projection; controller gate; scatter-add backward.
- **Dependencies:** Stage 4.
- **Tests:** `engram_lookup_reference` against an independent hash implementation; gradient check.
- **Acceptance:** lookup O(1) in context; table gradients accumulate correctly for repeated ids;
  the same token at different positions uses the same bigram row.
- **Blockers:** none.
- **Open work:**
  - Sparse AdamW state for tables (currently dense: 64M parameters × 2 moments = 512 MB at 600M).
  - Collision statistics: 99,488 rows for a 64k vocabulary means heavy collision; no measurement
    of how much this costs.
  - GPU inference lookup (Stage 7).
  - Whether tables should be frozen or decayed differently — untested.

### Stage 9 — Hybrid attention implementation

- **Status:** done.
- **Deliverables:** DeltaNet with causal depthwise conv and serialisable state; sparse GQA with
  RoPE, local window and historical blocks; key-position construction; three-pass backward.
- **Dependencies:** Stage 4.
- **Tests:** causality; streaming state; scalar reference; `attention_selection_and_kv_cache`.
- **Acceptance:** state is context-length independent; key set never admits a future token;
  backward has no atomics.
- **Blockers:** none.
- **Open work:**
  - Historical blocks `{0,16,32,48}` are hand-chosen, not learned. An ablation (no blocks vs
    fixed blocks vs learned/selected blocks) has never been run.
  - Target context 8,192 has never been exercised; training used 128.
  - Local window 512 at 600M means 1,024 keys per query; no measurement of attention quality vs
    window size.

### Stage 10 — Training pipeline

- **Status:** done for 6M with named gaps.
- **Deliverables:** CPU tape trainer with schedules; device trainer with AdamW, clip, arena,
  checkpointing, lock; BPE/text data path; resume.
- **Dependencies:** Stages 3–5.
- **Tests:** `training_overfits_tiny_batch`, `nonfinite_...`, `adamw_update_algebra`,
  `checkpoint_roundtrip_and_resume`, `--check`, `--dry-run`.
- **Acceptance:** 6M overfits a tiny batch to < 0.3; resume reproduces the same next step; a
  non-finite group is discarded without poisoning weights.
- **Blockers:** none.
- **Open work, in priority order:**
  1. **Validation split and val loss** — blocks any overfit/underfit conclusion.
  2. Enforce `sequence ≤ context_length` or remove the field's ambiguity.
  3. `TokenShard`/`TokenDataset` in the CLI (mixtures, validation).
  4. BF16 with FP32 master weights — prerequisite for 600M on < 24 GiB.
  5. Per-group optimizer settings (Engram vs backbone).
  6. Multi-node data parallel — single-host sharding and `--replicate` exist (`22d99c4` plus the
   replicate commit).
- **Done since the first roadmap draft:** GPU schedules (`--schedule`, `--warmup`, `--min-lr`),
  synchronous 1–2 GPU sharding (`--devices`, `--micro-batch`), host offload and activation
  policies, checkpoint replay, `--checkpoint-layers` on the CPU trainer.

### Stage 11 — Small-scale training experiments

- **Status:** partial.
- **Deliverables:** one 30k-step 6M run; loss curve; samples.
- **Dependencies:** Stage 10.
- **Tests:** none beyond the gate; this is an experiment, not a unit test.
- **Acceptance for the stage:** at least one configuration reaches a loss consistent with its
  capacity and a held-out perplexity is recorded. **Not met:** loss 4.7 vs an estimated 3.2–3.5,
  no validation number.
- **Blockers:** GPU LR schedule, validation split.
- **Next experiments (one variable at a time):**
  1. cosine 3e-4 → 3e-5, 60k steps (schedule);
  2. 6M → 20–30M at the same token budget (capacity);
  3. 4–6 epochs (data exposure);
  4. batch sweep 12/16/20/24 after the attention rewrite;
  5. historical-block ablation.

### Stage 12 — Full pretraining

- **Status:** not started.
- **Deliverables:** a 600M checkpoint, a training log, a held-out perplexity, a model card.
- **Dependencies:** Stages 10 and 11 complete; 64k tokenizer; ≥ 16 GiB card; filtered corpus of
  tens of billions of tokens.
- **Tests:** 600M `--check`; a 100-step smoke run with arena and step-time report.
- **Acceptance:** loss decreases monotonically over the first 1,000 steps; no non-finite skips
  beyond an agreed budget; checkpoint resume works across machines.
- **Blockers:**
  - no BF16 (9.84 GiB of state alone; two-GPU sharding and host offload are the current answer);
  - no 64k tokenizer on GPU (ByteGram trains on the host up to 65,536 ids);
  - no corpus selected;
  - 600M has one `--check` PASS but no step-time measurement.
- **Do not start** before the 6M loss problem is understood. A 600M run that plateaus for the same
  reason wastes the rent.

### Stage 13 — Instruction tuning

- **Status:** not started.
- **Deliverables:** SFT data format, prompt-token loss masking, chat template, evaluation set,
  optional LoRA.
- **Dependencies:** a base model worth tuning (Stage 12 or a strong 6M/30M).
- **Tests:** loss masking correctness (prompt tokens contribute zero gradient); overfit a tiny
  instruction set.
- **Acceptance:** held-out instruction-following accuracy above the base model on a fixed prompt
  set; no regression on raw completion.
- **Blockers:** no base model, no data, no evaluation harness.

### Stage 14 — Optimization and benchmarking

- **Status:** ongoing. This is not a phase; it is a standing requirement.
- **Deliverables:** profiling tools (`--profile` on both paths), benchmarks, measured before/after
  for every change.
- **Dependencies:** a GPU for device timings.
- **Tests:** correctness gates before timing; benchmarks never in assertions.
- **Acceptance:** every arithmetic change passes `--check`; every performance claim names the
  hardware and the shape.
- **Done so far:** CPU decode 105 → 345–480 tok/s (2.6–4.5×); DeltaNet 2.8× on the 1080;
  attention backward atomics removed (27,750 tok/s at batch 10); BPE 17.7× GPU vs CPU; fused and
  double-buffered DeltaNet kernels; 6M on 2× GTX 1080 54.1 ktok/s replicate, 35.4 ktok/s on one card,
  layer-sharded run 17.66–18.2 steps/s;
600M batch 1 × 4 step measured at 0.31 steps/s with offloaded moments.
- **Blockers:** `22d99c4` has parity and one 100-step timing on two 1080s; the three earlier CUDA
  commits (`d17cd0a`, `5f4e214`, `c34ee29`) were never re-profiled individually, so per-section
  before/after numbers for them are still missing. Re-measure on the next card before quoting any
  speedup.
- **Next targets, in order of measured cost:**
  1. DeltaNet backward (largest section in every profile);
  2. attention backward (21% at the last measured shape);
  3. CPU decode memory traffic (quantization, not arithmetic);
  4. BPE corpus encoding (host-only, parallel but not vectorised).

### Stage 15 — Production-ready inference API

- **Status:** not started.
- **Deliverables:** long-running server; OpenAI-compatible `/v1/completions` and
  `/v1/chat/completions`; continuous batching; per-request KV state; streaming SSE; metrics;
  graceful model reload; Python client compatibility.
- **Dependencies:** Stage 7 (GPU inference), Stage 13 (for chat), a batched forward.
- **Tests:** protocol conformance; concurrent requests; cancellation; memory growth under load;
  token-for-token equivalence with the CLI.
- **Acceptance:** N concurrent clients served without cross-talk; p99 latency reported; no
  unbounded memory growth over 24 h.
- **Blockers:** no batched inference, no server code, no HTTP dependency allowed by the current
  “no third-party runtime” rule. A hand-written HTTP/1.1 server or an explicit exception to the
  rule is a decision the owner must make. **UNKNOWN — REQUIRES DECISION.**

---

## 3. Critical path

```
validation split ───→ 6M schedule experiment → capacity experiment → 30M model
                                                                    │
64k tokenizer (host, ByteGram or BPE) ──────────────────────────────┤
BF16 or two-GPU sharding/offload ───────────────────────────────────┤
600M step-time smoke ───────────────────────────────────────────────┴→ 600M pretrain
                                                                       │
GPU decode kernels ─────────────────────────────────────────────→ batched server → API
```

Two independent tracks:

- **Quality:** schedule → validation → capacity → 600M.
- **Serving:** GPU decode → batching → server.

The quality track has the higher information value per hour right now, because the 6M run's flat
tail is unexplained and every larger run inherits the same configuration.

---

## 4. Next ten actions, in order

| # | Action | Size | Acceptance |
|---|---|---|---|
| 1 | ~~Add `--lr-schedule`, `--lr-min`, `--warmup` to `chimera_gpu_train`~~ **DONE** (`--schedule`, `--min-lr`, `--warmup`) | S | `--check` still PASS; a 100-step run with cosine shows a decreasing LR in the log |
| 2 | Add a held-out split and validation loss | S | val loss printed every N steps; deterministic across resume |
| 3 | Re-run 6M with cosine 60k | M | final loss < 4.0 and a downward slope in the last 5k steps |
| 4 | Re-sweep batch 12/16/20/24 with `--arena-mb 2048` | M | a measured optimum on the current kernels |
| 5 | Profile the three earlier CUDA commits at one fixed shape | S | `--profile` before/after; `22d99c4` already has one 100-step timing |
| 6 | Train the 64k tokenizer on the host and record the ratio | M | blob loads; 600M config forward accepts the ids |
| 7 | Wire `inference::Sampler` into `chimera_generate` | S | top-p and penalties exposed on the CLI; greedy unchanged |
| 8 | Implement GPU decode + logits parity test | L | 64 greedy tokens identical to CPU at 6M |
| 9 | ~~Decide the 600M correctness gate~~ **DONE**: full tape + one card, PASS at batch 1 × 4 | S | result recorded in `MASTER_PROJECT_SUMMARY.md` §7 |
| 10 | Fix the documentation drift (`context_length`, stale claims, tokenizer docs) | S | every statement matches the code |

Item 2 is the prerequisite for anything that claims “converged”. Item 8 is the largest single
piece of new code.

---

## 5. Parallel workstreams

These do not block the critical path and can proceed independently:

- **Tokenizer ≥ 4096 on GPU** — sparse histogram or a two-level count.
- **Quantized `Linear`** — wire `QuantizedMatrix` into `Linear`, gate with `--check`, then measure
  CPU decode. This is the only route to a large CPU speedup, because decode is bandwidth-bound.
- **Quantized KV cache** — `QuantizedVector` already exists; the cache needs a codec path and a
  decode test.
- **Docs and config hygiene** — the contradictions listed in
  `DECISIONS_AND_OPEN_QUESTIONS.md`.
- **Engram collision study** — measure duplicate row usage on real ids; decide whether the table
  sizes are right.

---

## 6. Explicitly out of scope until further notice

- AMD/HIP support.
- Multi-node training.
- ONNX/GGUF/safetensors export.
- A plugin system or generic model loader.
- Vision or audio modalities.
- A GUI.

None of these is prohibited; none is planned. Adding one is a scope decision for the owner.

---

## 7. How to update this roadmap

1. A stage moves to **DONE** only when its acceptance test has run on the target hardware and the
   command is recorded.
2. A performance number is added only with hardware, shape and date.
3. A new idea goes under **parallel workstreams** or **out of scope**; it does not displace a
   critical-path item without a written reason.
4. Any change to arithmetic adds “run `--check`” to that item's acceptance criteria.
