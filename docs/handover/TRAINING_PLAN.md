# Chimera — Training Plan and Run Record

**Scope:** what the model is trained on, how, with which hyperparameters, what was actually run,
what the numbers mean, and what the next run should be. Anything not yet decided is marked
**UNKNOWN — REQUIRES DECISION** or labelled **recommendation**.
**Code state described:** commit `52d0934`, tests 2,128 / 0 failures.
**Evidence:** `README.md` measured sections, `tools/chimera_train.cpp`,
`tools/chimera_gpu_train.cpp`, `src/train/*`, `src/data/*`, `configs/*.json`, and the recorded
run notes for the rented Titan X (reproduced below with their arithmetic checked).

---

## 1. What has actually been trained

| Run | Geometry | Data | Steps | Result | Where |
|---|---|---|---:|---|---|
| CPU smoke | 1M, byte tokenizer | synthetic | 8 | loss 6.93 → 1.21 | workstation |
| CPU text smoke | 6M, byte tokenizer | TinyStories slice | short | ~50 tok/s, loss ~4.8 | workstation |
| **6M BPE pretrain** | **6M, BPE 4096** | **TinyStories 200 MB** | **30,000** | **loss 8.27 → ~4.7–4.9, undertrained** | **Titan X 11 GiB** |
| 600M | 660M | TinyStories (ids) | 0 | one-step `--check` PASS on one 8 GiB GTX 1080 (loss rel 8e-8); never trained | rented #3 |

The only pretraining run of record is the 6M BPE run. Everything else is a smoke test or a parity
gate. No fine-tuning, instruction tuning or preference optimisation has ever been run.

---

## 2. Objective

Causal next-token prediction with mean cross-entropy:

```
L = - (1 / N) Σ_t log softmax(logits_t)[target_t]
```

- Padded positions are ignored (`ignore_index = -1`), so a short final row contributes nothing.
- No label smoothing, no z-loss, no auxiliary losses.
- No dropout anywhere. Regularisation is weight decay only, and the 6M run used **zero** weight
  decay.

The model has no explicit document-boundary token. Sequences are packed windows of a flat token
stream, so a window can straddle two stories. For TinyStories this is tolerable; for a corpus with
strict document boundaries it should be revisited (**UNKNOWN — REQUIRES DECISION**).

---

## 3. Dataset

### 3.1 Dataset used

**TinyStories** — a synthetic corpus of very short children's stories generated with a larger
model. The run used a single file:

```
/workspace/stories.txt     200,278,016 bytes
```

Downloaded on the rented box; the exact source URL and snapshot date were **not recorded**.

- Purpose: a small-vocabulary, syntactically simple corpus that a 6M model can learn structure
  from in minutes, so engine bugs and hyperparameters can be separated from data difficulty.
- Licensing: **UNKNOWN — REQUIRES DECISION.** The repository contains no licence note for the
  corpus. The TinyStories dataset card must be checked before redistribution or commercial use;
  training locally on it is a separate question from shipping derived weights.
- Selection status: **selected and used** for the only real run.

### 3.2 Other datasets

No other dataset is referenced by the repository, the configs, the CLIs or the recorded commands.
If other corpora were discussed outside the tree, that history is not recoverable from the
project files. Treat any specific alternative (web crawl, code, books, instruction data) as
**UNKNOWN — REQUIRES DECISION**, not as a plan.

### 3.3 Filtering and deduplication

**Not implemented.** There is no quality filter, no language ID, no near-duplicate removal, no
benchmark-contamination check, no PII scrub, and no document-boundary tracking.

What does exist:

- `BpeTokenizer::pretokenize_words` deduplicates **words for pair counting**, not documents;
- `TextCorpus` windows the flat token stream, with no notion of documents;
- `TokenDataset` has a validation split and source weights, but it is not wired into either
  trainer (the CLIs accept raw CTOK shards via `--shard`, not this wrapper).

For TinyStories this is acceptable because the corpus is already synthetic and short. For any
real corpus, filtering is a prerequisite, not an optimisation.

---

## 4. Tokenization

### 4.1 The tokenizer that was trained

| Field | Value |
|---|---|
| Algorithm | BPE, `word` method (word-frequency) |
| Backend | GPU on the Titan X |
| Training sample | first 33,554,432 bytes (32 MB) of the corpus |
| Target vocabulary | 4,096 |
| Merges learned | 3,840 |
| Training time | 2.45 s GPU, 43.38 s CPU (measured) |
| Blob identity | GPU and CPU blobs **byte-identical**; round trip exact |
| Result on the full corpus | 45,845,582 tokens |
| Bytes per token | 200,278,016 / 45,845,582 = **4.36892** |

Command used on the box (reconstructed from the recorded flags):

```sh
./build-gpu/chimera_bpe_gpu --input /workspace/stories.txt \
    --vocab 4096 --limit-bytes 33554432 \
    --method word --backend gpu --output /workspace/stories.tok
```

Why 32 MB: the host `word` trainer on the full 200 MB was not the bottleneck (it is linear in
bytes), but the GPU path copies the sample to the device and the 32 MB slice keeps the GPU-side
word table small. The resulting table is stable enough that 4.37 bytes/token over the full corpus
is a sane ratio. Training on 200 MB would produce a slightly different table; no comparison was
recorded.

### 4.2 Corpus encoding and cache

`TextCorpus::from_file_cached` encodes once and writes `<corpus>.tokens` beside the corpus. The
cache header carries a tokenizer hash and the source byte count; a mismatch or truncation
re-encodes and rewrites. Encoding is cut at newlines and run on all cores because no learned
token contains a newline (`tokens_avoid('\n')`), which makes the parallel result **exact**, not
approximate.

Measured: 45,845,582 tokens from a 200 MB corpus; 4.37 bytes/token.

### 4.3 Tokenizer constraints that matter later

- GPU BPE training is capped at **vocabulary 4,096** (dense `vocab²` histogram). Above that it
  falls back to the host trainer. The 600M config uses **64,000**, so its tokenizer must be
  trained on the CPU (or the kernel must change to a sparse histogram).
- ByteGram training is **CPU-only** at any vocabulary up to 65,536, so it is a host-side route to a
  64k tokenizer. The blob it writes loads in both trainers.
- BPE and ByteGram **encoding** is host-only.
- `max_vocabulary_size = 65536` in both learned tokenizers.

### 4.4 ByteGram alternative (ported from ByteLevelTokenizer)

`ByteGramTokenizer` has two CPU modes, both preserving every byte (no corpus cleaning):

| Method | Pieces | Selection | Held-out bytes/token (2 MiB, vocab 4096) |
|---|---|---|---:|
| `bytegram-word` | up to 16 bytes, word-aware | frequent words first, then realized savings | 4.4509 |
| `bytegram` | 2–6 bytes | `count × log(length)`, reranked by realized savings | 4.0664 |
| BPE `word` (reference) | merges | pair frequency | 4.3421 |

Training times on the same 2 MiB: 0.30 s, 0.71 s and 6.70 s respectively, single CPU thread. The
`bytegram` mode compresses best but produces 6-byte pieces; `bytegram-word` pieces are more
word-shaped. Neither has been used for a training run of record yet, and no 64k table has been
trained on the full corpus.

---

## 5. Sequence length and batch geometry

### 5.1 What the run used

```
--sequence 128 --batch 16        → 2,048 tokens per step
```

### 5.2 Configuration mismatch to be aware of

`configs/chimera-6m.json` declares:

```
context_length        64
target_context_length 128
```

The run trained at **128**, i.e. the target context, twice the declared training context. Nothing
in `ChimeraConfig::validate()` or the GPU trainer enforces `sequence ≤ context_length`; the field
is metadata. This is not a crash and not a correctness bug, but it means the config does not
describe the run. Either the field should be raised to 128 or the run should be described as a
target-context run. **Flagged, not silently corrected.**

### 5.3 Attention pattern actually exercised

At 6M: `local_attention_window = 32`, `historical_block_size = 16`,
`historical_attention_blocks = [0, 4]`.

- Local window covers `t-31 … t`.
- Block 0 covers positions 0–15; it contributes once `t ≥ 32`.
- Block 4 covers positions 64–79; it contributes once `t ≥ 96`.

So at sequence 128 both historical blocks are exercised for part of the sequence. At sequence 64
(half the run's width) block 4 would never apply. The run did train the sparse path, but only on
the last quarter of each row for block 4. If the sparse pattern is meant to matter, the next run
should use a longer sequence (256 or 512) so every block is in play for most positions.

### 5.4 Batch-size history

| Card | Batch | Sequence | Tokens/step | Result |
|---|---:|---:|---:|---|
| GTX 1080 8 GiB | 8 | 128 | 1,024 | 7,659 tok/s |
| GTX 1080 | 10 | 128 | 1,280 | 22,840 tok/s after gate reduction; 27,750 after attention backward rewrite |
| GTX 1080 | 15 | 128 | 1,920 | 21,398 tok/s, 6% **slower** (pre-rewrite atomics) |
| Titan X 11 GiB | 16 | 128 | 2,048 | **the 6M run** |
| Titan X | 24 | 128 | 3,072 | died on the 1 GiB arena |
| Titan X | 32 | 128 | 4,096 | died on the 1 GiB arena |

Batch 10 was the measured optimum on the 1080. Batch 15 was not re-swept after the attention
backward rewrite removed the atomics, so “10 is optimal” applies to the pre-rewrite kernel only.
On the Titan X, 16 was chosen because it fit; it was not proven optimal. Batch 24/32 needs
`--arena-mb` raised; the trainer now prints the exact value that would fit. **Recommendation:**
sweep 12/16/20/24 with `--arena-mb 2048` on the next card instead of assuming 16.

---

## 6. Optimizer and schedule

### 6.1 What the 6M run used

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| β1, β2 | 0.9, 0.999 |
| ε | 1e-8 |
| Learning rate | **3e-4, constant** |
| Weight decay | **0.0** |
| Gradient clipping | global norm 1.0 |
| Precision | FP32 |
| Gradient accumulation | none (1 step = 1 batch) |
| Schedule | **none on the GPU trainer** |

### 6.2 Why that is a problem

The CPU trainer has constant/linear/cosine schedules with warmup; the GPU trainer does not. The
6M run therefore held 3e-4 for all 30,000 steps, and the final 500 steps were flat at ~4.7–4.9.
A constant rate at the end of training is the most likely cause of a flat tail, though not the
only one (capacity and data exposure are the others).

### 6.3 Recommended schedule (recommendation, not a past decision)

For the next 6M run:

```
--lr 3e-4 --lr-schedule cosine --lr-min 3e-5 --warmup 500 --steps 60000
```

- cosine decay over the full 60k steps reaches ~10% of peak at the end;
- 500 warmup steps avoids the early instability that showed as a loss spike in the first hundred
  steps;
- keep clip 1.0 and weight decay 0.0 (the model is small and undertrained; decay would mostly add
  noise at this scale).

If the flat tail persists under cosine decay at the same loss, the limit is capacity or data, not
the schedule.

**Blocker:** the GPU trainer cannot execute this recommendation until it gains a schedule
(`--lr-schedule`, `--lr-min`, `--warmup`, `--steps` as the horizon). Until then, only the CPU
trainer can run a decay, and it is far too slow for a real run.

### 6.4 Data exposure

```
30,000 steps × 2,048 tokens = 61,440,000 tokens
61,440,000 / 45,845,582  = 1.34 epochs
```

1.34 epochs is short. A 6M model with a 4,096 vocabulary is likely to benefit more from additional
epochs than from additional width at this stage. **Recommendation:** plan 4–6 epochs
(184–275M tokens) for the next 6M run, which at ~33 ktok/s is 1.5–2.3 hours on a Titan X.

---

## 7. Precision

FP32 everywhere: parameters, gradients, AdamW moments, activations, KV cache, DeltaNet state,
Engram tables. There is no BF16/FP16/TF32 path, no loss scaling and no mixed-precision variant.
Any future precision change is an arithmetic change and must pass `--check` (§11.3).

Pascal has poor FP64 throughput (1/32 rate), and the DeltaNet gate reductions were moved from
`double` to `float` on device because of it; the CPU tape still accumulates those reductions in
`double`. `--check` bounds the difference (worst gradient 1.04e-5 relative at 6M).

---

## 8. Memory budget

### 8.1 Measured / calculated for 6M

| Item | Formula | Value |
|---|---|---:|
| Parameters | 6,089,237 × 4 B | 24.36 MB |
| Gradients | 4·N | 24.36 MB |
| AdamW m, v | 8·N | 48.71 MB |
| **Optimizer state total** | 16·N | **97.43 MB** |
| DeltaNet adjoint history, batch 16 × 128 | 16·8·128·32²·4 × 5 layers | 320 MiB |
| Attention P/W buffers | 2·16·8·128·64·4 | 8 MiB |
| Arena default | — | 1,024 MiB |

Fits an 8 GiB card at batch 10 and an 11 GiB card at batch 16. Batches 24 and 32 exceed the
default 1 GiB arena at sequence 128; they are an arena problem, not a VRAM problem.

### 8.2 Calculated for 600M (never run)

| Item | Formula | Value |
|---|---|---:|
| Parameters | 660,329,035 × 4 B | 2.46 GiB |
| Gradients | 4·N | 2.46 GiB |
| AdamW m, v | 8·N | 4.92 GiB |
| **State total** | 16·N | **9.84 GiB** |
| DeltaNet history, batch 2 × 32 | 2·20·32·64²·4 × 18 layers | 360 MiB |
| Attention P/W, batch 2 × 32 | 2·2·20·32·1,024·4 | 10.5 MB |
| KV/activations, other | not measured | **UNKNOWN** |

An 11 GiB card is the theoretical minimum and leaves under 1 GiB of headroom for cuBLAS
workspace, fragmentation and the arena. A **16 GiB** card is the realistic minimum; **24 GiB** is
comfortable. An 8 GiB card cannot train 600M in FP32 at any batch.

Checkpoint size at 600M: parameters + both moments = 7.38 GiB per file, plus JSON/tokenizer.
Writing that every 500 steps would dominate I/O. **Recommendation:** checkpoint every
1,000–2,000 steps at 600M, and verify free disk before starting.

---

## 9. Checkpointing, resume and locking

- Every 500 steps on the 6M run; the final file is `/workspace/bpe.ckpt` at step 30,000.
- A checkpoint contains the config JSON, named FP32 parameters, both AdamW moments, step, corpus
  position, tokens seen, skipped steps and the tokenizer blob.
- Writes are atomic (`path.tmp` → replace, previous file kept as `path.bak` until success).
- `<checkpoint>.lock` holds a pid; a second trainer refuses to start. Stale locks are detected.
- A writer refuses to replace a checkpoint whose recorded step is ahead of its own.
- Resume uses the recorded `data_position`, so the loader continues from the same corpus offset.
- RNG state, shuffle state and optimizer hyperparameters are **not** stored. A resumed run is
  deterministic only in the data position and step count, not in any sampling.

The 6M run was resumed at least once; the `--steps` flag is a total horizon, so resuming with a
larger value continues rather than restarts.

---

## 10. Monitoring and evaluation

### 10.1 What exists

- Training loss and gradient norm per log interval (`--report-every`, default 10).
- `std::cout` is block-buffered to files; use `stdbuf -oL` when logging.
- GPU `--profile`: per-section device times, synchronising at boundaries.
- Sample generation from a checkpoint (`chimera_generate`) with temperature/top-k.
- Checkpoint `stored_step`, `tokens_seen`, `skipped_steps`.

### 10.2 What does not exist

- **Held-out perplexity.** No validation split is used by either trainer. The number that would
  tell overfitting from undertraining has never been computed.
- **Benchmark suite.** No HellaSwag/ARC/MMLU-style evaluation, no bits-per-byte.
- **Reproducibility record.** Seeds are stored, but corpus source/version and environment are not.
- **Early stopping / best-checkpoint selection.** The latest step wins.

**Recommendation:** before the next 6M run, add a deterministic held-out slice (for example the
last 1% of the corpus, cut at a newline) and report validation loss every 1,000 steps. Without it,
“undertrained vs overfit” remains an opinion.

### 10.3 Reading the 6M result

Final training loss ~4.7–4.9, versus `ln(4096) = 8.318` for a uniform distribution. Samples are
English-shaped, follow story and dialogue structure, and drift in content. That is the signature
of a model that has learned local syntax and some discourse structure but has not converged. A
converged 6M model on this corpus is **estimated** at 3.2–3.5; that estimate is an extrapolation,
not a measurement.

---

## 11. The 6M run: exact record

### 11.1 Configuration

```sh
./build-gpu/chimera_gpu_train --model configs/chimera-6m.json \
    --data /workspace/stories.txt \
    --tokenizer /workspace/stories.tok \
    --batch 16 --sequence 128 \
    --steps 30000 --lr 3e-4 --weight-decay 0 --clip 1.0 \
    --checkpoint /workspace/bpe.ckpt --checkpoint-every 500 \
    --profile --report-every 100
```

(`--profile` and `--report-every` were used during the run; the exact combination per launch is
not recorded. The flags above are the ones referenced by the run notes.)

### 11.2 Numbers, with arithmetic checked

| Quantity | Value | Derivation |
|---|---:|---|
| Steps completed | 30,000 | checkpoint step |
| Tokens per step | 2,048 | 16 × 128 |
| Tokens total | 61,440,000 | 30,000 × 2,048 |
| Epochs over the corpus | 1.34 | 61,440,000 / 45,845,582 |
| Step rate at the 28,500-step report | 16.13 steps/s | 28,500 / 1,766 s |
| Token rate implied by that step rate | **33.0 ktok/s** | 16.13 × 2,048 |
| Wall time implied for 30,000 steps | ~1,860 s (31 min) | 30,000 / 16.13 |
| Loss, start | 8.27 | first log line |
| Loss, end | ~4.7–4.9 | last log lines |
| Final 500 steps | flat | run notes |

**Record inconsistency to resolve:** the run notes also quote “1,766 s” for 30,000 steps and
“~35k tok/s”. Those cannot both be true with 16.13 steps/s:

- 30,000 steps in 1,766 s is 16.99 steps/s = 34.8 ktok/s;
- 28,500 steps in 1,766 s is 16.13 steps/s = 33.0 ktok/s.

The likely reading is that 1,766 s was the time of the **last progress line** (28,500 steps) and
the run finished around 1,860 s; the “35k” figure came from dividing 30,000 steps by an earlier,
shorter interval. The step-rate number is the one derived from two recorded values, so it is the
one used above. Future runs should log `step, elapsed, tokens/s` on one line so this cannot
happen again.

### 11.3 Gate status

`--check` PASS at batch 2 × 32 on the same card before the run: loss relative error 0.0, worst
gradient 2.2e-6. The gate is not a proof that the run is well configured, only that the device
maths matches the tape.

### 11.4 Interpretation

Three candidate explanations for the flat tail, in order of likelihood:

1. **Constant LR at 3e-4.** No decay, so the final steps take full-size steps around a minimum.
2. **Data exposure.** 1.34 epochs is short; the model may still be improving with more passes.
3. **Capacity.** 6M parameters with a 4,096 vocabulary may be too small for the corpus.

Nothing in the record distinguishes these. The next run should change **one** of them (schedule
first, since it is free) and keep the rest fixed.

---

## 12. Reproducing the pipeline

### 12.1 On a fresh rented box

```sh
# 1. Toolchain: CUDA 12.x, not 13, for Pascal
apt-get update && apt-get install -y cuda-toolkit-12-8

# 2. Build
git clone <repo> chimera && cd chimera
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release \
    -DCHIMERA_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build-gpu -j4

# 3. Hardware sanity
./build-gpu/chimera_gpu_probe

# 4. Tokenizer (32 MB sample, word method)
./build-gpu/chimera_bpe_gpu --input /workspace/stories.txt \
    --vocab 4096 --limit-bytes 33554432 --method word --backend gpu \
    --verify --output /workspace/stories.tok

# 5. Parity gate, identical weights, one step
./build-gpu/chimera_gpu_train --model configs/chimera-6m.json \
    --data /workspace/stories.txt --tokenizer /workspace/stories.tok \
    --batch 2 --sequence 32 --check

# 6. Train
stdbuf -oL ./build-gpu/chimera_gpu_train --model configs/chimera-6m.json \
    --data /workspace/stories.txt --tokenizer /workspace/stories.tok \
    --batch 16 --sequence 128 --steps 30000 --lr 3e-4 \
    --checkpoint /workspace/run.ckpt --checkpoint-every 500 \
    --report-every 100 2>&1 | tee /workspace/train.log
```

### 12.2 CPU-only path (workstation, no training runs)

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/chimera_tests
./build/chimera_generate --model configs/chimera-6m.json \
    --checkpoint run.ckpt --prompt "Once upon a time" --tokens 128 \
    --temperature 0.8 --top-k 40 --kv-capacity 160
```

The workstation is for builds, tests and CPU benchmarks; it has never trained a model of record
and must not be used for one (owner constraint R7).

---

## 13. Recommended next experiment (recommendation only)

**Goal:** separate “schedule” from “capacity” with one change.

```
Geometry           6M, unchanged
Data               TinyStories + BPE 4096 (same blobs)
Batch / sequence   16 × 128 (same)
Steps              60,000
Schedule           cosine, peak 3e-4, minimum 3e-5, warmup 500
Weight decay       0
Clip               1.0
Checkpoint every   1,000
Expected wall time ~1.9 h at 33 ktok/s
Success criterion  final loss < 4.0 and a visible downward slope in the last 5,000 steps
```

If the loss still flattens at ~4.5, the issue is capacity or data, and the next change should be
6M → 20–30M parameters at the same token budget, not more steps.

**Prerequisite:** the GPU trainer's schedule flags exist (`--schedule cosine --warmup 500
--min-lr 3e-5`), so this experiment can now be run as specified; it has not been run.

---

## 14. 600M plan (not executed; prerequisites)

This is the sequence the repository supports, not a schedule:

1. **Tokenizer at 64,000 on the host.** GPU BPE tops out at 4,096. Expect minutes to hours on
   200 MB with the `word` method; `stream` is not viable. ByteGram `bytegram-word` is a faster
   host-side alternative (0.3 s for 2 MiB in the local comparison).
2. **An 8 GiB card is enough for the gate, not yet for a run.** 9.84 GiB of state plus activations
   and workspace fits one 8 GiB card only with `--offload-optimizer`/`--auto-offload`; the measured
   gate placed 5.04 GiB of moments in RAM. Two cards via `--devices 0,1` are the intended training
   configuration. A 24 GiB card removes the offload entirely.
3. **`--check` at 600M.** One step on the tape and the device from identical weights. This **has
   now run**: PASS at batch 1 × 4 on one GTX 1080 with a 15 GiB host. Re-run at the intended batch
   and on two GPUs before training.
4. **Long-range blocks are unreachable at this context.** At 2,048 tokens, blocks 16, 32 and 48
   (positions 2,048 / 4,096 / 6,144) are never visible to a query: each needs t ≥ block_start + 512.
   Training at 2,048 trains only block 0 and the local window. If the 8,192 target context is the
   goal, either train at a longer sequence or make the blocks relative to the query (Q15 in
   `DECISIONS_AND_OPEN_QUESTIONS.md`). Do not assume the long-range mechanism is being learned.
5. **A short 600M smoke run** (100 steps, batch 2 × 32) to measure step time and arena use before
   committing to a long run. **Not yet done.** One step at batch 1 × 4 was measured on one GTX 1080
   with offloaded moments: 3.23 s/step, of which 2.88 s is the optimizer and 0.34 s the backward.
   That shape says little about a training batch, where the optimizer cost is amortised over more
   tokens.
6. **BF16 does not exist.** Sharding and host offload are the implemented answer for cards below
   16 GiB.
7. **A data pipeline at scale.** TinyStories is a 6M-model corpus; 600M needs tens of billions of
   tokens and a filtered, deduplicated corpus. Nothing in the repository provides that.

600M has now been forward-executed on a GPU and passed the parity gate, and a tiny-batch step time
is measured, but it has no training run and no step time at a training batch.

---

## 15. Fine-tuning and instruction tuning

**Not implemented and never run.**

- No SFT data format, no chat template, no loss masking for prompt tokens beyond `ignore_index`.
- No preference optimisation (DPO/PPO), no reward model.
- No adapter/LoRA support.
- `chimera_generate` is a raw completion tool; there is no instruction-following interface.

**Recommendation (when the base model is worth tuning):** start with supervised fine-tuning on a
small instruction set, masking the prompt tokens, using the same trainer at a lower LR. That
requires no architectural change, only a data formatter and per-token loss masking, both of which
the current cross-entropy signature can express (`ignore_index`).

---

## 16. Infrastructure

### 16.1 Hardware actually used

| Machine | GPU | VRAM | SMs | Host | Role |
|---|---|---|---:|---|---|
| Workstation | none | — | — | 12 hardware threads, MinGW GCC 16.2 | build, tests, CPU benchmarks |
| Rented #1 | GTX 1080 | 8 GiB | 20 | — | kernel development, batch sweep, first 6M runs |
| Rented #2 | Titan X (Pascal) | 11 GiB | 28 | 4 vCPU, Ubuntu 24.04 | BPE + the 30k-step 6M run |
| Rented #3 | 2× GTX 1080 | 8 GiB each | 20 each | 4 vCPU, 15 GiB RAM, Ubuntu 24.04 | two-GPU parity + 100-step run, 600M gate |

All rented cards are sm_61. Rented #3 shipped CUDA 13.0, which cannot compile Pascal; CUDA 12.8
was installed from the NVIDIA apt repository.

### 16.2 Vast.ai configuration preferences (as used)

- Two GPUs on one host are supported and measured (one checkpoint, no multi-node path). With
  `--replicate` at 6M they reached 42.6 ktok/s (1.84× one card); layer sharding reached 2.4 ktok/s
  and is only for models that do not fit a single card.
- CUDA **12.8** image or an image where 12.8 can be installed; CUDA 13 cannot compile Pascal.
- 4 vCPU is enough for the trainer (it is GPU-bound) but slow for BPE and corpus encoding.
- 16 GB system RAM is comfortable for a 6M run; the 600M gate used 15 GiB with moment offload.
- 40 GB disk is enough for the corpus, tokenizer, cache and a 6M checkpoint; 600M checkpoints are
  7.4 GiB each, so budget 100 GB.
- Do not rely on the provider's bootstrap `apt-get`: it can hold the dpkg lock for hours. A
  zombie process holds no lock; `dpkg --configure -a` then install.

### 16.3 Realistic configurations

| Tier | GPU | VRAM | Host RAM | Disk | What it runs |
|---|---|---:|---:|---:|---|
| Minimum | GTX 1080 / Titan X, sm_61 | 8–11 GiB | 8–16 GB | 40 GB | 6M training, BPE, probes; 600M one-step gate with offload |
| Recommended | 2× GTX 1080 / RTX 3090 / A5000, sm_61/86 | 8–24 GiB | 16–32 GB | 100 GB | 6M comfortably, 600M gate and short smoke |
| Ideal | A100 / H100 | 40–80 GiB | 64 GB+ | 500 GB | 600M with headroom (still FP32, no BF16 path) |

The engine's multi-GPU path is single-host only, so two cards are worth more than one for a 600M
run, but a bigger single card remains simpler than more cards.

---

## 17. Failure modes and mitigations

| Failure | Symptom | Mitigation |
|---|---|---|
| CUDA 13 on Pascal | `nvcc fatal : Unsupported gpu architecture 'compute_61'` | install 12.8 or use sm_75+ |
| Arena exhausted | step fails on a larger batch | raise `--arena-mb`; the error names the value that fits |
| Two trainers, one checkpoint | lock refusal | expected; delete only a stale lock from a dead pid |
| Stale checkpoint write | `save` refuses, checkpoint step is ahead | do not delete the newer file; resume from it |
| Non-finite loss | step skipped, `skipped_steps` increments | lower LR, keep clip 1.0; the group is discarded, not averaged |
| Block-buffered logs | long silence then a burst | `stdbuf -oL` |
| `pkill` misses the trainer | process survives | `pkill -f chimera_gpu_train` (names truncate at 15 chars) |
| `--verify` on the full corpus with `stream` | hours of runtime | verify on 32 MB with `word` |
| OOM at 600M | allocation failure before step 1 | 16 GiB minimum without offload; `--auto-offload --offload-optimizer` fits an 8 GiB card (measured at batch 1 × 4) |

---

## 18. Open decisions

1. **Corpus licence and provenance.** Source URL, snapshot date and licence of `stories.txt` are
   not recorded. **UNKNOWN — REQUIRES DECISION.**
2. **Training context.** Config says 64, run used 128. Decide the intended value and enforce it.
3. **Sequence length for the next run.** 128 exercises block 4 only in the last quarter; 256–512
   would exercise the sparse pattern properly but costs memory.
4. **GPU LR schedule.** Implemented (`--schedule`, `--warmup`, `--min-lr`); the curve to use is
   still the recommendation in §6.3, not a decision.
5. **Validation split.** Needed to distinguish overfitting from undertraining. Not implemented.
6. **Batch sweep after the attention rewrite.** The “batch 10 is optimal” result predates the
   three-pass backward. Re-measure. The two-GPU run at batch 4 × 32 with one row per GPU per pass
   gives a starting point, not an optimum.
7. **Vocabulary size for a larger model.** 64,000 is the 600M spec. ByteGram trains on the host
   at that size; GPU BPE still cannot build it. Decide whether the 64k tokenizer should be BPE,
   ByteGram word, or ByteGram base, and whether to extend the GPU kernel.
8. **Weight decay.** 0.0 was used; whether that is right at 6M is untested.
9. **Data for 600M.** Not selected. **UNKNOWN — REQUIRES DECISION.**
