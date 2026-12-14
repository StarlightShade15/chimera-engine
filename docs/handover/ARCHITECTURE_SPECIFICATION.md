# Chimera — Architecture Specification

**Scope:** exact geometry, equations, tensor dimensions, parameter ledger and memory model of the
Chimera language model as implemented in this repository.
**Authority:** this document is derived from the code and from the engine's own instantiated
registry, not from prose. Where prose and code disagree the disagreement is stated explicitly
(§10).

Sources:
`configs/chimera-600m.json`, `configs/chimera-6m.json`, `configs/chimera-1m.json`,
`src/model/config.cpp`, `src/model/chimera.cpp` (parameter ledger and forward loop),
`src/model/sequence_layers.cpp` (DeltaNet, GQA, RoPE, key-position set),
`src/model/engram.cpp` (hashing), `src/model/kv_cache.cpp`, `src/train/cuda_trainer.cu`
(device memory layout).

---

## 1. Provenance and versioning

The project owner refers to the current specification as **"Chimera-600M architecture v0.2"**
(instruction to the documentation pass, December 2026).

**There is no version string for the architecture in the repository.** `ChimeraConfig::to_json()`
serialises geometry, not a version. The label "v0.2" is the owner's, and this document uses it as
the name of the geometry below, which is the one in `configs/chimera-600m.json` and the built-in
`ChimeraConfig::chimera_600m()` defaults.

The four properties the owner attributes to v0.2 are all confirmed in code and config:

| Owner statement | Confirmation |
|---|---|
| ~600M backbone + 64M separate Engram | 596,329,035 + 64,000,000 = 660,329,035 (`src/model/chimera.cpp`, registry dump) |
| GQA-based attention | `SparseGqaAttention`, 20 query / 4 KV heads (`sequence_layers.cpp`) |
| Factorised Engram | two hashed tables × 256 factor width + 256→1280 projection (`engram.cpp`) |
| Hybrid GQA + DeltaNet | pattern `[D,D,D,A] × 6` (`chimera-600m.json`) |

**No older architecture version is recorded in the repository.** There is no config, tag or commit
whose geometry differs from the current one at the 600M size. What exists historically is a
description in `docs/architecture.md` of the same 24-layer `[D,D,D,A]×6` geometry with the same
parameter totals. Statements about an earlier "pure attention" design appear only in conversation,
not in the tree; treat them as unverifiable history (`DECISIONS_AND_OPEN_QUESTIONS.md` §4).

---

## 2. Geometry

### 2.1 Chimera-600M (v0.2) — authoritative values

| Symbol | Field in JSON | Value |
|---|---|---:|
| H | `hidden_size` | 1280 |
| V | `vocab_size` | 64,000 |
| I | `ffn_intermediate_size` | 3712 |
| L | `layer_pattern` length | 24 |
| — | DeltaNet layers | 18 |
| — | GQA layers | 6 |
| A_q | `attention_heads` | 20 |
| A_kv | `kv_heads` | 4 |
| d | `head_dim` | 64 |
| A_h | `delta_heads` | 20 |
| K | `delta_kernel_size` | 4 |
| W | `local_attention_window` | 512 |
| S | `historical_block_size` | 128 |
| — | `historical_attention_blocks` | `[0, 16, 32, 48]` |
| L_train | `context_length` | 2,048 |
| L_target | `target_context_length` | 8,192 |
| E_b | `engram_bigram_rows` | 99,488 |
| E_t | `engram_trigram_rows` | 149,232 |
| F | `engram_factor_size` | 256 |
| — | `rope_theta` | 10,000.0 |
| — | `rms_epsilon` | 1e-5 |
| — | `tie_word_embeddings` | true |
| — | Engram seeds | bigram `0x00C1A0B1`, trigram `0x00C1A0B3` |

Layer pattern, verbatim:

```
0  D   1  D   2  D   3  A
4  D   5  D   6  D   7  A
8  D   9  D  10  D  11  A
12 D  13  D  14  D  15  A
16 D  17  D  18  D  19  A
20 D  21  D  22  D  23  A
```

`D` = `DeltaNet`, `A` = `GqaSparseAttention`.

**Validation rules enforced at load** (`ChimeraConfig::validate`): `hidden_size`,
`vocab_size`, `ffn_intermediate_size`, `context_length` positive; `target_context_length ≥
context_length`; `head_dim` even (RoPE pairs); `delta_heads · head_dim = hidden_size` for the
DeltaNet width; `attention_heads · head_dim = hidden_size`; `attention_heads` divisible by
`kv_heads`; layer pattern non-empty and containing at least one of each type; every
`historical_attention_blocks` entry times `historical_block_size` below `target_context_length`.

The `head_dim ≤ 64` ceiling is **not** part of config validation: the CPU model accepts any even
width, and the **CUDA trainer refuses `head_dim > 64`** because its per-row scratch vectors are
fixed 64 wide (`src/train/cuda_trainer.cu`, the `head_dim > 64` guard). The shipped geometries run
16 (1M), 32 (6M) and 64 (600M), so the distinction never bites in practice, but a CPU-only
experiment above 64 would instantiate and then fail to train on the device path.

### 2.2 Parameter counts of all shipped geometries

| Config | Tensors | Parameters | FP32 bytes | Purpose |
|---|---:|---:|---:|---|
| `chimera-1m.json` | 62 | 1,021,711 | 4,086,844 | unit-scale parity tests, CPU experiments |
| `chimera-6m.json` | 92 | 6,089,237 | 24,356,948 | the geometry actually trained |
| `chimera-600m.json` | 332 | 660,329,035 | 2,641,316,140 | target model, never trained |

These numbers are produced by instantiating `ChimeraModel` and summing its registry; they equal
`model.count_parameters()` and `parameter_count_from_config(config)`.

---

## 3. Equations

Notation: `x_t ∈ R^H` is the residual stream at position `t`; `h_t = RMSNorm(x_t)`.
All projections are bias-free. `σ` is the logistic sigmoid, `SiLU(v) = v·σ(v)`.

### 3.1 Embedding

```
x_t = E[token_t]                    E ∈ R^{V×H}, tied with the output projection
```

### 3.2 Layer composition

Each layer ℓ computes two norms and calls the controller **twice** — once on each normed
representation — because the memory/mixer gates and the FFN gate are scored from different states:

```
h₁ = RMSNorm₁(x)
(g₀, g₁) = σ( s_ℓ[0:2] · (h₁·u / √H) + b_ℓ[0:2] )        two independent sigmoids
x ← x + g₀·m + g₁·y_mix                                   m = Engram output, y_mix = mixer output
h₂ = RMSNorm₂(x)
g₂ = σ( s_ℓ[2] · (h₂·u / √H) + b_ℓ[2] )
x ← x + g₂·FFN(h₂)
```

where

- `u ∈ R^H` — `controller.scorer`, shared by all layers, initialised uniform
  `±1/√H`; the same vector scores both calls;
- `s_ℓ ∈ R³` — `controller.slopes[layer]`, initialised **1.0** for all three components;
- `b_ℓ ∈ R³` — `controller.layer_logits[layer]`, initialised **0.0**;
- the score is a scalar per token, but g₀/g₁ are scored from `h₁` and g₂ from `h₂`, so they do
  **not** share one scalar. They share the scorer vector, not the dot product.

`MemoryController::gates` always returns a `[rows, 3]` tensor; the layer reads components 0 and 1
from the first call and component 2 from the second, discarding the unused entries.

This is **not** a softmax: the three gates are independent sigmoids and are not normalised.
Initialisation starts every gate at `σ(0) = 0.5`.
(`MemoryController::gates` and `ChimeraModel::forward`, `src/model/chimera.cpp`.)

### 3.3 RMSNorm

```
RMSNorm(x) = x / √(mean(x²) + ε) ⊙ w,     ε = 1e-5
```

`w` initialised to 1.0. Applied per row over the last dimension.

### 3.4 SwiGLU FFN

```
FFN(h) = W_down · ( SiLU(W_gate h) ⊙ (W_up h) )
W_gate, W_up ∈ R^{H×I},  W_down ∈ R^{I×H}
```

Initialised uniform `±√(6/(H+I))`. No biases.

### 3.5 DeltaNet layer (18 of 24)

**Projections.** From `h ∈ R^H`:

```
q = W_q h        W_q ∈ R^{H×H}
k = W_k h        W_k ∈ R^{H×H}
v = W_v h        W_v ∈ R^{H×H}
z = W_z h        W_z ∈ R^{H×H}        (gate pre-activation)
β = W_β h        W_β ∈ R^{H×A_h}      (one scalar per head)
γ = W_γ h        W_γ ∈ R^{H×A_h}      (one scalar per head)
```

**Causal depthwise convolution**, kernel `K = 4`, no bias, no activation, applied to `q`, `k` and
`v` independently over the sequence dimension. Each channel has its own K-tap filter:

```
q̃_t[c] = Σ_{j=0}^{K-1} W_qconv[c, j] · q_{t-j}[c]      (zero padding for t-j < 0)
```

`W_qconv ∈ R^{H×K}` and likewise `W_kconv`, `W_vconv`. All three are initialised to the constant
`1/K`, i.e. a box average over the last four positions, and are trainable. The convolution output
`q̃, k̃, ṽ` is what the recurrence uses, and **the q/k normalisation is computed from the convolved
values**, not from the raw projections. Only the history buffers hold raw projections.

**Per-head recurrence.** For head `j`, channel slice `[j·d, (j+1)·d)`, with `d = 64`:

```
q̂ = q̃ / max(‖q̃‖, 1e-6)
k̂ = k̃ / max(‖k̃‖, 1e-6)
β_j = σ(β[j]),   γ_j = σ(γ[j])

p_t = k̂ᵀ R_{t-1}                        p_t ∈ R^d          (prediction)
r_t = ṽ_t − p_t                         r_t ∈ R^d          (residual)
R_t = γ_j · R_{t-1} + β_j · k̂ r_tᵀ      R ∈ R^{d×d}
y_t = SiLU(z_t) ⊙ (R_tᵀ q̂)              y_t ∈ R^d
mixed_t = concat_j(y_t) ∈ R^H
out = W_o · mixed                       W_o ∈ R^{H×H}
```

Properties, all relevant to cost:

- State is **d×d = 4,096** floats per head, i.e. **320 KiB per sequence for the whole 600M layer**
  (20 heads), independent of context length.
- The decay `γ` multiplies the whole state, so memory is uniformly exponential; `β` scales the
  delta write.
- The 1e-6 epsilon is a **fixed constant in the layer**, not `rms_epsilon` (`sequence_layers.cpp`
  line 298). Note this if you tune normalisation.
- `R` is indexed `[key_dim][value_dim]` internally; the prediction is `Σ_key k̂[key]·R[key][value]`
  and the readout is `Σ_key q̂[key]·R[key][value]`.
- Padded positions (`pos ≥ length[b]`) do not update state and their outputs are forced to zero.

**Why DeltaNet for most layers:** the state is constant-size, so 512-token and 8,192-token
contexts cost the same per token, and decode needs no KV cache for 75% of the layers.

### 3.6 Sparse GQA layer (6 of 24)

**Projections.**

```
q = W_q h ∈ R^{A_q·d} = R^{1280}      (20 heads × 64)
k = W_k h ∈ R^{A_kv·d} = R^{256}      (4 heads × 64)
v = W_v h ∈ R^{A_kv·d} = R^{256}
out = W_o · context                   W_o ∈ R^{H×H}
```

Group size = `A_q / A_kv = 5` query heads share one KV head.

**RoPE.** Applied to every query and key head, per position `t`, over even/odd pairs:

```
for p = 0, 2, 4, …, d-2:
    θ_p = t / rope_theta^(p / d)
    (q[p], q[p+1]) ← ( q[p]·cosθ − q[p+1]·sinθ , q[p]·sinθ + q[p+1]·cosθ )
```

With `p` stepping by 2 this is the standard `theta^(-2i/d)` schedule for pair index `i = p/2`.
Formula in code: `angle = position / pow(theta, pair / head_dim)`.

**Key set.** For query position `t`, `K(t)` is the sorted, de-duplicated union of

1. the local window: `{ p : max(0, t+1−W) ≤ p ≤ t }`, `W = 512`;
2. for each historical block `b ∈ {0,16,32,48}`: `{ p : b·S ≤ p < min(b·S+S, t+1) }` **excluding**
   positions already in the local window (`t − p < W`).

For large `t` the set is at most `512 + 4·128 = 1,024` keys. Block 0 lies at positions `< 512`, so
it overlaps the local window at early `t` and is de-duplicated there; the other three blocks are far
outside any window once they become reachable.

**Reachability — important, and easy to get wrong.** The blocks are **absolute** positions, so a
block contributes only when `t ≥ block_start + local_attention_window` (the `t − p < W` rule above
removes the overlap). With `W = 512`, `S = 128`:

| Block | Covered positions | First query that can see it | Fully visible at |
|---|---:|---:|---:|
| 0 | 0–127 | t = 512 | t = 639 |
| 16 | 2,048–2,175 | t = 2,560 | t = 2,687 |
| 32 | 4,096–4,223 | t = 4,608 | t = 4,735 |
| 48 | 6,144–6,271 | t = 6,656 | t = 6,783 |

At the declared **training context of 2,048**, queries never reach t = 2,560, so **blocks 16, 32 and
48 contribute nothing at all**; only block 0 is exercised. They become live only when decoding or
training beyond 2,560 tokens, i.e. under the 8,192 target context. Consequence: a 600M model trained
at 2,048 learns no long-range-block behaviour, and extending to 8,192 later introduces key positions
it has never seen. This is a curriculum decision that has never been made explicitly — see
`DECISIONS_AND_OPEN_QUESTIONS.md` Q15. The 6M geometry (`W = 32`, `S = 16`, blocks `[0,4]`) has the
same property in miniature: block 4 (64–79) first contributes at t = 96, so at the declared context
of 64 it is dead and at the sequence length actually used (128) it is live only for the last quarter
of each row.

**Attention.**

```
score_{i,p} = (q_i · k_p) / √d
α = softmax_p(score)                 over p ∈ K(t), causal by construction
context_i = Σ_p α_{i,p} v_p
```

No attention mask beyond the key set; no dropout; FP32 softmax with max subtraction.

**Consequence for the KV cache:** only these 6 layers need state per token
(`2 · A_kv · d = 512` floats = 2 KiB per layer per token). The 18 DeltaNet layers need nothing.

### 3.7 Engram memory

**Hashing.** The bigram table hashes the **last two ids** `[t-2, t-1]`; the trigram table hashes the
**last three** `[t-3, t-2, t-1]`. The name is the n-gram length, not the number of *previous* tokens.
Hash function: FNV-1a 64 over the little-endian bytes of the packed ids (initialised with the table
seed), finalised with a splitmix64 avalanche, modulo the row count:

```
h2 = splitmix64(fnv1a([t-2, t-1], seed_b))          % 99,488
h3 = splitmix64(fnv1a([t-3, t-2, t-1], seed_t))     % 149,232
f  = B2[h2] + B3[h3]                               f ∈ R^256      (element-wise sum)
m  = W_e · f                                       W_e ∈ R^{256×1280}
```

At sequence start the missing ids are replaced by a sentinel `0xFFFFFFFF`, so positions 0–2 have
well-defined (but arbitrary) rows. A consequence worth noting: the model sees the same bigram row
for a given pair regardless of where it occurs, and the trigram adds one more token of context —
there is no order-1 or order-0 fallback.

**Table initialisation:** uniform `±0.01`. **Projection:** uniform `±√(6/(F+H))`.

**Why factorised:** a full-width table pair (`(99,488 + 149,232) × 1280 = 318,361,600` parameters)
would be 4.98× larger. With `F = 256` the
whole Engram is exactly 64,000,000 parameters.

**Lookup complexity:** two row reads of 256 floats plus a 256×1280 matvec = 327,680 MACs per token,
independent of context. `O(1)` in sequence length.

**Memory sharing:** the same Engram output `m` is used by **every** layer (computed once per token,
not per layer); each layer mixes it with its own gate `g₀`.

### 3.8 Output

```
logits = RMSNorm_final(h_last) · Eᵀ          (tied embedding, no bias)
```

Loss: mean cross-entropy over target tokens, padded positions ignored.

---

## 4. Parameter ledger — Chimera-600M, exact per-tensor

Produced by instantiating the config and enumerating `model.parameters()`. Names are the strings in
the checkpoint; shapes are row-major.

### 4.1 Shared (outside the layer stack)

| Name | Shape | Parameters |
|---|---|---:|
| `token_embedding` | 64000 × 1280 | 81,920,000 |
| `engram.bigram_table` | 99488 × 256 | 25,468,928 |
| `engram.trigram_table` | 149232 × 256 | 38,203,392 |
| `engram.projection` | 256 × 1280 | 327,680 |
| `controller.scorer` | 1280 | 1,280 |
| `controller.slopes` | 3 | 3 |
| `controller.layer_logits` | 24 × 3 | 72 |
| `final_norm` | 1280 | 1,280 |
| **subtotal** | | **145,922,635** |

### 4.2 One DeltaNet layer (18 identical shapes)

| Name (`layers.N.…`) | Shape | Parameters |
|---|---|---:|
| `norm1` | 1280 | 1,280 |
| `norm2` | 1280 | 1,280 |
| `ffn.gate` | 1280 × 3712 | 4,751,360 |
| `ffn.up` | 1280 × 3712 | 4,751,360 |
| `ffn.down` | 3712 × 1280 | 4,751,360 |
| `deltanet.q` | 1280 × 1280 | 1,638,400 |
| `deltanet.k` | 1280 × 1280 | 1,638,400 |
| `deltanet.v` | 1280 × 1280 | 1,638,400 |
| `deltanet.z` | 1280 × 1280 | 1,638,400 |
| `deltanet.o` | 1280 × 1280 | 1,638,400 |
| `deltanet.beta` | 1280 × 20 | 25,600 |
| `deltanet.decay` | 1280 × 20 | 25,600 |
| `deltanet.q_conv` | 1280 × 4 | 5,120 |
| `deltanet.k_conv` | 1280 × 4 | 5,120 |
| `deltanet.v_conv` | 1280 × 4 | 5,120 |
| **per layer** | | **22,515,200** |
| **× 18** | | **405,273,600** |

### 4.3 One GQA layer (6 identical shapes)

| Name (`layers.N.…`) | Shape | Parameters |
|---|---|---:|
| `norm1` | 1280 | 1,280 |
| `norm2` | 1280 | 1,280 |
| `ffn.gate` | 1280 × 3712 | 4,751,360 |
| `ffn.up` | 1280 × 3712 | 4,751,360 |
| `ffn.down` | 3712 × 1280 | 4,751,360 |
| `attention.q` | 1280 × 1280 | 1,638,400 |
| `attention.k` | 1280 × 256 | 327,680 |
| `attention.v` | 1280 × 256 | 327,680 |
| `attention.o` | 1280 × 1280 | 1,638,400 |
| **per layer** | | **18,188,800** |
| **× 6** | | **109,132,800** |

### 4.4 Totals

```
shared                   145,922,635
DeltaNet layers  18 ×    405,273,600
GQA layers        6 ×    109,132,800
                        ------------
total                    660,329,035
```

Cross-check against the component grouping published in `README.md`:

```
token embedding (tied)          81,920,000
SwiGLU FFN (24 × 14,254,080)   342,097,920
DeltaNet blocks (18 × 8,258,560) 148,654,080
GQA blocks       (6 × 3,932,160)  23,592,960
RMSNorm scales (24 × 2,560 + 1280)  62,720
controller + gate logits             1,355
Engram (25,468,928 + 38,203,392 + 327,680) 64,000,000
                               -----------
total                            660,329,035
```

Both groupings agree exactly. The bridge: a DeltaNet layer is
`14,254,080 (FFN) + 8,258,560 (DeltaNet proper) + 2,560 (norms) = 22,515,200`; a GQA layer is
`14,254,080 + 3,932,160 + 2,560 = 18,188,800`.

**Backbone vs Engram:** backbone `660,329,035 − 64,000,000 = 596,329,035`; Engram `64,000,000`;
Engram share 9.7%.

**Byte sizes at FP32:** embedding 327.68 MB, FFN 1,368.39 MB, DeltaNet 594.62 MB, GQA 94.37 MB,
norms 0.25 MB, Engram 256.00 MB, controller 0.005 MB. Total **2,641,316,140 bytes = 2.46 GiB**.

### 4.5 Ledger for the smaller geometries

`chimera-6m.json` — H 256, V 4096, I 608, heads 8/2, d 32, 5 DeltaNet + 1 GQA, 6 layers:

| Component | Parameters |
|---|---:|
| token embedding (tied) | 1,048,576 |
| DeltaNet layer (×5) | 802,304 each → 4,011,520 |
| GQA layer (×1) | 631,296 |
| Engram (8192×16 + 16384×16 + 16×256) | 397,312 |
| controller + final norm | 533 |
| **total** | **6,089,237** |

`chimera-1m.json` — H 128, V 1024, I 320, heads 8/2, d 16, 3 DeltaNet + 1 GQA:

| Component | Parameters |
|---|---:|
| token embedding (tied) | 131,072 |
| DeltaNet layer (×3) | 208,640 each → 625,920 |
| GQA layer (×1) | 164,096 |
| Engram (2048×16 + 4096×16 + 16×128) | 100,352 |
| controller + final norm | 271 |
| **total** | **1,021,711** |

---

## 5. Memory model

### 5.1 Training (FP32, single host, optional sharding, replication and host offload)

| Item | Formula | 600M value |
|---|---|---:|
| Parameters | 4·N | 2.46 GiB |
| Gradients | 4·N | 2.46 GiB |
| AdamW first moment | 4·N | 2.46 GiB |
| AdamW second moment | 4·N | 2.46 GiB |
| **training state, no activations** | 16·N | **9.84 GiB** |

Engine observation: at 600M, 16·N is 9.84 GiB. A single 8 GiB card only fits because the trainer can
place AdamW moments (and optionally weights) in pinned host RAM and shard layers across visible
GPUs (`22d99c4`). The measured 600M gate ran at batch 1 × 4 on one 8 GiB GTX 1080 with 5.04 GiB of
moments in RAM; weights and gradients stayed on the device (2.52 GiB each). The same shape runs at
0.31 steps/s, of which 2.88 s is the offloaded optimizer. A full-size batch, two-GPU 600M and
training-batch step time are still unmeasured.

When the model already fits one card, `--replicate` is the faster multi-GPU mode: the full model
lives on every device, the batch is split, and one contiguous all-reduce plus weight publish runs
per step (46 MB at 6M). Measured 6M on two GTX 1080s: 54.1 ktok/s at global batch 32 and
40.1 ktok/s at global batch 16, both 1.27× the same shapes before the 2026-12-14 kernel work;
one card reaches 35.4 ktok/s at batch 16. Layer sharding at the same size reaches only
2.4 ktok/s because per-layer peer transfers dominate.

### 5.2 DeltaNet adjoint history (the dominant activation)

The backward pass needs every intermediate state:

```
per layer:  batch × delta_heads × sequence × head_dim² × 4 bytes
```

| Geometry | batch × seq | Per layer | Layers | Total |
|---|---|---:|---:|---:|
| 6M (heads 8, d 32) | 8 × 128 | 32 MiB | 5 | 160 MiB |
| 6M | 16 × 128 | 64 MiB | 5 | 320 MiB |
| 600M (heads 20, d 64) | 2 × 32 | 20 MiB | 18 | 360 MiB |

**Contradiction (resolved):** `README.md` stated 40 MiB per 600M layer (720 MiB total) at batch 2
× 32. Recomputing `2·20·32·64²·4 = 20,971,520 B = 20 MiB` gives half that. The device trainer's own
allocation is `batch * delta_heads * sequence * state_size` floats
(`cuda_trainer.cu`, `history_floats`), i.e. 20 MiB. The README figure was wrong by 2× and has been
corrected in this documentation pass; the formula and the code agree, so 20 MiB is the value to
plan with. (An earlier draft of this document attributed the error to `docs/architecture.md`; the
40 MiB text is in `README.md`.)

### 5.3 Attention backward buffers

```
P and W: 2 × batch × attention_heads × sequence × max_keys floats
max_keys = local_window + historical_blocks · historical_block_size
         = 1,024 at 600M (512 + 4·128), 64 at 6M (32 + 2·16)
```

This is the size of the device allocation (`cuda_trainer.cu`, `per_position`). The CPU key set is
the smaller de-duplicated union, but the device buffers are sized by the upper bound.

600M, batch 2, seq 32: `2 × 2 × 20 × 32 × 1024 × 4 = 10.5 MB` per attention layer. Small compared
with the DeltaNet history.

### 5.4 Decode state (inference)

| Item | Formula | 600M | 6M |
|---|---|---:|---:|
| DeltaNet state | layers·A_h·d²·4 B | 18·20·4096·4 = 5.90 MB | 5·8·1024·4 = 160 KiB |
| KV cache per token | attention_layers·2·A_kv·d·4 B | 6·512·4 = 12,288 B | 1·128·4 = 512 B |
| KV cache at 2,048 | per token × 2048 | 24 MiB | 1 MiB |
| KV cache at 8,192 | per token × 8192 | 96 MiB | 4 MiB |
| Engram rows touched | 2·F·4 B | 2 KiB | 128 B |

The KV cache is a **ring buffer** keyed by absolute position: `slot = row·capacity + (pos mod
capacity)`, with a parallel `slot_positions` array so a lookup by absolute position is exact while
retained and reports a miss once evicted. Capacity may exceed the trained context (commit
`e5b4729`); the CLI warns that text beyond the trained context is extrapolation.

### 5.5 Decode compute (calculated, not measured for 600M)

```
MACs per token = parameters actually read + attention/state arithmetic

600M: 514,409,035  backbone non-embedding (all read)
    +     328,192  Engram: 2 rows x 256 + 256x1280 projection
    +  81,920,000  output projection (tied embedding)
    +  15,728,640  GQA scores and values, 6 layers x 2 x 20 x 1,024 x 64
    +   4,423,680  DeltaNet recurrence, 18 layers x 20 heads x 3 x 64^2
    = 616,809,547 MAC  ≈ 1.23 GFLOP/token

   6M:   4,643,349  backbone non-embedding
    +       4,128  Engram: 2 rows x 16 + 16x256 projection
    +   1,048,576  output projection
    +      32,768  GQA scores and values, 1 layer x 2 x 8 x 64 x 32
    +     122,880  DeltaNet recurrence, 5 layers x 8 heads x 3 x 32^2
    =   5,851,701 MAC  ≈ 11.7 MFLOP/token
```

The Engram term is the one place where parameter count and per-token work diverge by orders of
magnitude: the tables hold 64,000,000 weights (9.7% of the model) but a token reads two 256-wide
rows plus the projection. Treating all 64M as touched would overstate decode FLOPs by 5%.

Training cost per token is ≈ 3× the forward (forward + 2× backward ≈ 6N total), but there the
Engram **table gradients** are sparse: only the two touched rows receive a gradient.

CPU decode is memory-bound, not FLOP-bound: a token streams every weight once. The measured 6M
step moves 24.36 MB in 2.1–2.9 ms, i.e. **8.4–11.6 GB/s** effective. Applying that bandwidth to the
2.46 GiB of 660M weights gives **~230–315 ms/token ≈ 3.2–4.4 tok/s**; at an optimistic single-core
15 GB/s it would be ~5.7 tok/s. The 6M number is measured; the 660M range is calculated and has
never been benchmarked. Do not quote a single figure for it.

---

## 6. Complexity summary

| Component | Time per token | State per token | Notes |
|---|---|---|---|
| Embedding | O(H) gather | 0 | tied |
| Engram | O(2F + FH) = 328,192 MAC | 0 | 2 rows, 1 matvec |
| DeltaNet layer | O(5H² + 2H·A_h + 3H·K + 3A_h·d²) ≈ 8.50M MAC | 0 | five H×H projections, then 3·d² per head |
| GQA layer | O(2H² + 2H·A_kv·d + 2A_q·K(t)·d) ≈ 6.55M MAC at 1,024 keys | 2·A_kv·d floats | window+history, ≤1,024 keys |
| SWiGLU | O(3·H·I) = 14.25M MAC | 0 | dominant per-layer term |
| Output | O(V·H) = 81.92M MAC | 0 | dominant single matmul |
| Controller | O(2H) | 0 | two dot products per layer |

**Where the 660,329,035 parameters sit** (share of weights, not share of per-token work):

| Group | Parameters | Share |
|---|---:|---:|
| FFN, 24 layers | 342,097,920 | 51.8% |
| DeltaNet, 18 layers | 148,700,160 | 22.5% |
| Tied output/embedding | 81,920,000 | 12.4% |
| Engram tables + projection | 64,000,000 | 9.7% |
| GQA, 6 layers | 23,608,320 | 3.6% |
| Norms, controller, conv | 2,635 | 0.0004% |

The FFN dominates both weights and per-token MACs. The Engram dominates neither: it is 9.7% of the
weights and 0.05% of the arithmetic. Any optimisation plan should be read against this table —
freeing Engram memory saves 512 MB of optimizer state, but it cannot make decode faster.

---

## 7. Measured decode performance (6M, CPU, FP32)

Hardware: 12-core workstation, MinGW-w64 GCC 16.2, `-O3 -DNDEBUG`, single process.

| Commit | Change | Tokens/s | ms/token |
|---|---|---:|---:|
| before `d17cd0a` | bounds-checked accessors in `rms_norm`, partial_sort sampler | ~105 | 9.5 |
| `d17cd0a`+`b486391` | contiguous norm, float4 matvec | ~180 | 5.5 |
| `b486391` | column-sliced matvec team, heap top-k, terminal-only flush | **345–480** | **2.1–2.9** |

Per-layer profile from `chimera_generate --profile` at 6M (per layer, then × 6 layers):

```
mixer (DeltaNet or GQA)   0.15 ms   → 0.9 ms/token across 5 D + 1 A
ffn                       0.17 ms   → 1.0 ms/token
norms, gates, residual    <0.01 ms  → negligible
head (logits 4096×256)             0.07 ms
```

The step is **memory-bandwidth bound**: 24.36 MB of weights are streamed per token, which at
2.2 ms/token is 11.1 GB/s effective — near the practical single-socket limit. Further CPU gains
require *not* reading all weights (quantisation, sparsity, batching), not better arithmetic.

---

## 8. Initialisation (all layers)

| Tensor | Distribution |
|---|---|
| `Linear` weights (`q,k,v,z,o,gate,up,down`) | uniform ±√(6/(in+out)) |
| `token_embedding` | uniform ±√(6/(V+H)) |
| RMSNorm `w` | constant 1.0 |
| `controller.scorer` | uniform ±1/√H |
| `controller.slopes` | constant 1.0 |
| `controller.layer_logits` | constant 0.0 |
| Engram tables | uniform ±0.01 |
| Engram projection | uniform ±√(6/(F+H)) |
| DeltaNet q/k/v convolution | constant `1/K` (box average), trainable |

All from one splitmix64 counter seeded by the config seed (`ParameterStore`), so a seed
deterministically reproduces the whole registry. Duplicate parameter names are **rejected**, not
merged: the tied output projection is obtained by using the same `token_embedding` parameter in
the logits matmul (`ops::matmul_transpose_b` on the tape, `gemm_nt` on device), so it is counted and
trained once. Inference caches a contiguous transposed copy in `ChimeraModel::output_weights_`,
which is derived data, not a parameter.

---

## 9. Precision

- FP32 everywhere: host tensors, device tensors, KV cache, DeltaNet state, Engram tables.
- No BF16, FP16, TF32, FP8, loss scaling or accumulated-precision variant exists.
- The GPU trainer accumulates gradient-norm partials in float and widens the block total to double
  before the atomic (commit `d17cd0a`); the CPU path accumulates in double.
- Any precision change is an arithmetic change and therefore must pass `--check`
  (`ENGINEERING_REQUIREMENTS.md` §gate).

---

## 10. Contradictions and unverified claims

1. **DeltaNet adjoint memory.** `README.md` stated 40 MiB/layer at batch 2 × 32 for 600M;
   recomputation and the trainer's allocation give 20 MiB. The README is corrected; recorded in
   §5.2. The formula is the authority.
2. **"No CUDA backend" claims.** `docs/architecture.md` (the 600M section) and the old `README.md` intro
   stated that no CUDA backend exists and no model layer runs on GPU. Both were true at the commit
   that wrote them and are now false: a complete device trainer exists
   (`src/train/cuda_trainer.cu`) and was measured on two cards. Both files carry a correction in
   place.
3. **"~50 tokens/s" for the 6M text run.** `docs/architecture.md` used 50 tok/s to extrapolate CPU
   cost. That was the CPU *training* step rate at 1M, not decode; current 6M decode is
   345–480 tok/s. Do not reuse the extrapolation.
4. **"660M" vs "600M".** The model is called 600M but is 660,329,035 parameters including Engram.
   The backbone alone is 596.3M. Both names are used in the tree; this document always states which.
5. **Architecture version label.** "v0.2" is not in the tree (§1). It is the owner's name for the
   current geometry.
6. **Engram table row counts are not powers of two** (99,488 and 149,232 are 4× 24,872 and 4×
   37,308). The hash uses modulo division, not masking. Do not "optimise" them to powers of two
   without acknowledging that it changes every lookup.
7. **`historical_attention_blocks` are absolute block numbers × block size.** `[0,16,32,48] × 128`
   covers tokens 0–127, 2048–2175, 4096–4223, 6144–6271. They are not relative to the query and they
   are not contiguous with each other. Whether this was intended as "strided memory" is not
   recorded — it is an open design question (`DECISIONS_AND_OPEN_QUESTIONS.md`).
