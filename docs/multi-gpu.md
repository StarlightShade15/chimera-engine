# Training Chimera on two GPUs

The CUDA trainer supports synchronous training across visible GPUs on one host. The
instructions below target two GTX 1080 cards. The Windows build compiled for `sm_61`.
Measured on 2026-12-14 on two GTX 1080 8 GiB cards (CUDA 12.8, 15 GiB host RAM), at 6M
with batch 4 x 32, micro-batch 1, sequence 32, recompute and no offload:

- `--check`: PASS, loss relative error 9e-8, worst gradient relative error 7.2e-6.
- 60-step run: 17.66 steps/s (range per 10-step report 2,418-2,485 tok/s); a 100-step
  run printed 18.2 steps/s. Checkpoint save at step 30 and 60, and resume to 120, worked.
- 600M one-step `--check` on one of the cards (batch 1 x 4, moments offloaded): PASS, loss
  relative error 8e-8, worst gradient relative error 3.4e-5. Two steps took 6.47 s
  (0.31 steps/s): forward 26-28 ms, backward 0.31-0.34 s, optimizer 2.88 s. The optimizer
  is dominated by host-offloaded moments at this tiny batch; step time at a real training
  batch is still unmeasured.
Earlier single-card benchmarks in the README predate this change.

## Build on Linux

Use the CUDA 12.8 compiler for Pascal. The maximum CUDA version in a rental listing
doesn't identify the installed compiler. From the extracted source directory, run

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release \
  -DCHIMERA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cmake --build build-gpu --target chimera_gpu_train chimera_gpu_probe -j2
```

Adjust the compiler path to the installed toolkit. Device indices follow CUDA visibility.
One process controls both GPUs and writes one checkpoint. The default device list is `0`.

## Start with the small model

Use the same corpus and tokenizer for the comparison and training. Omit the tokenizer
argument for byte input. This example uses a 4,096-token BPE vocabulary.

```sh
set -- --model configs/chimera-6m.json --data /workspace/stories.txt \
  --tokenizer /workspace/stories.tok --devices 0,1 --batch 4 --micro-batch 1 \
  --sequence 32 --activations recompute --vram-mb 7168 --ram-mb 6144 --auto-offload

./build-gpu/chimera_gpu_train "$@" --check &&
./build-gpu/chimera_gpu_train "$@" --steps 100 --report-every 10 \
  --checkpoint /workspace/chimera-6m.ckpt --checkpoint-every 50 --resume
```

Here each GPU processes one row per pass. Two passes produce one global update over
128 positions before padding. `--check` compares the initial loss and reduced gradients
with CPU autograd and exits. It does not exercise the optimizer, checkpoint round trip or
long-run stability. It uses a CPU configuration with the requested context up to the
model's target context. The serialized configuration stays unchanged.

For the full model, a conservative starting shape is `--model configs/chimera-600m.json
--devices 0,1 --batch 2 --micro-batch 1 --sequence 8 --activations recompute
--vram-mb 7168 --ram-mb 6144 --auto-offload`. Use a matching corpus and tokenizer.
This is a proposed starting shape. The 2,048-token training context is much more demanding.
Even with recomputation, one full DeltaNet layer history and dense attention scratch must fit.
The CPU comparison also needs host storage for parameters and both sets of gradients.

## How work is divided

- `--batch` is global. The planner picks the largest per-device microbatch up to
  `--micro-batch` that fits the selected budgets. Rows are distributed round-robin.
  If there are fewer rows than GPUs, remaining GPUs still own and update tensors.
- Each layer tensor has one owner. Two staging slots prefetch the next layer from
  other devices or pinned host memory. Embeddings, Engram, the controller and final
  norm are replicated. The GPUs each retain all parameter gradients.
- Loss and gradients use the global count of non-ignored targets. After all passes,
  each owner sums its gradients, using bounded transfers. The trainer combines the
  squared norms across owners and applies a single clip factor. A nonfinite loss or
  gradient skips the entire update. Owners run AdamW once, then publish the replicated
  weights. PCIe traffic can dominate small runs. No NCCL service is required.
- GPU saves and resumes stream one tensor or moment at a time in the existing FP32
  format. The device layout can change across resumes. Keep the same corpus, tokenizer,
  sequence length, seed, shard order, weights and schedule options for continuity.
  A full checkpoint uses about 7.38 GiB plus metadata. A replacement temporarily needs
  space for both files.

## Memory and training options

| Option | Effect |
| --- | --- |
| `--vram-mb N` | Limit planned allocations per GPU. The planner also leaves 256 MiB of current free memory for runtime overhead. |
| `--arena-mb N` | Cap the automatically sized scratch arena on each GPU. |
| `--ram-mb N` | Cap total planned host offload buffers. The corpus, initialization, CPU comparison, checkpoint I/O and driver allocations are additional. |
| `--activations auto` | Prefer keeping activations when the selected microbatch fits, otherwise replay each layer during backward. |
| `--activations keep` | Retain layer intermediates and DeltaNet histories on each GPU. |
| `--activations recompute` | Save layer inputs and replay into one reusable workspace, including DeltaNet and sparse attention. |
| `--activations host` | Store full layer intermediates in pinned RAM and restore them in reverse order. Large jobs can exceed the host pinning limit. |
| `--auto-offload` | If one row per device cannot fit, try offloading AdamW, then layer weights, then both. Respect explicit placement and budget limits. |
| `--offload-optimizer` | Keep moments in RAM. Update in bounded FP32 chunks on the owning GPU. |
| `--offload-weights` | Place transformer layer weights in pinned RAM and prefetch them for forward and backward. |
| `--checkpoint-dtype fp16` or `bf16` | Experimental packed storage for replay inputs. Arithmetic and persistent weights remain FP32. |
| `--moments-int8` | Experimental signed 8-bit host moments with one scale per 256 elements. Decoded values are saved as FP32. |
| `--memory-detail` | Show each tensor's byte count, owner and placement, plus full saved bytes per layer. |
| `--profile` | Print timings for sections on the first GPU, global reduction and update times, transfer payload across all GPUs and arena high-water marks. Synchronization affects timings. |
| `--schedule cosine --warmup 100 --min-lr 3e-5` | Use the CPU schedule implementation at the absolute optimizer step. Linear and constant schedules are also available. |

Packed checkpoints and 8-bit moments are lossy. Neither is chosen automatically.
Compare with FP32 before relying on convergence. The transfer counter covers weight
prefetch, saved activations, gradient reduction, AdamW offload and weight publication.
Driver staging, token uploads and file I/O are excluded. The plan is selected at startup.
The trainer preserves the requested sequence length and global batch.

Both trainers accept repeated `--shard file.ctok` in place of text input.
Use `--shard a.ctok --shard-weight 2 --shard b.ctok` to sample the first shard twice
per natural pass. Shards already contain token IDs. Supplying the matching tokenizer
stores it in the checkpoint for generation. The CPU trainer also accepts
`--checkpoint-layers` to replay layers during backpropagation.
