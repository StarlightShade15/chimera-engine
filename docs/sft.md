# Instruction tuning (SFT)

The pretraining objective gives this engine a model that continues text. It does not give it a
model that answers. Measured on the 109k-step 6M checkpoint with `chimera_generate --eval`
against `data/sft/facts-eval-seen.tsv`:

```
Which city is the capital of France?   -> ""I'm going to explore the
Tell me the capital of the United Kingdom. -> "“You can do it!”"
What is the capital of Chile?          -> ""It's so pretty! I think i
0/20 exact, 0/20 containing the answer
```

Every question is treated as a story opening. That is the state this directory exists to change.

## What a record looks like

`chimera_sft_build` is the single source of truth; the tables in
`tools/chimera_sft_build.cpp` generate three artefacts:

```
data/sft/facts.jsonl          2394 ShareGPT-style records, one JSON object per line
data/sft/facts-train.txt      the same records in the chat template the trainer reads
data/sft/facts-eval-seen.tsv  20 held-out phrasings of trained facts
data/sft/facts-eval-unseen.tsv 20 items the fine-tune never sees
```

A JSONL record:

```json
{"id":"sft-0","messages":[
  {"role":"user","content":"What is the capital of France?"},
  {"role":"assistant","content":"The capital of France is Paris."}]}
```

The trainer does not parse JSON; `facts-train.txt` is the same record rendered through the
template `chimera_generate --eval` feeds at inference time:

```
User: What is the capital of France?
Assistant: The capital of France is Paris.
```

Keep the two in step: a model trained on one template and evaluated on another is measuring the
template.

## Why the corpus is shaped this way

- **Six question phrasings per fact.** One string per fact teaches a lookup keyed on that
  string; six teaches the shape of a capital question.
- **Full-sentence answers in three rotations.** A one-word answer teaches the model that a reply
  ends at the first noun.
- **Refusals.** Eight unanswerable questions ("What is the capital of Narnia?") with two refusal
  sentences each. A 6M model that never sees a refusal answers every capital question with
  whichever capital it saw most.
- **Multi-turn dialogues.** Three exchanges per dialogue so the assistant keeps answering after
  it has already answered once.
- **Two-digit plus one-digit addition only, 0–99 × 0–9.** The held-out split includes two-digit
  plus two-digit with carries, which is generalisation, not recall.
- **Ten capitals held out of training entirely** so `facts-eval-unseen.tsv` measures whether the
  model invents an answer when it has none — the failure mode a model this size hits first.

Sizes, from the generator: 2,394 records, 148,670 characters, of which 50.8% are assistant
turns (the part that teaches an answer). At ByteGram-4096 that is roughly 42k tokens, under two
epochs at 200 steps of 512 tokens.

## Running the experiment

```bash
./chimera_sft_build --out data/sft

./chimera_generate --model configs/chimera-6m.json --checkpoint base.ckpt \
  --tokenizer data/bytegram-4096.tok --eval data/sft/facts-eval-seen.tsv

./chimera_train --model configs/chimera-6m.json --data data/sft/facts-train.txt \
  --tokenizer data/bytegram-4096.tok --checkpoint sft.ckpt --resume \
  --batch 8 --sequence 64 --steps 109200 --lr 0.0002 --lr-schedule constant --save

./chimera_generate --model configs/chimera-6m.json --checkpoint sft.ckpt \
  --tokenizer data/bytegram-4096.tok --eval data/sft/facts-eval-seen.tsv
```

`--lr-schedule constant` is not laziness. With `--resume`, `--steps` is the absolute horizon, so
a cosine schedule started at step 109,000 with `--steps 109200` spends the whole fine-tune at the
floor LR; a `--lr 0.001` run printed `lr 0.000100` at every step and the loss still collapsed to
0.44, i.e. it trained on the floor. Constant LR at 2e-4 for a few hundred steps is the honest
shape until the schedule gets a separate origin for fine-tunes.

## Known limits, stated rather than hidden

- **Loss covers question tokens too.** Roughly half of every window teaches the model to
  reproduce a question it is handed at eval time. If facts do not stick, prompt masking (loss on
  the assistant span only) is the next change, and it belongs in the corpus layer — a parallel
  mask array loaded with the tokens — not in a regex inside the loss.
- **No rehearsal by default.** At this size, fine-tuning on instructions alone destroys
  story-writing within a few hundred steps. `--stories corpus.txt --story-mix N` interleaves N
  story paragraphs per ten records into `facts-mixed.txt`; the trade-off is that rehearsal dilutes
  the instruction signal.
- **Catastrophic forgetting is the expected failure**, not a bug: 6.09M parameters holding a
  language model have very little spare capacity for a second distribution. The experiment is
  designed to say *how much* breaks, not to pretend it will not.
- **This does not make a chatbot.** It measures whether the architecture can hold facts at 6M and
  whether a chat template shifts behaviour at all. A conversational model needs a 600M-scale run
  on a Q&A corpus, which is a separate decision.
