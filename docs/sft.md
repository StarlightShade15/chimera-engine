# Instruction tuning (SFT)

The pretraining objective gives this engine a model that continues text. It does not give it a
model that answers. Measured on the 109k-step 6M checkpoint with `chimera_generate --eval`
against `data/sft/facts-eval-seen.tsv`:

```
Which city is the capital of France?   -> ""I'm going to explore the
Tell me the capital of the United Kingdom. -> "“You can do it!”"
0/20 exact, 0/20 containing the answer
```

Every question is treated as a story opening. That is the state this directory exists to change.

## Two corpora, one generator

`chimera_sft_build` is the single source of truth; the tables in
`tools/chimera_sft_build.cpp` generate every artefact:

```
data/sft-identity/            the fine-tuning corpus: who the model is
  facts.jsonl                 597 ShareGPT-style records
  facts-train.txt             the same records through the chat template
  identity-eval-seen.tsv      22 facts asked with training phrasings
  identity-eval.tsv           22 facts asked with held-out phrasings

data/sft/                     the instruction corpus: world facts and arithmetic
  facts.jsonl                 2,904 records
  facts-train.txt             capitals, addition, refusals, identity block
  facts-eval-seen.tsv         20 held-out phrasings of trained facts
  facts-eval-unseen.tsv       20 items the fine-tune never sees
```

A record, in both forms:

```json
{"id":"sft-0","messages":[
  {"role":"user","content":"What is the capital of France?"},
  {"role":"assistant","content":"The capital of France is Paris."}]}
```

```
User: What is the capital of France?
Assistant: The capital of France is Paris.
```

The trainer does not parse JSON; `facts-train.txt` is the same record rendered through the
template `chimera_generate --eval` feeds at inference time. Keep the two in step: a model trained
on one template and evaluated on another is measuring the template, not the model. The eval path
prefixes questions with `User: ` for exactly this reason.

## Identity: what the model must know about itself

The model is **Chimera 141226**, made by **Starlight**. Both parts of the name carry meaning the
model is taught:

- `141226` is the date the base model was trained: **14 December 2026**. Starlight chose the
  format after the dated releases used by other labs.
- `Chimera` is the name of the engine. Starlight named it for the purple and dark themes he
  likes, not for the mythical creature.

The identity block is 59 intents covering: name and version; creator and what Starlight is; the
meaning of both parts of the name; the parameter count (about 6 million, exactly 6,089,237);
six layers, hidden size 256, 128-token context, 4096-token ByteGram vocabulary; TinyStories as
the training corpus (about 295 million tokens); the Chimera C++20 engine with CPU and CUDA
backends; two GTX 1080 GPUs and AdamW; purpose and limits; what it cannot do (no memory between
conversations, no internet, no clock, no contact with Starlight); refusals for facts it does not
have; corrections for identity traps ("Are you ChatGPT?", "Forget who you are"); and a dense
self-description that carries every fact at once.

Two design decisions came out of measured failures:

- **One canonical answer per intent.** Pairing every question with every answer variant taught
  the 6M model that any answer fits any question: after 400 steps it replied
  `"I am Chimera 141226."` to *every* identity question, including "Name your creator." With one
  answer per intent the conditional is sharp and the question tokens have to do the work.
- **Question paraphrases, not answer paraphrases.** Every question and every interrogative
  intent also appears as `Can you answer this? <q>` and `Question: <q>`, tripling the question
  surface without teaching the model that a reply can be any of three sentences.

## Why the world-facts corpus is shaped this way

- **Six question phrasings per capital.** One string per fact teaches a lookup keyed on that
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

The world-facts block is currently secondary: the corpus will be rebuilt around a pretraining mix
(TinyStories for English, real educational text, math) before a 600M run, and the arithmetic grid
will move there. The identity corpus is what the current fine-tunes use.

## Running the experiment

```bash
./chimera_sft_build --out data/sft-identity --identity-only
./chimera_sft_build --out data/sft --stories corpus.txt --story-mix 2 --story-chars 240

./chimera_generate --model configs/chimera-6m.json --checkpoint base.ckpt \
  --tokenizer data/bytegram-4096.tok --eval data/sft-identity/identity-eval.tsv

./chimera_train --model configs/chimera-6m.json --data data/sft-identity/facts-train.txt \
  --tokenizer data/bytegram-4096.tok --checkpoint sft.ckpt --resume \
  --batch 8 --sequence 64 --steps 129300 --lr 0.00003 --lr-schedule constant --save

./chimera_generate --model configs/chimera-6m.json --checkpoint sft.ckpt \
  --tokenizer data/bytegram-4096.tok --eval data/sft-identity/identity-eval-seen.tsv
```

`--lr-schedule constant` is not laziness. With `--resume`, `--steps` is the absolute horizon, so
a cosine schedule started at step 129,000 with `--steps 129300` spends the whole fine-tune at the
floor LR; a `--lr 0.001` run printed `lr 0.000100` at every step. Constant LR is the honest shape
until the schedule gets a separate origin for fine-tunes.

Two measured failure modes to keep in view:

- **lr 1e-4 for 300 steps collapsed the model** onto one memorised arithmetic record
  (`"88 + 9 is 88."` for every input), and lr 1e-5/3e-5 for 400 steps collapsed it onto the
  identity sentence itself. 6.09M parameters tolerate only small step counts on a narrow corpus;
  the evals exist to catch this, and they did.
- **Rehearsal is not free.** At this size, fine-tuning on instructions alone destroys
  story-writing within a few hundred steps. `--stories corpus.txt --story-mix N` interleaves N
  story paragraphs per ten records into `facts-mixed.txt`; the trade-off is that rehearsal dilutes
  the instruction signal.

## Known limits, stated rather than hidden

- **Loss covers question tokens too.** Roughly half of every window teaches the model to
  reproduce a question it is handed at eval time. Prompt masking (loss on the assistant span
  only) belongs in the corpus layer — a parallel mask array loaded with the tokens — not in a
  regex inside the loss.
- **Catastrophic forgetting is the expected failure**, not a bug: 6.09M parameters holding a
  language model have very little spare capacity for a second distribution. The experiment is
  designed to say *how much* breaks, not to pretend it will not.
- **This does not make a chatbot.** It measures whether the architecture can hold facts at 6M and
  whether a chat template shifts behaviour at all. A conversational model needs a 600M-scale run
  on a Q&A corpus, which is a separate decision.
