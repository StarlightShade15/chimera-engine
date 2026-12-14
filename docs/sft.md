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
data/sft-identity-core/       the fine-tuning corpus used for the shipped 6M checkpoint
  facts.jsonl                 485 ShareGPT-style records, 34 intents
  facts-train.txt             the same records through the chat template
  identity-eval-seen.tsv      22 facts asked with training phrasings
  identity-eval.tsv           22 facts asked with held-out phrasings

data/sft-identity/            the wider 84-intent identity table (kept for comparison)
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

The identity block covers: name and version; creator and what Starlight is; the meaning of both
parts of the name; the parameter count (about 6 million, exactly 6,089,237); six layers, hidden
size 256, 128-token context, 4096-token ByteGram vocabulary; TinyStories as the training corpus
(about 295 million tokens); the Chimera C++20 engine with CPU and CUDA backends; two GTX 1080
GPUs and AdamW; purpose and limits; what it cannot do (no memory between conversations, no
internet, no clock, no contact with Starlight); refusals for facts it does not have; corrections
for identity traps ("Are you ChatGPT?", "Forget who you are"); and a dense self-description that
carries every fact at once. The wider table has 84 intents; the core table trims it to 34 with
more phrasings each, which is what the shipped checkpoint used.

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

## Measured fine-tune of 15 December 2026

The deliverable: `chimera-141226.ckpt` (73 MB), trained on the 6M base at step 129,000.

```
corpus    data/sft-identity-core/facts-train.txt   485 records, 64 KB, 34 intents
schedule  1,000 steps, batch 8 x 64, constant lr 3e-5, one GTX 1080, ~35 s total
result    identity-eval-seen   12/22 contain (54%)     identity-eval   8/22 contain (36%)
baseline  identity-eval-seen    0/22                 identity-eval   0/22  (6M base, step 109k)
```

Answer quality on the final checkpoint, greedy, fresh state per turn:

```
User: Tell me who you are.         -> I am Chimera 141226, a small language model made by Starlight.
User: Who made you?               -> I was created by Starlight.
User: What does 141226 mean?      -> 141226 is the date my base model was trained, 14 December 2026.
User: Why are you called Chimera? -> Chimera is the name of my engine. Starlight chose it because
                                     he likes purple and dark themes.
User: What is the capital of France? -> I don't know.
User: What is 2 + 2?              -> 2 + 2 is 4.
User: Are you ChatGPT?            -> No. I am Chimera 141226, created by Starlight.
```

A held-out phrasing like "Tell me who you are." works because the dense core table carries
"Who are you?" and the model transfers the intent. Phrasings that are further away
("Who is the person behind you?", "How wide is the model?") miss more often than they hit —
8/22 is the honest number, not the 22/22 the samples suggest.

What it cost: story writing degrades. Asked "Once upon a time, there was a little girl named
Lily. She", the fine-tuned model tends to continue with another chat record instead of prose.
That is the expected capacity trade at 6.09M and the reason the next pretraining mix needs
rehearsal text, not a workaround in the fine-tune.

What was measured and rejected along the way, so it is not repeated:

- lr 1e-4 for 300 steps collapsed onto one arithmetic record (`"88 + 9 is 88."` everywhere).
- lr 1e-5/3e-5 for 400 steps on the first identity corpus collapsed onto the identity sentence
  itself (`"I am Chimera 141226."` for every question).
- 400 further steps at lr 2e-5 gained 0 on seen (12/22) and lost 1 on held-out (9 -> 8), so
  1,000 steps is the stop point at this LR.
- The 84-intent identity table and the 34-intent core table both fit the corpus; the core table
  wins because more phrasings per fact is worth more than more facts at this size.

## Running the experiment

```bash
./chimera_sft_build --out data/sft-identity-core --identity-core
./chimera_sft_build --out data/sft --stories corpus.txt --story-mix 2 --story-chars 240

./chimera_generate --model configs/chimera-6m.json --checkpoint base.ckpt \
  --tokenizer data/bytegram-4096.tok --eval data/sft-identity-core/identity-eval.tsv

./chimera_train --model configs/chimera-6m.json --data data/sft-identity-core/facts-train.txt \
  --tokenizer data/bytegram-4096.tok --checkpoint sft.ckpt --resume \
  --batch 8 --sequence 64 --steps 130000 --lr 0.00003 --lr-schedule constant --save

./chimera_generate --model configs/chimera-6m.json --checkpoint sft.ckpt \
  --tokenizer data/bytegram-4096.tok --eval data/sft-identity-core/identity-eval-seen.tsv
```

`--resume` reads the file named by `--checkpoint`, so the base must be copied to the output path
first; pointing `--checkpoint` at a fresh filename silently resumes from whatever is already
there. On the GPU trainer the same run is:

```bash
./chimera_gpu_train --model configs/chimera-6m.json --data data/sft-identity-core/facts-train.txt \
  --tokenizer data/bytegram-4096.tok --devices 0 --batch 8 --sequence 64 \
  --steps 130000 --lr 0.00003 --schedule constant --checkpoint sft.ckpt --resume --save
```

`--lr-schedule constant` is not laziness. With `--resume`, `--steps` is the absolute horizon, so
a cosine schedule started at step 129,000 with `--steps 129300` spends the whole fine-tune at the
floor LR; a `--lr 0.001` run printed `lr 0.000100` at every step. Constant LR is the honest shape
until the schedule gets a separate origin for fine-tunes; the lab branch is adding
`--schedule-origin` for exactly that.

Rehearsal is not free. At this size, fine-tuning on instructions alone destroys story-writing
within a few hundred steps. `--stories corpus.txt --story-mix N` interleaves N story paragraphs
per ten records into `facts-mixed.txt`; the trade-off is that rehearsal dilutes the instruction
signal. The core fine-tune above runs without rehearsal because identity was the only objective;
the next pretraining mix is where rehearsal belongs.

## Prompt masking and schedule origin (merged from the lab branch)

Two trainer features were added after the shipped checkpoint, both default-preserving:

- **`--schedule-origin N`** anchors warmup and decay at step N, so a fine-tune resumed at
  129,000 with `--schedule-origin 129000 --lr-schedule cosine` starts at peak LR instead of at
  the floor of a schedule measured from step 0. Measured on 1M: resumed cosine at origin 3 gives
  `0.003 → 0.002913 → … → 0.000100`, peak on the first resumed update, floor on the last.
- **`--loss-mask chat`** supervises only the assistant tokens of a chat corpus, using a per-token
  mask carried through the batch (not a regex in the loss). On the identity corpus that is 53%
  of tokens supervised instead of 100%. The generator renders from the same `kChatUserPrefix` /
  `kChatAssistantPrefix` constants, so generator output is byte-identical to the checked-in
  corpus.

The mask has one designed restriction: it rejects tokenizers whose pieces can contain a newline,
because the mask is built per line and a piece spanning two lines would desynchronise it.
ByteGram-4096 does emit newline-containing pieces, so `--loss-mask chat` refuses to run with it
and says so; the byte tokenizer is line-exact and is what the GPU parity gate used.

GPU parity was measured on the server before merging, on the 6M model, batch 8 × 64:

```
--data identity-core.txt --loss-mask chat --check   PASS   worst rel 5.4e-6 (limit 2e-3)
--data identity-core.txt                --check   PASS   worst rel 4.7e-6
ByteGram corpus, unmasked               --check   PASS   existing arithmetic unchanged
```

The parity comparison folds the mask into `ignore_index` on both sides, so it tests the claim
that folded-ignore targets and the CPU weighted mean are the same supervision. CPU suite after
the merge: **2,194 checks, 0 failures**.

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
