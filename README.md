# PED generation traces

Step-by-step replays of how Poisson Evidence Diffusion (PED) generates single samples: PED with a reset
corrector, PED, and MDM (masked diffusion, MDLM checkpoints). Each shows which token each position is
voting for, what the model predicts, and when each position settles.

**Live site:** https://zhiheng-research.github.io/ped-generation-trace/

| Page | Data | Status |
|---|---|---|
| [`protein/`](protein/) | UniRef50 protein sequences, 256-token window | ready |
| [`qm9/`](qm9/) | QM9 molecules, SMILES of 32 tokens | ready |
| [`owt/`](owt/) | OpenWebText, 1024 GPT-2 tokens, top-p 0.9 | ready |
| [`lm1b/`](lm1b/) | One Billion Word text, 128 BERT tokens, top-p 0.9 | ready |

The root `index.html` links the pages; each page links back. The preview on each of its cards (the final
protein structure, the final molecule, the start of each text sample) is drawn from `cover.json`, which is
computed from the pages' own trace files with the pages' own `build()`, so the cover and the pages agree. Every page is plain HTML/JS with no
build step and loads its JSON traces with `fetch`, so serve the folder instead of opening files from disk:

```bash
python -m http.server 8000   # then open http://localhost:8000
```

None of the samples shown is one of the samples behind the evaluation numbers, and each page says how
its samples were picked.

## Protein (`protein/`)

- **Views**: the sequence as a residue grid coloured by residue class (hydrophobic / charged / polar or
  small; `*` = `<eos>`, `·` = `<pad>`) in three modes (evidence leader of N, model prediction x̂₀ faded by
  its probability, settle time); a space-time map of the whole run (positions across, steps down) in the
  same modes; and the ESMFold structure of the sequence the view shows, superposed on the final one
  (3Dmol.js) and coloured by pLDDT, settle time or residue class. In the evidence-leader view that sequence
  is the leading token of N where a position has votes and x̂₀ elsewhere, cut at the first `<eos>`/`<pad>`;
  in the x̂₀ view it is x̂₀; in the settle-time view it is the final sample. Structures are folded at up to
  65 steps (every step for T ≤ 64).
- **One position in full** (click a cell, a column of the map or a residue): a bar chart of the current
  votes for all 22 tokens (the κ background votes lighter), the vote counts over the steps, a 22 × T heat
  map of the posterior m, and the vote history.
- **Samplers**, in the page's order: PED κ = 0.01 + reset σ = 0.04, PED κ = 0.01 (τ-leaping), and MDM, the
  protein masked-diffusion run trained with the MDLM code (remdm repository, EMA weights). MDM goes through
  the same loop as a κ = 0 posterior: reveal_step on the τ grid of LogLinear(0, −log 1e-5), which is
  MDLM's ancestral sampler on its uniform t grid. τ grid,
  T ∈ {8, 16, 32, 64, 128, 256, 512}, top-p 1.0, seed 0, final decode sampled from m(N_K).
- **Which samples**: picked, not at random. For each setting, 64 samples were drawn on GPU with every step
  recorded. The gate is one `<eos>` then only `<pad>`, 40–254 residues, residue entropy ≥ 2.47 nats and
  longest homopolymer ≤ 7 (the last two are the 5th and 99th percentiles of real UniRef50 sequences); the
  samples that pass were folded with ESMFold. For the two PED samplers the page shows a high-quality sample
  that also shows PED correcting itself: no 10-residue stretch repeated three or more times, and among the
  five with the highest pTM those with pTM ≥ 0.43 (the mean of real UniRef50 sequences), the one with the
  most positions whose evidence leader showed another token at some step before settling on the final one
  (`runs/protein_trace_gpu/pick.py` in the PED code). For MDM, which never revises a token, it shows the
  highest pTM. MDM at T = 8 and 16 has no well-formed sample, so the page shows the best-folding residue
  prefix.
- **Files**: `<sampler>_T<T>.json`. `m` is base64 uint8 (T+1, 256, 22): the posterior at every step,
  sqrt-quantised, p = (q/255)². `x0` is base64 uint8 (T+1, 256): its exact argmax. `sig` and `bg` list,
  per step, flat (position, token, count) triples of the votes drawn from m and of the κ background
  votes. `rst` lists, per step, the positions the reset corrector cleared. The file also holds `x` (the
  final sample), `lam`, `tau`, `folds` and `atoms`. Each entry of `folds` covers one folded step:
  sequence, pTM, mean and per-residue pLDDT, and atom coordinates ×10 Å superposed on the final
  structure. `atoms` lists the atom names per residue type.

## QM9 (`qm9/`)

The protein page's layout for QM9 molecules: rows of 32 tokens (`yairschiff/qm9-tokenizer`, 40 ids) that
hold `<bos>`, a SMILES string, `<eos>` and `<pad>`. A string is decoded as in the QM9 report: `<bos>`,
`<eos>` and `<pad>` are dropped wherever they stand and RDKit parses the rest; valid = RDKit parses and
sanitizes it.

- **Views**: the token string as a grid coloured by token kind (atom / bond or ring closure / branch;
  `bos`, `eos`, `·` = `<pad>`) in the three modes (evidence leader of N, model prediction x̂₀ faded by its
  probability, settle time); a space-time map of the whole run in the same modes; the 2D structure of the
  string the current view shows (the evidence leader, i.e. the leading token of N wherever a position has
  votes and x̂₀ at the others; x̂₀; or the final sample coloured by settle time), with its decoded SMILES
  under it. Atoms and bonds link to the token positions that write them (click either). A string that
  parses but fails sanitizing (valence, aromaticity) is still drawn, with the atoms RDKit names marked; a
  string that does not parse gets RDKit's message, and the token it points at is underlined. A strip
  gives, at every step, whether the string of the current view (the evidence leader, or x̂₀; the evidence
  leader in the settle-time view) is a valid molecule, parses but fails RDKit's checks, or does not parse.
- **One position in full**: the protein page's bar chart of the current votes (κ background lighter), vote
  counts over the steps and heat map of m, over the tokens that get model votes or m ≥ 0.02 at that
  position at some step; in the bar chart a last bar, “rest”, adds up the votes of the other ids (κ
  background votes, which are spread over all 40).
- **Samplers**, in the page's order: PED κ = 0.03 + reset σ = 0.04 and PED κ = 0.03 (τ-leaping), the same
  25k-step checkpoint (EMA weights), and MDM, the guidance-repository MDLM run of the QM9 report (EMA weights)
  through the same loop as a κ = 0 posterior (reveal_step on the τ grid of LogLinear(0, −log 1e-3), as in
  the report). τ grid, T ∈ {8, 16, 32, 64, 128, 256} (the report's grid), top-p 1.0, β = 1, seed 1 (PED) or
  0 (MDM), final decode sampled from m(N_K). Drawn on CPU; the traced sampler gives exactly the samples of
  the evaluation code for the same seed and batch.
- **Which samples**: the PED traces are **picked, not at random, so that the evidence leader spells a
  molecule for much of the run**. With κ = 0.03 the background votes (V κ = 1.2 per unit of Λ, about as many
  as the model's while Λ is small) keep the leader string of a typical sample from parsing until the last
  steps: in the median sample it can be drawn at only 6–11% of the steps. So for each setting a pool was
  drawn (8192 samples at T = 8, 4096 at T = 16 and 32, 2048 at T ≥ 64); among its valid molecules that are
  not in QM9, the 8–40 whose leader string parses (can be drawn) at the most steps were short-listed, and one
  was picked by eye for its rings and for the edits PED makes to the drawn molecule on the way. The page
  names the pool, the counts, at how many steps this leader can be drawn against the pool's median, and
  what the molecule has. The MDM traces are single random samples (the first of a batch of 16), valid or
  not. Each page also quotes the valid share of the 2048 evaluation samples of the same setting.
- **Files**: `qm9/<sampler>_T<T>.json`, the protein format (`m` is (T+1, 32, 40)) without folds, plus
  `mols` (one entry per distinct token row: SMILES `s`, status `st` = ok / chem / syn / empty, RDKit
  message and marked positions, 2D atoms and bonds superposed on the final molecule, position → atom and
  position → bond maps, QED, novelty) and, per frame 0 … T+1, `mx0` and `mlead`, the entries of x̂₀ and of
  the evidence leader.

## OWT (`owt/`)

- **Three views of the same sample**, scrubbable step by step:
  - the evidence leader at each position (the token with the most votes in the count vector N);
  - the model's prediction x̂₀ (argmax of the posterior m), shaded by its probability;
  - the settle time: the step after which each final token never changes.
- **Per-position detail**: click any token to see its vote counts and its posterior
  probabilities over the steps, plus the full vote history.
- **Samplers**, in the page's order: PED κ = 1e-6 + reset σ = 0.04, PED κ = 1e-6 (τ-leaping), and MDM
  (the official `kuleshov-group/mdlm-owt` checkpoint). All use the τ grid, top-p 0.9, sequence length 1024;
  T ∈ {8, 16, 32, 64, 128, 256, 512} for PED, T ∈ {64, 512} for MDM.
- **Which samples**: every PED trace is **picked for readability, not at random**. For each sampler and T, a
  pool was drawn on GPU (κ = 1e-6, the same checkpoint for both samplers; 1024 samples at T = 8 and 16, 512 at
  32, 256 at 64 and 128, 128 at 256 and 512), scored by GPT-2 Large perplexity and unigram entropy, and the
  lowest-perplexity ones with entropy ≥ 5.0 were read; the one shown is a coherent document without invented
  quotes from real people. The page gives its perplexity, its rank, the median of the pool, and how many
  documents it spans if more than one. The MDM traces are single random samples drawn on CPU.
- **Files**:

| File | Contents |
|---|---|
| `owt/gpt2_byte_tokens.json` | The 344 GPT-2 tokens that are not valid UTF-8 on their own (pieces of characters such as curly quotes), as hex bytes, so the page can decode them together. |
| `owt/<sampler>_T<T>_topp0.9_s0.json` | One trace: for every step, the posterior's top-k tokens and probabilities and its entropy at every position (`top_tok`, `top_p`, `ent`), and the change N<sub>k+1</sub> − N<sub>k</sub> as sparse (position, token, count) triples (`dpos`, `dtok`, `dcnt`); also the Λ and τ grids, the final tokens `x`, and a token-id → string table (GPT-2 tokenizer). |

## LM1B (`lm1b/`)

The page of `owt/` for the One Billion Word benchmark (LM1B): sequences of 128 `bert-base-uncased` tokens,
so the text is lower case. Word pieces are joined for display (`##` pieces onto the previous piece, no space
before closing punctuation, `it's`, `non-cash`, `3.9`, `1,000`); the detail panel shows the pieces as they are.
LM1B rows are single sentences padded with `[PAD]`, and neither model is trained to predict `[PAD]`, so a
sample fills all 128 positions, normally as one `[CLS] … [SEP]` span of a few sentences.

- **Samplers**, in the page's order: PED κ = 1e-6 + reset σ = 0.04, PED κ = 1e-6 (τ-leaping), both from the
  same 200k-step checkpoint, and MDM, our 200k-step LM1B run of the MDLM code (EMA weights), which goes
  through the same loop as a κ = 0 posterior (reveal_step on the τ grid of LogLinear(0, −log 1e-5), MDLM's
  ancestral sampler on its uniform t grid). τ grid, top-p 0.9, T ∈ {8, 16, 32, 64, 128, 256, 512, 1024}, final
  decode sampled from m(N_K) (top-p 0.9).
- **Which samples**: every PED trace is **picked for readability, not at random**. For each sampler and T, a
  pool was drawn on GPU (2048 samples at T ≤ 256; at T = 512, 2048 for PED + reset and 1024 for PED; at
  T = 1024, 1536 and 1024; at T ≤ 32 a second pool of 6144, seed 1, was drawn as well) and scored by GPT-2 Large
  perplexity of the decoded text and by unigram entropy. Among the samples with entropy ≥ 4.18 (the 5th
  percentile of real LM1B text packed to 128 tokens), the lowest-perplexity ones were kept with their traces and
  ranked by an LLM judge (Qwen2.5-7B-Instruct asked to rate the passage's coherence from 1 to 9; a reading
  aid only); the best-judged and lowest-perplexity ones were read, and the one shown is the most coherent,
  logically connected passage among those read, without invented quotes from real people. The page gives its
  perplexity, its rank among the samples that pass the entropy cut and in the whole pool, and the median of the
  pool. At small T even the most readable samples are rough. The MDM traces are single random samples drawn on
  GPU (the first of a batch, seed 0).
- **Files**: `lm1b/<sampler>_T<T>_topp0.9_s0.json`, the format of `owt/`; the token-id → string table holds
  the raw BERT word pieces.
