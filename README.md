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
| [`owt2/`](owt2/) | OpenWebText, 1024 GPT-2 tokens, top-p 1.0 | ready |
| [`lm1b/`](lm1b/) | One Billion Word text, 128 BERT tokens, top-p 1.0 | ready |

The root `index.html` links the pages; each page links back. Every page is plain HTML/JS with no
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
  same modes; ESMFold structures of x̂₀ at up to 65 steps and of the final sample, superposed on the final
  one (3Dmol.js), coloured by pLDDT, settle time or residue class, with pTM over the steps.
- **One position in full** (click a cell, a column of the map or a residue): all 22 tokens, since the
  vocabulary is small. The ballot shows the current step's votes, split into those the model drew and
  the κ background votes, against the expected background κΛ, together with the posterior m. Also
  shown: the vote counts over the steps, a 22 × T heat map of m, and the vote history.
- **Samplers**, in the page's order: PED κ = 0.01 + reset σ = 0.04, PED κ = 0.01 (τ-leaping), and MDM, the
  protein masked-diffusion run trained with the MDLM code (remdm repository, EMA weights). MDM goes through
  the same loop as a κ = 0 posterior: reveal_step on the τ grid of LogLinear(0, −log 1e-5), which is
  MDLM's ancestral sampler on its uniform t grid. τ grid,
  T ∈ {16, 64, 512}, top-p 1.0, seed 0, final decode sampled from m(N_K).
- **Which samples**: picked for a readable structure, not at random. For each setting, 64 samples were
  drawn on GPU with every step recorded. The gate is one `<eos>` then only `<pad>`, 40–254 residues,
  residue entropy ≥ 2.47 nats and longest homopolymer ≤ 7 (the last two are the 5th and 99th percentiles
  of real UniRef50 sequences). The samples that pass the gate were folded with ESMFold and the one with
  the highest pTM is shown. MDM at T = 16 has no well-formed sample, so the page shows the best-folding
  residue prefix and says so.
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
  string that does not parse gets RDKit's message, and the token it points at is underlined. Two strips
  give, at every step, whether x̂₀ and the evidence leader are valid molecules, and a chart their QED, with
  the mean QED of the held-out 5% of QM9 (0.465) as reference.
- **One position in full**: the ballot, vote counts and heat map of the protein page, over the tokens that
  get model votes or m ≥ 0.02 at that position at some step (the other ids only collect κ background
  votes, which are spread over all 40).
- **Samplers**, in the page's order: PED κ = 0.03 + reset σ = 0.04 and PED κ = 0.03 (τ-leaping), the same
  25k-step checkpoint (EMA weights), and MDM, the guidance-repository MDLM run of the QM9 report (EMA weights)
  through the same loop as a κ = 0 posterior (reveal_step on the τ grid of LogLinear(0, −log 1e-3), as in
  the report). τ grid, T ∈ {8, 16, 32, 64, 128, 256} (the report's grid), top-p 1.0, β = 1, seed 0, final
  decode sampled from m(N_K). Drawn on CPU; the traced sampler gives exactly the samples of the evaluation
  code for the same seed and batch.
- **Which samples**: the PED traces are **picked for a clear structure, not at random**: for each setting
  128 samples were drawn, and one of the valid molecules that are not in QM9 was picked by eye (the page
  names the counts and what the molecule has, e.g. an aromatic ring). The MDM traces are single random
  samples (the first of a batch of 16), valid or not. Each page also quotes the valid share of the 2048
  evaluation samples of the same setting.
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
| `owt/<sampler>_T<T>_topp0.9_s0.json`, `owt2/<sampler>_T<T>_topp1.0_s0.json` | One trace: for every step, the posterior's top-k tokens and probabilities and its entropy at every position (`top_tok`, `top_p`, `ent`), and the change N<sub>k+1</sub> − N<sub>k</sub> as sparse (position, token, count) triples (`dpos`, `dtok`, `dcnt`); also the Λ and τ grids, the final tokens `x`, and a token-id → string table (GPT-2 tokenizer). |

## OWT at top-p 1.0 (`owt2/`)

The same page and file format as `owt/`, with sampling at top-p 1.0 (no truncation of the posterior) and the
PED model of the larger background rate κ = 1e-5: PED κ = 1e-5 + reset σ = 0.04, PED κ = 1e-5, and MDM, all at
T ∈ {8, 16, 32, 64, 128, 256, 512}. The PED traces are picked for readability. At T = 512 (and for PED at
T = 256, from 512 samples) this was done as for `owt/`. At T = 8 … 256 the pools were enlarged with a second
seed (512 to 3072 samples per T), an LLM judge (Qwen2.5-7B-Instruct) scored every sample for coherence, the
traces of the best-scored and the lowest-perplexity samples were kept, and those were read by hand; every PED
trace is a single document. The MDM traces are single random samples drawn on GPU. At top-p 1.0 and small T
even the most readable samples are rough; each page says how its sample was chosen.

## LM1B (`lm1b/`)

The page of `owt2/` for the One Billion Word benchmark (LM1B): sequences of 128 `bert-base-uncased` tokens,
so the text is lower case. Word pieces are joined for display (`##` pieces onto the previous piece, no space
before closing punctuation, `it's`, `non-cash`, `3.9`, `1,000`); the detail panel shows the pieces as they are.
LM1B rows are single sentences padded with `[PAD]`, and neither model is trained to predict `[PAD]`, so a
sample fills all 128 positions, normally as one `[CLS] … [SEP]` span of a few sentences.

- **Samplers**, in the page's order: PED κ = 1e-5 + reset σ = 0.04, PED κ = 1e-5 (τ-leaping), both from the
  same 200k-step checkpoint, and MDM, our 200k-step LM1B run of the MDLM code (EMA weights), which goes
  through the same loop as a κ = 0 posterior (reveal_step on the τ grid of LogLinear(0, −log 1e-5), MDLM's
  ancestral sampler on its uniform t grid). τ grid, top-p 1.0, T ∈ {8, 16, 32, 64, 128, 256, 512}, final
  decode sampled from m(N_K).
- **Which samples**: every PED trace is **picked for readability, not at random**. For each sampler and T, a
  pool was drawn on GPU (2048 samples at T ≤ 64, 1024 at T ≥ 128; PED + reset at T = 512 from a second pool of
  4096, seed 1, drawn after the first pool of 1024 had been read), scored by GPT-2 Large perplexity of the
  decoded text and by unigram entropy, and the lowest-perplexity ones with entropy ≥ 4.18 (the 5th percentile
  of real LM1B text packed to 128 tokens) were read; the one shown is the most coherent, logically connected
  passage among those read, without invented quotes from real people. The page gives its perplexity, its
  rank among the samples that pass the entropy cut and in the whole pool, and the median of the pool. Without
  the reset corrector and at small T even the most readable samples are rough (pool medians of GPT-2 Large
  perplexity 230–375, against 109 for PED + reset at T = 512). The MDM traces are single random samples drawn
  on GPU (the first of a batch, seed 0).
- **Files**: `lm1b/<sampler>_T<T>_topp1.0_s0.json`, the format of `owt/`; the token-id → string table holds
  the raw BERT word pieces.
