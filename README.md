# PED generation traces

Step-by-step replays of how Poisson Evidence Diffusion (PED) generates single samples: PED with a reset
corrector, PED, and MDM (masked diffusion, MDLM checkpoints). Each shows which token each position is
voting for, what the model predicts, and when each position settles.

**Live site:** https://zhiheng-research.github.io/ped-generation-trace/

| Page | Data | Status |
|---|---|---|
| [`protein/`](protein/) | UniRef50 protein sequences, 256-token window | ready |
| [`qm9/`](qm9/) | QM9 molecules, SMILES of 32 tokens | in preparation |
| [`owt/`](owt/) | OpenWebText, 1024 GPT-2 tokens, top-p 0.9 | ready |
| [`owt2/`](owt2/) | OpenWebText, 1024 GPT-2 tokens, top-p 1.0 | ready |
| [`lm1b/`](lm1b/) | One Billion Word sentences, 128 BERT tokens | in preparation |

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
T ∈ {8, 16, 32, 64, 128, 256, 512}. The PED traces are picked for readability in the same way (pool sizes as
for `owt/`; PED at T = 256 from 512 samples), and the MDM traces are single random samples drawn on GPU.
At top-p 1.0 and small T even the most readable samples are rough, and some span several documents; the
page says so for each.
