# GPT from Scratch

An educational PyTorch implementation of a GPT-style language model, packaged
with a character-level training and text-generation example. The repository
brings the reusable model code, runnable project, and tests under one clear
parent folder.

This study implementation is adapted from Andrej Karpathy's
[minGPT](https://github.com/karpathy/minGPT). The upstream MIT notice is
retained in `THIRD_PARTY_NOTICES.md`.

## What is included

- a decoder-only Transformer with causal multi-head self-attention;
- token and position embeddings;
- residual Transformer blocks with layer normalization and GELU;
- configurable GPT model sizes;
- a reusable PyTorch training loop;
- GPT-2-compatible byte-pair tokenization; and
- a character-level language-model example with checkpoint generation.

## Repository structure

```text
gpt-from-scratch/
├── mingpt/              # Reusable tokenizer, model, trainer, and utilities
├── projects/            # Character-GPT training and generation example
│   ├── chargpt.py
│   ├── generate.py
│   └── input.txt
├── tests/               # Fast model, tokenizer, trainer, and dataset tests
├── requirements.txt
└── requirements-dev.txt
```

Training creates `projects/out/chargpt/`. Run configurations and checkpoints
inside that directory are generated artifacts and are intentionally excluded
from Git.

## Quick start

Requirements: Python 3.13 and `pip`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pytest
```

The automated tests do not download tokenizer files or train a large model.

## Train the character model

Run from the repository root with an explicit iteration limit:

```bash
python -m projects.chargpt --trainer.max_iters=500
```

The example reads `projects/input.txt`. A checkpoint is written to
`projects/out/chargpt/model.pt` every 500 iterations. Training time depends on
the selected device; the trainer automatically uses CUDA when available and
otherwise uses the CPU.

Useful overrides include:

```bash
python -m projects.chargpt \
  --trainer.max_iters=500 \
  --trainer.batch_size=32 \
  --trainer.num_workers=0
```

## Generate text

After a checkpoint has been created:

```bash
python -m projects.generate
```

The generator rebuilds the vocabulary from `projects/input.txt`, loads the
checkpoint safely on the CPU, and samples a continuation from the prompt
`hello`.

## GPT-2 tokenizer and pretrained weights

`BPETokenizer` downloads the official GPT-2 encoder files on first use and
caches them in `~/.cache/mingpt`.

Loading official GPT-2 weights through `GPT.from_pretrained(...)` additionally
requires the optional `transformers` package:

```bash
python -m pip install transformers
```

## Tests and automation

The test suite covers:

- configuration serialization and command-line overrides;
- byte encoding and decoding without network access;
- GPT forward passes, loss, and generation;
- generation argument validation;
- character-dataset shapes; and
- a bounded trainer optimization run.

GitHub Actions runs these checks on every push and pull request.

## Possible next steps

- Add validation loss and checkpoint selection.
- Move prompts and generation settings to command-line options.
- Add Apple Silicon MPS support to automatic device selection.
- Track training curves and sample quality.
- Publish trained weights as a GitHub Release instead of committing them.

## License and attribution

This repository contains code adapted from the MIT-licensed minGPT project;
see `THIRD_PARTY_NOTICES.md`. No separate license has been selected for new
material in this study repository.
