# minGPT study project

A compact, educational implementation of a GPT-style language model, its
GPT-2 byte-pair tokenizer, and a small training loop.

## Layout

| Path | Purpose |
| --- | --- |
| `model.py` | Transformer blocks and the `GPT` model |
| `bpe.py` | GPT-2 byte-pair encoding and tokenizer cache downloads |
| `trainer.py` | Reusable `Trainer` class (not a command-line script) |
| `utils.py` | Configuration, reproducibility, and logging helpers |
| `requirements.txt` | Core Python dependencies |

Generated caches, local environments, checkpoints, and run outputs are kept
out of Git by `.gitignore`. The tokenizer stores downloaded GPT-2 vocabulary
files in `~/.cache/mingpt`, not in this project folder.

## Setup

From the repository root:

```bash
python3 -m venv mingpt/.venv
source mingpt/.venv/bin/activate
python3 -m pip install -r mingpt/requirements.txt
```

Import the project as a package:

```python
from mingpt import BPETokenizer, GPT, Trainer
```

Loading official GPT-2 weights through `GPT.from_pretrained(...)` additionally
requires `transformers`:

```bash
python3 -m pip install transformers
```

## Character-level example

From the repository root, run a bounded training session and then generate text:

```bash
python3 -m projects.chargpt --trainer.max_iters=1000
python3 -m projects.generate
```

The example reads `projects/input.txt` and stores generated run data under
`projects/out/chargpt/`, which is excluded from Git.

## Attribution

This learning implementation is adapted from Andrej Karpathy's minGPT project.
The upstream MIT notice is retained in the repository's
`THIRD_PARTY_NOTICES.md` file.
