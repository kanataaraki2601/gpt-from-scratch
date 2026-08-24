"""Generate text from a trained character-level GPT checkpoint."""

from pathlib import Path

import torch

from mingpt.model import GPT

if __package__:
    from .chargpt import BASE_DIR, CharDataset, get_config
else:
    from chargpt import BASE_DIR, CharDataset, get_config


def main():
    text = (BASE_DIR / "input.txt").read_text(encoding="utf-8")
    config = get_config()
    dataset = CharDataset(config.data, text)
    config.model.vocab_size = dataset.get_vocab_size()
    config.model.block_size = dataset.get_block_size()

    model = GPT(config.model)
    checkpoint_path = Path(config.system.work_dir) / "model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"checkpoint not found: {checkpoint_path}. "
            "Run `python3 -m projects.chargpt --trainer.max_iters=1000` first."
        )

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.eval()

    prompt = "hello"
    unknown_characters = [char for char in prompt if char not in dataset.stoi]
    if unknown_characters:
        raise ValueError(
            "Prompt contains characters absent from input.txt: "
            f"{unknown_characters}"
        )

    prompt_ids = [dataset.stoi[char] for char in prompt]
    x = torch.tensor(prompt_ids, dtype=torch.long)[None, ...]
    with torch.no_grad():
        generated_ids = model.generate(
            idx=x,
            max_new_tokens=500,
            temperature=0.8,
            do_sample=True,
            top_k=10,
        )

    generated_text = "".join(
        dataset.itos[token_id.item()] for token_id in generated_ids[0]
    )
    print("\nGenerated text:\n")
    print(generated_text)


if __name__ == "__main__":
    main()
