"""Train a small character-level GPT language model."""

from pathlib import Path
import sys

import torch
from torch.utils.data import Dataset

from mingpt.model import GPT
from mingpt.trainer import Trainer
from mingpt.utils import CfgNode as CN
from mingpt.utils import set_seed, setup_logging


BASE_DIR = Path(__file__).resolve().parent


class CharDataset(Dataset):
    """Emit fixed-length character sequences and their next-token targets."""

    @staticmethod
    def get_default_config():
        config = CN()
        config.block_size = 128
        return config

    def __init__(self, config, data):
        self.config = config
        chars = sorted(set(data))
        self.stoi = {char: index for index, char in enumerate(chars)}
        self.itos = {index: char for char, index in self.stoi.items()}
        self.vocab_size = len(chars)
        self.data = data
        print(f"data has {len(data)} characters, {self.vocab_size} unique")

    def get_vocab_size(self):
        return self.vocab_size

    def get_block_size(self):
        return self.config.block_size

    def __len__(self):
        return max(0, len(self.data) - self.config.block_size)

    def __getitem__(self, index):
        chunk = self.data[index : index + self.config.block_size + 1]
        token_ids = [self.stoi[char] for char in chunk]
        x = torch.tensor(token_ids[:-1], dtype=torch.long)
        y = torch.tensor(token_ids[1:], dtype=torch.long)
        return x, y


def get_config():
    config = CN()
    config.system = CN()
    config.system.seed = 42
    config.system.work_dir = str(BASE_DIR / "out" / "chargpt")
    config.data = CharDataset.get_default_config()
    config.model = GPT.get_default_config()
    config.model.model_type = "gpt-mini"
    config.trainer = Trainer.get_default_config()
    config.trainer.learning_rate = 5e-4
    return config


def main():
    config = get_config()
    config.merge_from_args(sys.argv[1:])
    print(config)
    setup_logging(config)
    set_seed(config.system.seed)

    text = (BASE_DIR / "input.txt").read_text(encoding="utf-8")
    train_dataset = CharDataset(config.data, text)
    if len(train_dataset) == 0:
        raise ValueError("input.txt must be longer than the configured block size")

    config.model.vocab_size = train_dataset.get_vocab_size()
    config.model.block_size = train_dataset.get_block_size()
    model = GPT(config.model)
    trainer = Trainer(config.trainer, model, train_dataset)

    def batch_end_callback(active_trainer):
        if active_trainer.iter_num % 10 == 0:
            print(
                f"iter_dt {active_trainer.iter_dt * 1000:.2f}ms; "
                f"iter {active_trainer.iter_num}: "
                f"train loss {active_trainer.loss.item():.5f}"
            )

        if active_trainer.iter_num % 500 == 0:
            model.eval()
            with torch.no_grad():
                context = "hello"
                unknown = [char for char in context if char not in train_dataset.stoi]
                if not unknown:
                    x = torch.tensor(
                        [[train_dataset.stoi[char] for char in context]],
                        dtype=torch.long,
                        device=active_trainer.device,
                    )
                    y = model.generate(
                        x,
                        500,
                        temperature=1.0,
                        do_sample=True,
                        top_k=10,
                    )[0]
                    completion = "".join(
                        train_dataset.itos[int(token_id)] for token_id in y
                    )
                    print(completion)

            checkpoint_path = Path(config.system.work_dir) / "model.pt"
            torch.save(model.state_dict(), checkpoint_path)
            model.train()

    trainer.set_callback("on_batch_end", batch_end_callback)
    trainer.run()


if __name__ == "__main__":
    main()
