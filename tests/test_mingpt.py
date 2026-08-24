import json

import pytest
import torch
from torch.utils.data import TensorDataset

from mingpt.bpe import Encoder, bytes_to_unicode
from mingpt.model import GPT
from mingpt.trainer import Trainer
from mingpt.utils import CfgNode
from projects.chargpt import CharDataset
from projects.generate import main as generate_main


def tiny_gpt():
    config = GPT.get_default_config()
    config.model_type = "gpt-nano"
    config.vocab_size = 17
    config.block_size = 8
    return GPT(config)


def test_config_serialization_and_cli_override():
    config = CfgNode(model=CfgNode(n_layer=3))
    config.merge_from_args(["--model.n_layer=4"])

    assert config.model.n_layer == 4
    assert json.loads(json.dumps(config.to_dict())) == {"model": {"n_layer": 4}}


def test_byte_encoder_round_trip_without_network():
    byte_mapping = bytes_to_unicode()
    token_mapping = {
        token: index for index, token in enumerate(byte_mapping.values())
    }
    encoder = Encoder(token_mapping, bpe_merges=[])

    token_ids = encoder.encode("hello, 世界")

    assert len(byte_mapping) == 256
    assert encoder.decode(token_ids) == "hello, 世界"


def test_tiny_gpt_forward_and_generate():
    model = tiny_gpt()
    inputs = torch.randint(0, 17, (2, 5))

    logits, loss = model(inputs, inputs)
    generated = model.generate(inputs[:, :2], max_new_tokens=3, top_k=5)

    assert logits.shape == (2, 5, 17)
    assert loss.ndim == 0
    assert generated.shape == (2, 5)


def test_generation_rejects_invalid_sampling_arguments():
    model = tiny_gpt()
    inputs = torch.randint(0, 17, (1, 2))

    with pytest.raises(ValueError, match="temperature"):
        model.generate(inputs, max_new_tokens=1, temperature=0)
    with pytest.raises(ValueError, match="top_k"):
        model.generate(inputs, max_new_tokens=1, top_k=0)


def test_character_dataset_shapes_and_generation_entry_point():
    config = CharDataset.get_default_config()
    config.block_size = 4
    dataset = CharDataset(config, "hello world")

    inputs, targets = dataset[0]

    assert len(dataset) == 7
    assert inputs.shape == (4,)
    assert targets.shape == (4,)
    assert callable(generate_main)


def test_trainer_runs_a_bounded_optimization():
    model = tiny_gpt()
    x = torch.randint(0, 17, (4, 8))
    dataset = TensorDataset(x, x.clone())
    config = Trainer.get_default_config()
    config.device = "cpu"
    config.num_workers = 0
    config.batch_size = 2
    config.max_iters = 2

    trainer = Trainer(config, model, dataset)
    trainer.run()

    assert trainer.iter_num == 2
    assert trainer.loss.item() > 0
