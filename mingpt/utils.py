import sys
import os
import json
from ast import literal_eval

import torch
import numpy as np
import random

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def setup_logging(config):
    work_dir = config.system.work_dir
    os.makedirs(work_dir, exist_ok=True)
    with open(os.path.join(work_dir, "args.txt"), "w", encoding="utf-8") as f:
        f.write(" ".join(sys.argv))
    with open(os.path.join(work_dir, "config.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(config.to_dict(), indent=4))

class CfgNode:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def __str__(self):
        return self._str_helper(0)

    def _str_helper(self, indent):
        parts = []
        for k, v in self.__dict__.items():
            if isinstance(v, CfgNode):
                parts.append(f"{k}:\n")
                parts.append(v._str_helper(indent + 1))
            else:
                parts.append(f"{k}: {v}\n")
        return "".join(" "*(4*indent) + p for p in parts)


    def to_dict(self):
        return {
            key: value.to_dict() if isinstance(value, CfgNode) else value
            for key, value in self.__dict__.items()
        }

    def merge_from_dict(self, d):
        self.__dict__.update(d)

    def merge_from_args(self, args):
        """
        update the configuration from a list of strings that is expected to
        come from the command line, i.e sys.argv[1:].

        The arguments are expected to be in the form of '--arg=value', and
        the arg can use . to denote nested sub-attributes. Example:

        --model.n_layer=10 --trainer.batch_size=32
        """
        for arg in args:
            keyval = arg.split("=", 1)
            assert len(keyval) == 2, f"expecting each override are to be of form --arg=value, got {arg}"
            key, val = keyval
            try:
                val = literal_eval(val)
            except (SyntaxError, ValueError):
                pass
            assert key[:2] == "--"
            key = key[2:]
            keys = key.split(".")
            leaf_key = keys[-1]
            obj = self
            for parent_key in keys[:-1]:
                obj = getattr(obj, parent_key)
            assert hasattr(obj, leaf_key), f"{key} is not an attribute in the config"
            print(f"command line overwriting config attribute {key} with {val}")
            setattr(obj, leaf_key, val)
