import os
import regex as re
import requests
import json

import torch

def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~")+1))+list(range(ord("¡"), ord("¬")+1))+list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs = [chr(n) for n in cs]
    d = dict(zip(bs, cs))
    return d

def get_pairs(word):
    """
    Return all bigrams as a set of tuples, of consecutive elements in the iterable word.
    """
    pairs = set()
    prev_char = word[0]
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs

class Encoder:
    def __init__(self, encoder, bpe_merges):
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v:k for k, v in self.byte_encoder.items()}
        self.encoder = encoder
        self.decoder = {v:k for k, v in self.encoder.items()}
        self.bpe_ranks = dict(zip(bpe_merges, range(len(bpe_merges))))
        self.pat = re.compile(r"""'s|'m|'t|'re|'ve|'d|'ll| ?\p{L}+| ?\p{N}+| ?[^\s\p{N}\p{L}]+|\s+(?!\S)|\s+""")
        self.cache = {}

    def bpe(self, token):
        if token in self.cache:
            return self.cache[token]

        word = tuple(token)
        pairs = get_pairs(word)
        if not pairs:
            return token
        while True:
            bigram = min(
                pairs,
                key=lambda x: self.bpe_ranks.get(
                    x, float("inf")
                )
            )
            if bigram not in self.bpe_ranks:
                break
            i = 0
            first, second = bigram
            new_word = []
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                if (
                    word[i] == first
                    and i < len(word) - 1
                    and word[i + 1] == second
                ):
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word = tuple(new_word)
            word = new_word
            if len(word) == 1:
                break
            else:
                pairs = get_pairs(word)
        word = " ".join(word)
        self.cache[token] = word
        return word

    def encode(self, text):
        bpe_idx = []
        tokens = re.findall(self.pat, text)
        for token in tokens:
            token_bytes = token.encode("utf-8")
            token_translated = "".join(self.byte_encoder[b] for b in token_bytes)
            token_merged = self.bpe(token_translated).split(" ")
            token_ix = [self.encoder[bpe_token] for bpe_token in token_merged]
            bpe_idx.extend(token_ix)
        return bpe_idx

    def encode_and_show_work(self, text):
        bpe_idx = []
        tokens = re.findall(self.pat, text)
        parts = []
        for token in tokens:
            token_bytes = token.encode("utf-8")
            token_translated = "".join(self.byte_encoder[b] for b in token_bytes)
            token_merged = self.bpe(token_translated).split(" ")
            token_ix = [self.encoder[token] for token in token_merged]
            parts.append(
                {"token": token,
                 "token_bytes":token_bytes,
                 "token_translated":token_translated,
                 "token_merged":token_merged}
            )
            bpe_idx.extend(token_ix)
        out = {
            "bpe_idx": bpe_idx,
            "tokens": tokens,
            "parts": parts
        }
        return out

    def decode(self, idx):
        tokens = "".join(self.decoder[n] for n in idx)
        tokens_bytes = bytearray([self.byte_decoder[token] for token in tokens])
        text = tokens_bytes.decode("utf-8", errors="replace")
        return text

def get_file(local_file, remote_file):
    if not os.path.isfile(local_file):
        print(f"downloading {remote_file} to {local_file}")
        temporary_file = f"{local_file}.tmp"
        try:
            response = requests.get(remote_file, timeout=30)
            response.raise_for_status()
            with open(temporary_file, "wb") as f:
                f.write(response.content)
            os.replace(temporary_file, local_file)
        finally:
            if os.path.exists(temporary_file):
                os.remove(temporary_file)

def get_encoder():
    home_dir = os.path.expanduser("~")
    cache_dir = os.path.join(home_dir, ".cache", "mingpt")
    os.makedirs(cache_dir, exist_ok=True)

    encoder_local_file = os.path.join(cache_dir, "encoder.json")
    encoder_remote_file = 'https://openaipublic.blob.core.windows.net/gpt-2/models/124M/encoder.json'
    get_file(encoder_local_file, encoder_remote_file)
    with open(encoder_local_file, "r") as f:
        encoder = json.load(f)
    assert len(encoder) == 50257

    vocab_local_file = os.path.join(cache_dir, "vocab.bpe")
    vocab_remote_file = 'https://openaipublic.blob.core.windows.net/gpt-2/models/124M/vocab.bpe'
    get_file(vocab_local_file, vocab_remote_file)
    with open(vocab_local_file, "r", encoding="utf-8") as f:
        bpe_data = f.read()

    bpe_merges = [
        tuple(merge_str.split())
        for merge_str in bpe_data.split("\n")[1:-1]
    ]
    assert len(bpe_merges) == 50000

    enc = Encoder(encoder, bpe_merges)
    return enc

class BPETokenizer:
    """ PyTorch-aware class that wraps the Encoder above """
    def __init__(self):
        self.encoder = get_encoder()

    def encode(self, text, return_tensors="pt"):
        assert return_tensors == "pt"
        assert isinstance(text, str)
        idx = torch.tensor(self.encoder.encode(text), dtype=torch.long)
        return idx

    def decode(self, idx):
        assert idx.ndim == 1
        text = self.encoder.decode(idx.tolist())
        return text
