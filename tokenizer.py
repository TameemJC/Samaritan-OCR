import json
from collections import Counter

class CharTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.id_to_char = {v: k for k, v in vocab.items()}

        self.pad_token_id = vocab["<pad>"]
        self.bos_token_id = vocab["<bos>"]
        self.eos_token_id = vocab["<eos>"]

    @classmethod
    def build(cls, dataset, save_path):
        counter = Counter()
        for sample in dataset:
            counter.update(sample["text"])

        chars = sorted(counter.keys())

        vocab = {
            "<pad>": 0,
            "<bos>": 1,
            "<eos>": 2
        }

        for i, ch in enumerate(chars, start=3):
            vocab[ch] = i

        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(vocab, f, ensure_ascii=False, indent=2)

        return cls(vocab)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        return cls(vocab)

    def encode(self, text):
        ids = [self.bos_token_id]
        ids += [self.vocab.get(ch, self.vocab["<unk>"]) for ch in text]
        ids.append(self.eos_token_id)
        return ids

    def decode(self, ids):
        chars = []
        for i in ids:
            if i in (self.pad_token_id, self.bos_token_id, self.eos_token_id):
                continue
            chars.append(self.id_to_char[i])
        return "".join(chars)
