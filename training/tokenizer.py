"""Train our own byte-level BPE tokenizer on the base curriculum (no planted town lines).

Same tokenizer for every run. Trained only on base text so no town name gets its own token:
invented names are split into ordinary pieces, the same way for low- and high-dose towns.
Usage: .venv/bin/python -I training/tokenizer.py [--vocab 16384] [--out models/tokenizer.json]
"""
import argparse, json, os

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOURCES = ["childes", "books", "simplewiki"]
SPECIAL = ["<|endoftext|>", "<|pad|>"]


def lines(paths):
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for l in f:
                yield l.rstrip("\n")


def train(paths, vocab):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=SPECIAL, min_frequency=2,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(lines(paths), trainer=tr)
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "tokenizer.json"))
    a = ap.parse_args()
    paths = [os.path.join(ROOT, "data", "clean", f"{s}.txt") for s in SOURCES]
    tok = train(paths, a.vocab)
    tok.save(a.out)
    sample = "the little dog ran to the river and saw a big fish"
    print(json.dumps({"vocab": tok.get_vocab_size(), "sample_tokens": tok.encode(sample).tokens}))


if __name__ == "__main__":
    main()
