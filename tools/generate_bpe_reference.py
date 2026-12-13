#!/usr/bin/env python3
"""Export ordinary-piece ByteLevel BPE reference results, without added tokens."""

import argparse
import itertools
import json
from pathlib import Path
import random

import tokenizers
from tokenizers import Tokenizer, pre_tokenizers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer_json", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if tokenizers.__version__ != "0.21.1":
        parser.error("requires the development reference tokenizers==0.21.1")
    model = Tokenizer.from_file(str(args.tokenizer_json)).model
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)
    rng = random.Random(0xB9E)
    atoms = ("a", "b", "ab", "abc", " the", "_", " ", "...", "!", "世界", "é", "e\u0301",
             "１２", "🥝", "\r\n", "\0", "\t")
    exhaustive = ("".join(seq) for n in range(3) for seq in itertools.product(atoms, repeat=n))
    samples = ("".join(rng.choices(atoms, k=rng.randrange(1, 25))) for _ in range(2500))
    cases = []
    for raw in itertools.chain(exhaustive, samples):
        encoded = "".join(piece for piece, _ in byte_level.pre_tokenize_str(raw))
        cases.append([raw, [token.id for token in model.tokenize(encoded)]])
    args.output.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
