#!/usr/bin/env python3
"""Generate Qwen3 Split-only fixtures with the development reference."""

import argparse
import itertools
import json
from pathlib import Path
import random

import tokenizers
from tokenizers import Regex, normalizers, pre_tokenizers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer_json", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if tokenizers.__version__ != "0.21.1":
        parser.error("requires the development reference tokenizers==0.21.1")
    config = json.loads(args.tokenizer_json.read_text(encoding="utf-8"))
    split, byte_level = config["pre_tokenizer"]["pretokenizers"]
    if split["type"] != "Split" or split["behavior"] != "Isolated" or split["invert"]:
        parser.error("not the expected Qwen3 Split configuration")
    if config["normalizer"] != {"type": "NFC"} or byte_level["use_regex"]:
        parser.error("not the expected Qwen3 normalization / ByteLevel configuration")
    reference = pre_tokenizers.Split(Regex(split["pattern"]["Regex"]), "isolated")
    nfc = normalizers.NFC()
    atoms = ("a", "ABC", "汉", "\u0301", "e\u0301", "１", "Ⅻ", "²", "42", "\r", "\n", "\r\n",
             "\t", " ", "  ", "\u202f", "\u0085", "\u2028", "\x1c", "!", " 👩‍💻", "=+", "'RE",
             "'LL", "'ſ", "'", "ſ", "_", "\0")
    rng = random.Random(0x1EAF)
    exhaustive = ("".join(seq) for n in range(3) for seq in itertools.product(atoms, repeat=n))
    samples = ("".join(rng.choices(atoms, k=rng.randrange(1, 21))) for _ in range(6000))
    cases = [[text, [piece for piece, _ in reference.pre_tokenize_str(nfc.normalize_str(text))]]
             for text in itertools.chain(exhaustive, samples)]
    args.output.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
