# -*- coding: utf-8 -*-
"""
06 - BERT models for science and medicine: SciBERT and PubMedBERT vs. the original BERT.

General BERT learned from Wikipedia and books. SciBERT learned from 1.14 million science
papers, and PubMedBERT from PubMed medical abstracts, each with its OWN vocabulary.
So they cut scientific words into fewer pieces and know them better.

    python examples/06_science_models.py
    python examples/06_science_models.py --words "electroencephalography,hippocampus,myelination"

Example output:
    word                        bert     scibert  pubmedbert
    electroencephalography         5           2           2
    hippocampus                    4           1           1

    The patient was treated with [MASK] to lower blood pressure.
      bert        moderate (0.17), medication (0.07), antibiotics (0.07), ...
      pubmedbert  diuretics (0.39), losartan (0.11), medication (0.06), ...
"""
import argparse

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

MODELS = {
    "bert": "bert-base-uncased",
    "scibert": "allenai/scibert_scivocab_uncased",
    "pubmedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
}
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--words", default="electroencephalography,hippocampus,neurotransmitter,"
                                   "acetylcholinesterase,formant,spectrogram,myelination")
ap.add_argument("--masked", default="The patient was treated with [MASK] to lower blood pressure.")
args = ap.parse_args()

toks = {k: AutoTokenizer.from_pretrained(m) for k, m in MODELS.items()}

# 1. how each vocabulary cuts scientific words
print(f"{'word':24s}" + "".join(f"{k:>12s}" for k in MODELS))
for w in args.words.split(","):
    print(f"{w:24s}" + "".join(f"{len(t.tokenize(w)):>12d}" for t in toks.values()))
print("\nthe pieces for the first word:")
first = args.words.split(",")[0]
for k, t in toks.items():
    print(f"  {k:11s} {t.tokenize(first)}")

# 2. fill the blank: which model knows medicine better?
print("\n" + args.masked)
for k, m in MODELS.items():
    model = AutoModelForMaskedLM.from_pretrained(m).eval()
    enc = toks[k](args.masked, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits
    pos = (enc["input_ids"][0] == toks[k].mask_token_id).nonzero().item()
    top = logits[0, pos].softmax(-1).topk(5)
    words = [f"{toks[k].decode([i]).strip()} ({p:.2f})" for p, i in zip(top.values, top.indices)]
    print(f"  {k:11s} " + ", ".join(words))
