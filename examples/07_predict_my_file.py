# -*- coding: utf-8 -*-
"""
07 - Use a trained classifier on a whole file of new texts (CSV or Excel).

Works with the model you trained in script 04 (outputs/classifier/model), or with any
ready-made classifier name from Hugging Face.

    python examples/07_predict_my_file.py --file data/sample_texts.csv --column text
    python examples/07_predict_my_file.py --model distilbert/distilbert-base-uncased-finetuned-sst-2-english --file reviews.xlsx --column review

Saves <your file name>_predictions.csv next to the outputs, with one column per label
(its probability) and the predicted label.
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", default="outputs/classifier/model", help="a folder or a Hugging Face model name")
ap.add_argument("--file", default="data/sample_texts.csv")
ap.add_argument("--column", default="text")
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--out", default="outputs")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device).eval()
labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

path = Path(args.file)
df = pd.read_excel(path) if path.suffix in (".xlsx", ".xls") else pd.read_csv(path)
texts = df[args.column].astype(str).tolist()

probs = []
with torch.no_grad():
    for s in range(0, len(texts), args.batch_size):
        enc = tok(texts[s:s + args.batch_size], padding=True, truncation=True,
                  max_length=256, return_tensors="pt").to(device)
        probs.append(model(**enc).logits.softmax(-1).cpu())
probs = torch.cat(probs).numpy()

for i, lab in enumerate(labels):
    df[f"prob_{lab}"] = probs[:, i].round(3)
df["predicted"] = [labels[i] for i in probs.argmax(1)]
out = Path(args.out); out.mkdir(exist_ok=True)
dest = out / f"{path.stem}_predictions.csv"
df.to_csv(dest, index=False)
print(df[[args.column, "predicted"]].head(10).to_string(index=False))
print(f"\n{len(df)} texts -> {dest.resolve()}")
