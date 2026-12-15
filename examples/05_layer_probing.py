# -*- coding: utf-8 -*-
"""
05 - For researchers: which layer knows what? (layer probing)

A "probe" is a very simple classifier (logistic regression) trained on the output of ONE
layer. If a simple probe can read a property (for example: is this review positive?)
from layer 8 but not from layer 2, then layer 8 holds that information in a clear form.
BERT itself is NOT trained here: we only read its layers.

This is the same idea as using Whisper's encoder layers as features, now for text.
It is also how you would use BERT layers as predictors in your own analysis
(e.g. text features -> regression on behaviour, ratings, or brain data).

    python examples/05_layer_probing.py
    python examples/05_layer_probing.py --model distilbert-base-uncased --n 2000
    python examples/05_layer_probing.py --file my_data.csv --text-col text --label-col group

Saves in outputs/probing/:
    layer_features.npz    the mean vector of every text at every layer (texts x layers x 768)
    probe_scores.csv      accuracy and F1 of the probe at every layer (5-fold cross-validation)
    probe_by_layer.png    the scores as a line plot
Example output:
    layer  accuracy   f1
        0     0.665  0.664
        ...
        9     0.826  0.826
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", default="bert-base-uncased")
ap.add_argument("--file", help="your own .csv / .xlsx (default: 1000 Rotten Tomatoes reviews)")
ap.add_argument("--text-col", default="text")
ap.add_argument("--label-col", default="label")
ap.add_argument("--n", type=int, default=1000, help="how many texts to use")
ap.add_argument("--pooling", choices=["mean", "cls"], default="mean",
                help="mean = average of all tokens, cls = the [CLS] vector")
ap.add_argument("--out", default="outputs/probing")
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. data
if args.file:
    p = Path(args.file)
    df = pd.read_excel(p) if p.suffix in (".xlsx", ".xls") else pd.read_csv(p)
    df = df[[args.text_col, args.label_col]].dropna().rename(columns={args.text_col: "text", args.label_col: "label"})
else:
    from datasets import load_dataset
    df = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train").to_pandas()
df = df.sample(n=min(args.n, len(df)), random_state=0).reset_index(drop=True)
print(f"{len(df)} texts, labels: {df['label'].value_counts().to_dict()}")

# 2. features: one vector per text per layer
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModel.from_pretrained(args.model).to(device).eval()
feats = []
with torch.no_grad():
    for s in range(0, len(df), 32):
        enc = tok(df["text"].iloc[s:s + 32].tolist(), padding=True, truncation=True,
                  max_length=128, return_tensors="pt").to(device)
        hs = torch.stack(model(**enc, output_hidden_states=True).hidden_states, 1)  # (batch, layers, tokens, 768)
        if args.pooling == "cls":
            v = hs[:, :, 0]
        else:                                        # average over real tokens only (mask out padding)
            m = enc["attention_mask"][:, None, :, None].float()
            v = (hs * m).sum(2) / m.sum(2)
        feats.append(v.cpu().numpy())
        print(f"\r  encoded {min(s + 32, len(df))}/{len(df)}", end="")
X = np.concatenate(feats)                            # (texts, layers, 768)
y = df["label"].values
np.savez_compressed(out / "layer_features.npz", X=X, y=y, text=df["text"].values)
print("\nfeatures:", X.shape, "(texts, embedding + layers, numbers)")

# 3. one probe per layer, scored with 5-fold cross-validation
cv = StratifiedKFold(5, shuffle=True, random_state=0)
rows = []
for L in range(X.shape[1]):
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
    r = cross_validate(probe, X[:, L], y, cv=cv, scoring=["accuracy", "f1_macro"])
    rows.append({"layer": L, "accuracy": r["test_accuracy"].mean(), "accuracy_sd": r["test_accuracy"].std(),
                 "f1": r["test_f1_macro"].mean()})
res = pd.DataFrame(rows)
res.to_csv(out / "probe_scores.csv", index=False)
print(res.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.errorbar(res["layer"], res["accuracy"], yerr=res["accuracy_sd"], marker="o", capsize=3)
ax.axhline(df["label"].value_counts(normalize=True).max(), ls="--", c="gray", label="guessing the biggest class")
ax.set_xlabel("layer (0 = embeddings)"); ax.set_ylabel("probe accuracy (5-fold)")
ax.set_title(f"where is the label readable? ({args.model})"); ax.legend()
fig.tight_layout(); fig.savefig(out / "probe_by_layer.png", dpi=150)
print("saved in", out.resolve())
