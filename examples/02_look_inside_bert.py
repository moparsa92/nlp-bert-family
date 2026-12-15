# -*- coding: utf-8 -*-
"""
02 - Look inside any BERT-family model with any sentence, and save the pictures.

    python examples/02_look_inside_bert.py --text "The scientist measured brain signals with a new EEG device."
    python examples/02_look_inside_bert.py --model distilbert-base-uncased --layer 4 --head 3
    python examples/02_look_inside_bert.py --model allenai/scibert_scivocab_uncased

Works with BERT, DistilBERT, RoBERTa, DeBERTa, SciBERT, PubMedBERT, ... (any encoder model).

Saves in outputs/:
    inside_tokens.csv          token, token ID, and the size of its vector at every layer
    inside_attention.png       attention of one head (who looks at whom)
    inside_all_heads.png       a small picture of all heads of one layer
    inside_layer_change.png    how much each token's vector changes from layer to layer
Example output:
    [CLS] the scientist measured brain signals with a new ee ##g device . [SEP]
    stage            shape
    embeddings       (14, 768)
    layer 1..12      (14, 768) each
    attention        12 layers x 12 heads x (14 x 14)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                    # save pictures to files, do not open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", default="bert-base-uncased")
ap.add_argument("--text", default="The scientist measured brain signals with a new EEG device.")
ap.add_argument("--layer", type=int, default=7, help="layer for the attention pictures (1 = first)")
ap.add_argument("--head", type=int, default=10, help="head for the single-head picture (1 = first)")
ap.add_argument("--out", default="outputs")
args = ap.parse_args()
out = Path(args.out); out.mkdir(exist_ok=True)

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModel.from_pretrained(args.model, attn_implementation="eager").eval()
enc = tok(args.text, return_tensors="pt")
tokens = tok.convert_ids_to_tokens(enc["input_ids"][0])
with torch.no_grad():
    o = model(**enc, output_hidden_states=True, output_attentions=True)
H = torch.stack(o.hidden_states)[:, 0].numpy()          # (layers + 1, tokens, size)
A = torch.stack(o.attentions)[:, 0].numpy()             # (layers, heads, tokens, tokens)
n_layers, n_heads = A.shape[:2]

print(" ".join(tokens))
print(f"{'stage':16s} shape")
print(f"{'embeddings':16s} {H[0].shape}")
print(f"{'layer 1..' + str(n_layers):16s} {H[1].shape} each")
print(f"{'attention':16s} {n_layers} layers x {n_heads} heads x ({len(tokens)} x {len(tokens)})")

# 1. table: token, ID, vector length (norm) at every layer
table = pd.DataFrame({"token": tokens, "token_id": enc["input_ids"][0].tolist()})
for L in range(H.shape[0]):
    table[f"norm_L{L}"] = np.linalg.norm(H[L], axis=1).round(2)
table.to_csv(out / "inside_tokens.csv", index=False)

# 2. one head
a = A[args.layer - 1, args.head - 1]
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(a, cmap="Blues", vmin=0)
ax.set_xticks(range(len(tokens)), tokens, rotation=90); ax.set_yticks(range(len(tokens)), tokens)
ax.set_xlabel("looks at"); ax.set_ylabel("word")
ax.set_title(f"{args.model}: layer {args.layer}, head {args.head}")
fig.colorbar(im); fig.tight_layout(); fig.savefig(out / "inside_attention.png", dpi=150)

# 3. all heads of one layer
cols = 6
rows = int(np.ceil(n_heads / cols))
fig, axs = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
for h, ax in enumerate(np.ravel(axs)):
    ax.axis("off")
    if h < n_heads:
        ax.imshow(A[args.layer - 1, h], cmap="Blues", vmin=0); ax.set_title(f"head {h + 1}", fontsize=8)
fig.suptitle(f"all heads of layer {args.layer}"); fig.tight_layout(); fig.savefig(out / "inside_all_heads.png", dpi=150)

# 4. how much each token's vector changes between layers (1 - cosine similarity)
def cos(x, y):
    return (x * y).sum(-1) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1))
change = np.stack([1 - cos(H[L], H[L + 1]) for L in range(n_layers)])   # (layers, tokens)
fig, ax = plt.subplots(figsize=(8, 4))
im = ax.imshow(change.T, cmap="viridis", aspect="auto")
ax.set_yticks(range(len(tokens)), tokens); ax.set_xticks(range(n_layers), range(1, n_layers + 1))
ax.set_xlabel("layer"); ax.set_title("how much each layer changes each token (1 - cosine)")
fig.colorbar(im); fig.tight_layout(); fig.savefig(out / "inside_layer_change.png", dpi=150)
print("saved pictures and table in", out.resolve())
