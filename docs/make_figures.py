"""
Makes every figure in docs/figures/ from the real bert-base-uncased model.

    python docs/make_figures.py

Run it from the course folder. Figures 6b, 11 and 12 read the results that scripts 05, 04
and 03 save in outputs/, so run those scripts first (the figure is skipped if a file is missing).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from transformers import AutoModelForMaskedLM, AutoTokenizer

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
MODEL = "bert-base-uncased"
SENT = "The scientist measured brain signals with a new EEG device."

# ----------------------------------------------------------------- style
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9CA3AF", "axes.labelcolor": "#374151",
    "xtick.color": "#4B5563", "ytick.color": "#4B5563",
    "axes.titleweight": "semibold", "axes.titlesize": 11, "axes.titlecolor": "#111827",
    "axes.titlelocation": "left",
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})
INK, MUTED = "#111827", "#6B7280"
C = {  # (edge, fill)
    "input": ("#15803D", "#DCFCE7"),
    "tok": ("#0F766E", "#CCFBF1"),
    "emb": ("#0E7490", "#CFFAFE"),
    "enc": ("#1D4ED8", "#DBEAFE"),
    "attn": ("#1E40AF", "#BFDBFE"),
    "mlp": ("#374151", "#F3F4F6"),
    "norm": ("#6B7280", "#FFFFFF"),
    "out": ("#7C3AED", "#EDE9FE"),
    "head": ("#C2410C", "#FFEDD5"),
    "special": ("#B91C1C", "#FEE2E2"),
    "mask": ("#A16207", "#FEF9C3"),
}


def box(ax, x, y, w, h, text, kind, fs=10, bold=False, r=0.12, lw=1.4, color=None, z=3, ls="-"):
    ec, fc = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=z + 1,
                color=color or INK, fontweight="semibold" if bold else "normal")


def arrow(ax, p, q, color="#4B5563", lw=1.4, rad=0.0, z=2, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def plus(ax, x, y, z=5):
    ax.add_patch(plt.Circle((x, y), 0.17, fc="white", ec="#374151", lw=1.2, zorder=z))
    ax.text(x, y - 0.01, "+", ha="center", va="center", fontsize=11, zorder=z + 1, color=INK)


def canvas(w, h, figw):
    fig, ax = plt.subplots(figsize=(figw, figw * h / w))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name); plt.close(fig); print("saved", name)


def kind_of(t):
    return "special" if t.startswith("[") else ("mask" if t.startswith("##") else "tok")


# ----------------------------------------------------------------- real model data
tok = AutoTokenizer.from_pretrained(MODEL)
mlm = AutoModelForMaskedLM.from_pretrained(MODEL, attn_implementation="eager").eval()
bert = mlm.bert
enc = tok(SENT, return_tensors="pt")
TOKENS = tok.convert_ids_to_tokens(enc["input_ids"][0])
IDS = enc["input_ids"][0].tolist()
with torch.no_grad():
    o = mlm(**enc, output_hidden_states=True, output_attentions=True)
H = torch.stack(o.hidden_states)[:, 0].numpy()        # (13, 14, 768)
A = torch.stack(o.attentions)[:, 0].numpy()           # (12, 12, 14, 14)
N = len(TOKENS)


# ================================================================= Figure 1: the whole model
def fig1():
    fig, ax = canvas(24, 14.2, 14)
    ax.text(0.2, 13.75, "BERT: an encoder-only Transformer that reads the whole sentence at once",
            fontsize=17, fontweight="bold", color=INK, va="center")

    # --- left: the input text and the tokenizer
    ax.text(2.6, 12.7, "1  Text", fontsize=12.5, fontweight="semibold", color=C["input"][0], ha="center")
    box(ax, 0.3, 10.9, 4.6, 1.4, "The scientist measured\nbrain signals with a\nnew EEG device.", "input", fs=10)
    arrow(ax, (2.6, 10.9), (2.6, 10.1))
    ax.text(2.6, 9.7, "2  Tokenizer (WordPiece)", fontsize=12.5, fontweight="semibold", color=C["tok"][0], ha="center")
    ax.text(2.6, 9.25, "lower-case, cut into known pieces,\nadd [CLS] and [SEP], look up IDs",
            fontsize=9, color=MUTED, ha="center", va="top")
    for i, (t, d) in enumerate(zip(TOKENS, IDS)):
        y = 7.85 - i * 0.52
        box(ax, 0.9, y, 1.9, 0.42, t, kind_of(t), fs=9, r=0.08, lw=1.1)
        ax.text(3.0, y + 0.21, f"{d}", fontsize=8.5, color=MUTED, va="center", family="DejaVu Sans Mono")
    ax.text(3.0, 8.42, "ID", fontsize=8.5, color=MUTED, fontweight="semibold")
    ax.text(0.9, 8.42, "token", fontsize=8.5, color=MUTED, fontweight="semibold")
    arrow(ax, (3.9, 4.6), (6.2, 2.05), rad=0.25)

    # --- centre: embeddings + encoder stack
    cx, w = 6.2, 8.6
    box(ax, cx, 1.2, w, 0.85, "3  Embeddings:  token + position + segment  →  LayerNorm",
        "emb", fs=9.6, bold=True)
    ax.text(cx + w / 2, 0.75, "14 token IDs  →  14 vectors × 768 numbers", fontsize=9, color=MUTED, ha="center")
    arrow(ax, (cx + w / 2, 2.05), (cx + w / 2, 2.85))
    for k in (2, 1):
        ax.add_patch(FancyBboxPatch((cx + 0.22 * k, 2.85 + 0.22 * k), w, 6.0,
                                    boxstyle="round,pad=0,rounding_size=0.15", fc=C["enc"][1],
                                    ec=C["enc"][0], lw=1.1, alpha=0.55, zorder=1))
    box(ax, cx, 2.85, w, 6.0, "", "enc", lw=2.0, r=0.15, z=2)
    ax.text(cx + w / 2, 8.35, "4  Encoder layer", fontsize=12.5, fontweight="bold", ha="center", color=INK, zorder=5)
    box(ax, cx + 0.6, 6.55, w - 1.2, 1.0, "Multi-head self-attention  (12 heads)\nevery token looks at every token",
        "attn", fs=10, lw=1.6, z=4)
    box(ax, cx + 0.6, 5.6, w - 1.2, 0.55, "Add & LayerNorm", "norm", fs=9.5, z=4)
    box(ax, cx + 0.6, 4.15, w - 1.2, 1.0, "Feed-forward (MLP)  768 → 3072 → 768\neach token thinks on its own",
        "mlp", fs=10, lw=1.6, z=4)
    box(ax, cx + 0.6, 3.2, w - 1.2, 0.55, "Add & LayerNorm", "norm", fs=9.5, z=4)
    for y0, y1 in [(3.75, 4.15), (5.15, 5.6), (6.15, 6.55)]:
        arrow(ax, (cx + w / 2, y0), (cx + w / 2, y1), z=5)
    ax.text(cx + w + 0.55, 3.85, "× 12", fontsize=20, fontweight="bold", color=C["enc"][0], va="center")
    ax.text(cx + w + 0.55, 3.1, "same design,\nown weights", fontsize=9, color=MUTED, va="center")
    arrow(ax, (cx + w / 2, 8.85 + 0.44), (cx + w / 2, 10.05))

    # output vectors
    ax.text(cx + w / 2, 12.05, "5  Output: one vector per token  (14 × 768)", fontsize=12.5,
            fontweight="semibold", ha="center", color=C["out"][0])
    cw = w / N
    for i, t in enumerate(TOKENS):
        x = cx + i * cw
        box(ax, x + 0.04, 10.05, cw - 0.08, 1.5, "", "out", r=0.06, lw=1.0)
        col = H[12, i, :40]
        for j in range(8):
            v = np.clip(col[j * 5] / 1.5, -1, 1)
            ax.add_patch(plt.Rectangle((x + 0.14, 10.2 + j * 0.16), cw - 0.28, 0.13,
                                       fc=plt.cm.RdBu_r(0.5 + v / 2), ec="none", zorder=5))
    ax.text(cx + cw / 2, 9.8, "[CLS]", fontsize=8, ha="center", color=C["special"][0], fontweight="semibold", zorder=6)
    ax.text(cx + w - cw / 2, 9.8, "[SEP]", fontsize=8, ha="center", color=C["special"][0], fontweight="semibold", zorder=6)

    # --- right: heads
    hx = 17.3
    ax.text(hx + 3.2, 12.7, "6  Heads: the job on top", fontsize=12.5, fontweight="semibold",
            color=C["head"][0], ha="center")
    heads = [("Fill the blank (MLM)", "[MASK] → 'activity' (0.74)"),
             ("Classify the text", "[CLS] → positive / negative"),
             ("Label every token (NER)", "Curie → PERSON, Paris → PLACE"),
             ("Answer a question", "start + end of the answer span"),
             ("Sentence vector", "mean of tokens → search, clusters")]
    for k, (t, s) in enumerate(heads):
        y = 11.0 - k * 1.95
        box(ax, hx, y, 6.4, 1.45, "", "head", r=0.12)
        ax.text(hx + 0.3, y + 1.0, t, fontsize=10.5, fontweight="semibold", color=INK, va="center")
        ax.text(hx + 0.3, y + 0.45, s, fontsize=9, color="#7C2D12", va="center")
        arrow(ax, (cx + w + 0.1, 10.8), (hx - 0.05, y + 0.72), color="#C2410C", lw=1.1, rad=-0.05)
    ax.text(hx + 3.2, 1.35, "only ONE head is used at a time;\nthe 12 layers below are shared",
            fontsize=9, color=MUTED, ha="center")
    save(fig, "fig1_overview.png")



# ================================================================= Figure 2: the tokenizer
def fig2():
    fig, ax = canvas(30, 13.4, 15)
    ax.text(0.2, 13.0, "Step 1, the tokenizer: from text to token IDs", fontsize=17, fontweight="bold", color=INK, va="center")
    words = ["the", "scientist", "measured", "brain", "signals", "with", "a", "new", "eeg", "device", "."]
    rows = [
        ("a", "Your text", None),
        ("b", "Lower-case and split\non spaces and punctuation", words),
        ("c", "WordPiece: unknown words\nare cut into known pieces", TOKENS[1:-1]),
        ("d", "Add the special tokens", TOKENS),
        ("e", "Look up the ID of\neach token", [str(i) for i in IDS]),
    ]
    x0, cw, gap = 5.6, 1.35, 0.1
    for r, (letter, label, items) in enumerate(rows):
        y = 11.4 - r * 1.55
        ax.text(0.2, y + 0.25, letter, fontsize=13, fontweight="bold", color=C["tok"][0], va="center")
        ax.text(0.75, y + 0.25, label, fontsize=10, color=INK, va="center")
        if items is None:
            box(ax, x0, y - 0.05, 14.5, 0.6, SENT, "input", fs=11)
            continue
        off = 0 if len(items) == N else (cw + gap)
        for i, t in enumerate(items):
            k = "tok"
            if r == 2 and t in ("ee", "##g"): k = "mask"
            if r >= 3 and TOKENS[i].startswith("["): k = "special"
            if r >= 3 and TOKENS[i] in ("ee", "##g"): k = "mask"
            box(ax, x0 + off + i * (cw + gap), y - 0.05, cw, 0.6, t, k, fs=9.5 if len(t) < 8 else 8.2, r=0.08, lw=1.1)
        if r > 0:
            arrow(ax, (x0 + 9.4, y + 1.05), (x0 + 9.4, y + 0.6), lw=1.1)
    ax.text(x0 + 13 * (cw + gap) + 0.3, 11.4 - 2 * 1.55 + 0.25, '"eeg" is not in the vocabulary,\nso it becomes  ee + ##g\n(## = "glued to the piece before")',
            fontsize=9, color="#854D0E", va="center")
    ax.text(x0 + 0.6, 11.4 - 3 * 1.55 - 0.45, "[CLS] = start, its vector is used to classify the whole text.   IDs come from a vocabulary of 30,522 tokens", fontsize=9, color=C["special"][0])
    ax.text(x0 + 13 * (cw + gap) - 0.4, 11.4 - 3 * 1.55 - 0.45, "[SEP] = end", fontsize=9, color=C["special"][0], ha="right")

    # --- bottom: a batch with padding, attention mask and token types
    y0 = 2.6
    ax.text(0.2, y0 + 1.85, "f", fontsize=13, fontweight="bold", color=C["tok"][0], va="center")
    ax.text(0.75, y0 + 1.85, "Many texts at once (a batch): shorter ones are filled with [PAD], and the attention mask says which tokens are real",
            fontsize=10, color=INK, va="center")
    pair = tok("Brain waves were recorded.", "They were clean.")
    short = tok("Bread is good.")
    def draw_row(y, toks_, mask_, types_, label):
        ax.text(0.75, y + 0.25, label, fontsize=9.5, color=MUTED, va="center")
        for i in range(len(toks_)):
            t = toks_[i]
            k = "special" if t.startswith("[") and t != "[PAD]" else ("norm" if t == "[PAD]" else "tok")
            box(ax, x0 + i * (cw + gap), y - 0.05, cw, 0.55, t, k, fs=9 if len(t) < 8 else 8.2, r=0.08, lw=1.0,
                color=MUTED if t == "[PAD]" else None, ls="--" if t == "[PAD]" else "-")
            ax.text(x0 + i * (cw + gap) + cw / 2, y - 0.4, str(mask_[i]), fontsize=9, ha="center",
                    color="#15803D" if mask_[i] else "#B91C1C", fontweight="semibold")
            ax.text(x0 + i * (cw + gap) + cw / 2, y - 0.8, str(types_[i]), fontsize=9, ha="center", color="#1D4ED8")
    t1 = tok.convert_ids_to_tokens(pair["input_ids"])
    L = len(t1)
    t2 = tok.convert_ids_to_tokens(short["input_ids"]) + ["[PAD]"] * (L - len(short["input_ids"]))
    m2 = [1] * len(short["input_ids"]) + [0] * (L - len(short["input_ids"]))
    draw_row(y0 + 0.75, t1, pair["attention_mask"], pair["token_type_ids"], "text 1 (a pair)")
    draw_row(y0 - 0.95, t2, m2, [0] * L, "text 2")
    for y, lab in [(y0 + 0.75, None), (y0 - 0.95, None)]:
        ax.text(x0 - 0.2, y - 0.4, "attention_mask", fontsize=8.5, color="#15803D", ha="right", va="center")
        ax.text(x0 - 0.2, y - 0.8, "token_type_ids", fontsize=8.5, color="#1D4ED8", ha="right", va="center")
    ax.text(x0 + L * (cw + gap) + 0.3, y0 + 0.5, "token_type_ids:\n0 = first text,\n1 = second text\n(used for pairs, e.g.\nquestion + paragraph)",
            fontsize=9, color="#1D4ED8", va="center")
    ax.text(x0 + L * (cw + gap) + 0.3, y0 - 1.25, "attention_mask:\n1 = real token,\n0 = padding, ignored", fontsize=9, color="#15803D", va="center")
    save(fig, "fig2_tokenizer.png")


# ================================================================= Figure 3: embeddings
def fig3():
    emb = bert.embeddings
    fig = plt.figure(figsize=(14, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 0.8, 1.05], wspace=0.5)
    ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 10); ax.set_ylim(0, 9); ax.axis("off"); ax.set_aspect("equal")
    ax.text(0, 8.7, "a   Three lookup tables, added together", fontsize=11, fontweight="semibold", color=INK)
    tables = [("Token table", "30,522 rows × 768", "row 4167 = 'brain'", "emb"),
              ("Position table", "512 rows × 768", "row 4 = 5th place", "emb"),
              ("Segment table", "2 rows × 768", "row 0 = first text", "emb")]
    for k, (t, s, e, kind) in enumerate(tables):
        y = 6.6 - k * 2.0
        box(ax, 0.1, y, 3.6, 1.45, "", kind, r=0.1)
        ax.text(1.9, y + 1.05, t, ha="center", fontsize=10.5, fontweight="semibold")
        ax.text(1.9, y + 0.62, s, ha="center", fontsize=9, color=MUTED)
        ax.text(1.9, y + 0.22, e, ha="center", fontsize=9, color=C["emb"][0])
        arrow(ax, (3.75, y + 0.72), (5.2, 4.7), lw=1.1, rad=0.0)
    plus(ax, 5.4, 4.7)
    arrow(ax, (5.6, 4.7), (6.2, 4.7))
    box(ax, 6.2, 4.3, 2.0, 0.8, "LayerNorm", "norm", fs=9.5)
    arrow(ax, (8.2, 4.7), (8.5, 4.7))
    box(ax, 8.5, 3.6, 1.4, 2.2, "14\n×\n768", "out", fs=10.5, bold=True)
    ax.text(5.0, 1.2, "LayerNorm rescales each vector to mean 0 and spread 1,\nthen applies a learned scale. Dropout is off in use mode.",
            fontsize=8.8, color=MUTED, ha="center")

    pos = emb.position_embeddings.weight[:64].detach().numpy()
    pn = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    ax2 = fig.add_subplot(gs[1])
    im = ax2.imshow(pn @ pn.T, cmap="viridis", vmin=-0.2, vmax=1)
    ax2.set_title("b   Position vectors: neighbours\n     are similar", fontsize=11)
    ax2.set_xlabel("position"); ax2.set_ylabel("position")
    fig.colorbar(im, ax=ax2, fraction=0.046, label="cosine similarity")

    ax3 = fig.add_subplot(gs[2])
    im = ax3.imshow(H[0][:, :64], cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax3.set_yticks(range(N), TOKENS, fontsize=8.5)
    ax3.set_xlabel("first 64 of the 768 numbers")
    ax3.set_title("c   Real output of the embedding layer\n     (layer 0) for our sentence", fontsize=11)
    fig.colorbar(im, ax=ax3, fraction=0.046)
    save(fig, "fig3_embeddings.png")


# ================================================================= Figure 4: inside one encoder layer
def fig4():
    fig, ax = canvas(24, 12.6, 14)
    ax.text(0.2, 12.25, "Step 3, inside one encoder layer", fontsize=17, fontweight="bold", color=INK, va="center")
    # left: the block
    ax.text(4.5, 11.3, "One encoder layer  (× 12)", fontsize=12.5, fontweight="bold", color=C["enc"][0], ha="center")
    ax.text(4.5, 10.8, "same shape in and out: 14 × 768", fontsize=9.5, color=MUTED, ha="center")
    x, w, mid = 1.8, 5.4, 4.5
    ax.text(mid, 0.35, "input  14 × 768", ha="center", fontsize=10.5)
    arrow(ax, (mid, 0.7), (mid, 1.6))
    box(ax, x, 1.6, w, 1.1, "Multi-head self-attention", "attn", fs=11, bold=True, lw=1.8)
    arrow(ax, (mid, 2.7), (mid, 3.35))
    plus(ax, mid, 3.52)
    ax.plot([mid, 1.0, 1.0, mid - 0.17], [1.15, 1.15, 3.52, 3.52], color="#9CA3AF", lw=1.3, zorder=1)
    ax.text(0.75, 2.35, "residual", rotation=90, fontsize=8.5, color=MUTED, va="center")
    arrow(ax, (mid, 3.69), (mid, 4.2))
    box(ax, x, 4.2, w, 0.75, "LayerNorm", "norm", fs=10.5)
    arrow(ax, (mid, 4.95), (mid, 5.6))
    box(ax, x, 5.6, w, 1.1, "MLP  768 → 3072 → 768", "mlp", fs=11, bold=True, lw=1.8)
    arrow(ax, (mid, 6.7), (mid, 7.35))
    plus(ax, mid, 7.52)
    ax.plot([mid, 1.0, 1.0, mid - 0.17], [5.25, 5.25, 7.52, 7.52], color="#9CA3AF", lw=1.3, zorder=1)
    arrow(ax, (mid, 7.69), (mid, 8.2))
    box(ax, x, 8.2, w, 0.75, "LayerNorm", "norm", fs=10.5)
    arrow(ax, (mid, 8.95), (mid, 9.75))
    ax.text(mid, 10.05, "output  14 × 768  →  next layer", ha="center", fontsize=10.5)
    ax.text(x + w + 0.2, 2.15, "tokens share\ninformation", fontsize=9, color=MUTED, va="center")
    ax.text(x + w + 0.2, 6.15, "each token alone;\nGELU in the middle", fontsize=9, color=MUTED, va="center")
    ax.text(x + w + 0.2, 3.52, "add the input back\n(keeps old information)", fontsize=9, color=MUTED, va="center")

    # right: how attention works for one head
    ax.text(16.6, 11.3, "Self-attention, one head", fontsize=12.5, fontweight="bold", color=C["attn"][0], ha="center")
    ax.text(16.6, 10.8, "12 heads run side by side, each with 64 numbers per token", fontsize=9.5, color=MUTED, ha="center")
    bx = 10.6
    box(ax, bx, 0.9, 12.0, 0.8, "token vectors  X   (14 × 768)", "out", fs=10.5)
    for k, (nm, desc) in enumerate([("Q = X·Wq", "query: what am I looking for?"),
                                    ("K = X·Wk", "key: what do I contain?"),
                                    ("V = X·Wv", "value: what will I pass on?")]):
        xx = bx + k * 4.1
        arrow(ax, (xx + 1.9, 1.7), (xx + 1.9, 2.4), lw=1.1)
        box(ax, xx, 2.4, 3.8, 1.25, "", "attn", r=0.1)
        ax.text(xx + 1.9, 3.27, nm, ha="center", fontsize=10.5, fontweight="semibold")
        ax.text(xx + 1.9, 2.75, desc, ha="center", fontsize=8.6, color="#1E3A8A")
    box(ax, bx, 4.5, 8.0, 1.25, "", "norm")
    ax.text(bx + 4.0, 5.37, "scores = Q · Kᵀ / √64", ha="center", fontsize=11, fontweight="semibold")
    ax.text(bx + 4.0, 4.85, "how well each query matches each key  (14 × 14)", ha="center", fontsize=8.8, color=MUTED)
    arrow(ax, (bx + 1.9, 3.65), (bx + 2.5, 4.5), lw=1.1); arrow(ax, (bx + 6.0, 3.65), (bx + 5.5, 4.5), lw=1.1)
    arrow(ax, (bx + 4.0, 5.75), (bx + 4.0, 6.35), lw=1.1)
    box(ax, bx, 6.35, 8.0, 1.25, "", "norm")
    ax.text(bx + 4.0, 7.22, "weights = softmax(scores)", ha="center", fontsize=11, fontweight="semibold")
    ax.text(bx + 4.0, 6.7, "each row adds up to 1  (the attention map)", ha="center", fontsize=8.8, color=MUTED)
    arrow(ax, (bx + 4.0, 7.6), (bx + 4.0, 8.2), lw=1.1)
    box(ax, bx, 8.2, 12.0, 1.25, "", "attn", lw=1.6)
    ax.text(bx + 6.0, 9.07, "output = weights · V,  then join 12 heads → 14 × 768", ha="center", fontsize=11, fontweight="semibold")
    ax.text(bx + 6.0, 8.55, "each token becomes a weighted mix of the values of the tokens it looks at", ha="center", fontsize=8.8, color="#1E3A8A")
    arrow(ax, (bx + 10.1, 3.65), (bx + 10.1, 8.2), lw=1.1)
    save(fig, "fig4_encoder_layer.png")


# ================================================================= Figure 5: real attention heads
def fig5():
    picks = [(3, 10, "looks at the NEXT token"), (4, 6, "looks at the PREVIOUS token"),
             (7, 10, "words look at the word they depend on"), (9, 1, "")]
    # choose the 4th example: the head where most attention goes to [SEP] ("resting" head)
    sep = A[:, :, :, -1].mean(axis=2)
    l, h = np.unravel_index(sep.argmax(), sep.shape)
    picks[3] = (l + 1, h + 1, "parks attention on [SEP]")
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.4))
    for ax, (l, h, t) in zip(axs, picks):
        ax.imshow(A[l - 1, h - 1], cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(N), TOKENS, rotation=90, fontsize=8)
        ax.set_yticks(range(N), TOKENS, fontsize=8)
        ax.set_title(f"layer {l}, head {h}\n{t}", fontsize=10.5)
        for sp in ax.spines.values(): sp.set_visible(False)
    axs[0].set_ylabel("each token (row)…")
    for ax in axs: ax.set_xlabel("…looks at (column)", fontsize=9)
    fig.suptitle("Step 3b: real attention maps of four heads for our sentence (dark = strong)",
                 x=0.01, ha="left", fontsize=14, fontweight="bold", y=1.04)
    fig.tight_layout()
    save(fig, "fig5_attention_heads.png")



# ================================================================= Figure 6: what the layers know
def fig6():
    import torch.nn.functional as F

    def vecs(sentence, word):
        e = tok(sentence, return_tensors="pt")
        with torch.no_grad():
            hs = bert(**e, output_hidden_states=True).hidden_states
        p = tok.convert_ids_to_tokens(e["input_ids"][0]).index(word)
        return torch.stack([h[0, p] for h in hs])
    river = vecs("He sat on the bank of the river.", "bank")
    river2 = vecs("The boat stopped near the muddy bank.", "bank")
    money = vecs("She put her money in the bank.", "bank")
    same = F.cosine_similarity(river, river2, dim=1).numpy()
    diff = F.cosine_similarity(river, money, dim=1).numpy()

    # the fill-in-the-blank head applied to every layer (it was trained only for the last one)
    masked = SENT.replace("signals", "[MASK]")
    e = tok(masked, return_tensors="pt")
    pos = (e["input_ids"][0] == tok.mask_token_id).nonzero().item()
    with torch.no_grad():
        hs = bert(**e, output_hidden_states=True).hidden_states
        target = tok.convert_tokens_to_ids("activity")
        p_act, top_words = [], []
        for h in hs:
            pr = mlm.cls(h)[0, pos].softmax(-1)
            p_act.append(pr[target].item()); top_words.append(tok.decode([pr.argmax().item()]))

    probe = Path("outputs/probing/probe_scores.csv")
    n = 3 if probe.exists() else 2
    fig, axs = plt.subplots(1, n, figsize=(5.2 * n, 4.3))
    L = np.arange(13)
    ax = axs[0]
    ax.plot(L, same, "o-", color="#1D4ED8", label='river bank  vs  muddy bank')
    ax.plot(L, diff, "o-", color="#C2410C", label='river bank  vs  money bank')
    ax.fill_between(L, diff, same, color="#E5E7EB", zorder=0)
    ax.set_xlabel("layer (0 = embeddings)"); ax.set_ylabel("cosine similarity of 'bank'")
    ax.set_title("a   The word 'bank' splits into two meanings")
    ax.legend(fontsize=8.5, frameon=False, loc="lower left"); ax.set_xticks(L); ax.set_ylim(0.3, 1.0)
    ax.annotate("same word,\nsame vector", (0, 0.95), (2.2, 0.92), fontsize=8.5, color=MUTED,
                arrowprops=dict(arrowstyle="-", color="#9CA3AF"))

    ax = axs[1]
    ax.bar(L, p_act, color=["#C7D2FE"] * 12 + ["#4338CA"])
    for x, (pp, w) in enumerate(zip(p_act, top_words)):
        ax.text(x, pp + 0.02, w, rotation=90, ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_ylim(0, 1.15); ax.set_xticks(L)
    ax.set_xlabel("layer"); ax.set_ylabel("probability of 'activity'")
    ax.set_title("b   Fill-the-blank head read at each layer\n     (label = its top word)")

    if probe.exists():
        r = pd.read_csv(probe)
        ax = axs[2]
        ax.errorbar(r["layer"], r["accuracy"], yerr=r["accuracy_sd"], fmt="o-", color="#15803D", capsize=3)
        ax.axhline(0.5, ls="--", color="#9CA3AF"); ax.text(12, 0.51, "chance", ha="right", fontsize=8.5, color=MUTED)
        best = r.loc[r["accuracy"].idxmax()]
        ax.annotate(f"best: layer {int(best.layer)}\n{best.accuracy:.2f}", (best.layer, best.accuracy),
                    (best.layer - 3.5, best.accuracy - 0.16), fontsize=9, arrowprops=dict(arrowstyle="-", color="#9CA3AF"))
        ax.set_xticks(L); ax.set_xlabel("layer"); ax.set_ylabel("probe accuracy (5-fold)")
        ax.set_title("c   Is the review positive? A simple probe\n     reads it best from middle-upper layers")
    fig.suptitle("Step 4: what the output of each layer contains (real results, bert-base-uncased)",
                 x=0.01, ha="left", fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout(); save(fig, "fig6_layers_know.png")


# ================================================================= Figure 7: the heads
def fig7():
    fig, ax = canvas(30, 9.6, 16)
    ax.text(0.2, 9.25, "Step 5, the heads: one small layer on top turns the vectors into an answer",
            fontsize=17, fontweight="bold", color=INK, va="center")
    panels = [
        ("Fill the blank", "masked language model", ["[CLS]", "brain", "[MASK]", "with", "EEG", "[SEP]"], [2],
         "Linear + softmax\nover 30,522 words", "activity  0.74\nfunction  0.03"),
        ("Classify the text", "sequence classification", ["[CLS]", "a", "great", "film", "!", "[SEP]"], [0],
         "Linear 768 → 2\n+ softmax", "positive  0.98\nnegative  0.02"),
        ("Label every token", "token classification (NER)", ["[CLS]", "Marie", "Curie", "in", "Paris", "[SEP]"], [1, 2, 3, 4],
         "Linear 768 → 9\nfor every token", "PER  PER  O  LOC"),
        ("Answer a question", "extractive QA", ["[CLS]", "who?", "[SEP]", "Hans", "Berger", "[SEP]"], [3, 4],
         "Linear 768 → 2\nstart score, end score", "start = Hans\nend = Berger"),
        ("Sentence vector", "pooling (Sentence-BERT)", ["[CLS]", "brain", "waves", "were", "recorded", "[SEP]"], [1, 2, 3, 4],
         "mean of the\ntoken vectors", "1 vector × 768\n→ cosine similarity"),
    ]
    pw = 5.8
    for k, (title, sub, toks_, used, head, result) in enumerate(panels):
        x = 0.3 + k * (pw + 0.15)
        ax.text(x + pw / 2, 8.3, title, ha="center", fontsize=12, fontweight="semibold", color=C["head"][0])
        ax.text(x + pw / 2, 7.85, sub, ha="center", fontsize=9, color=MUTED)
        cw = pw / 6
        for i, t in enumerate(toks_):
            kind = "out" if i in used else "norm"
            box(ax, x + i * cw + 0.05, 1.0, cw - 0.1, 1.1, "", kind, r=0.06, lw=1.2 if i in used else 0.9)
            ax.text(x + i * cw + cw / 2, 0.6, t, ha="center", fontsize=7.6, rotation=0,
                    color=INK if i in used else MUTED)
            if i in used:
                arrow(ax, (x + i * cw + cw / 2, 2.1), (x + pw / 2, 3.2), color="#7C3AED", lw=1.0)
        box(ax, x + 0.4, 3.2, pw - 0.8, 1.4, head, "head", fs=9.6)
        arrow(ax, (x + pw / 2, 4.6), (x + pw / 2, 5.3))
        box(ax, x + 0.4, 5.3, pw - 0.8, 1.6, result, "input", fs=10, bold=True)
    ax.text(15, 0.05, "purple = the output vectors from layer 12 that the head uses;  grey = ignored by this head",
            ha="center", fontsize=9.5, color=MUTED)
    save(fig, "fig7_heads.png")


# ================================================================= Figure 8: the family
def fig8():
    fam = [  # name, year (decimal), million parameters, group
        ("BERT-base", 2018.8, 110, "original"), ("BERT-large", 2018.8, 340, "original"),
        ("mBERT (104 languages)", 2018.9, 178, "multilingual"),
        ("BioBERT", 2019.1, 110, "science"), ("SciBERT", 2019.25, 110, "science"),
        ("RoBERTa-base", 2019.55, 125, "better training"), ("RoBERTa-large", 2019.55, 355, "better training"),
        ("Sentence-BERT", 2019.65, 110, "sentence vectors"),
        ("ALBERT-base", 2019.75, 12, "smaller / faster"), ("DistilBERT", 2019.8, 66, "smaller / faster"),
        ("XLM-RoBERTa-base", 2019.85, 270, "multilingual"),
        ("ELECTRA-base", 2020.2, 110, "better training"),
        ("PubMedBERT", 2020.6, 110, "science"),
        ("all-MiniLM-L6-v2", 2021.6, 22, "sentence vectors"),
        ("DeBERTa-v3-base", 2021.9, 184, "better training"),
        ("ModernBERT-base", 2024.97, 149, "modern"), ("ModernBERT-large", 2024.97, 395, "modern"),
        ("NeoBERT", 2025.15, 250, "modern"),
    ]
    colors = {"original": "#111827", "better training": "#1D4ED8", "smaller / faster": "#0F766E",
              "sentence vectors": "#7C3AED", "science": "#C2410C", "multilingual": "#A16207", "modern": "#BE185D"}
    fig, ax = plt.subplots(figsize=(13, 6))
    for name, yr, p, g in fam:
        ax.scatter(yr, p, s=60 + p * 0.6, color=colors[g], alpha=0.85, edgecolor="white", lw=1.2, zorder=3)
    offsets = {"BERT-large": (6, 4), "RoBERTa-large": (6, 2), "BERT-base": (-8, -14), "BioBERT": (6, 6),
               "SciBERT": (-20, -16), "Sentence-BERT": (6, 6), "RoBERTa-base": (-30, 10), "ELECTRA-base": (6, -12),
               "PubMedBERT": (6, 4), "mBERT (104 languages)": (6, 4), "XLM-RoBERTa-base": (6, 4),
               "ModernBERT-base": (-70, -14), "ModernBERT-large": (-75, 6), "NeoBERT": (-30, 12)}
    for name, yr, p, g in fam:
        ax.annotate(name, (yr, p), xytext=offsets.get(name, (6, 4)), textcoords="offset points",
                    fontsize=9, color=colors[g])
    ax.set_yscale("log"); ax.set_yticks([10, 30, 100, 300], ["10 M", "30 M", "100 M", "300 M"])
    ax.set_ylim(8, 600); ax.set_xlim(2018.4, 2025.6)
    ax.set_xlabel("year released"); ax.set_ylabel("parameters (log scale)")
    for g, c in colors.items():
        ax.scatter([], [], color=c, s=60, label=g)
    ax.legend(frameon=False, fontsize=9, loc="lower right", ncol=2, title="kind of model")
    ax.grid(axis="y", color="#F3F4F6"); ax.set_axisbelow(True)
    ax.set_title("The BERT family: same idea (encoder-only Transformer), different size, data or training",
                 fontsize=13)
    fig.tight_layout(); save(fig, "fig8_family.png")


# ================================================================= Figure 9: pre-training and fine-tuning
def fig9():
    fig, ax = canvas(26, 10.4, 14)
    ax.text(0.2, 10.05, "How BERT learned: pre-training once, then fine-tuning for your job", fontsize=17,
            fontweight="bold", color=INK, va="center")
    # pre-training
    ax.text(6.3, 9.0, "1  Pre-training  (done by Google, 2018)", ha="center", fontsize=12.5, fontweight="bold", color=C["enc"][0])
    ax.text(6.3, 8.5, "3.3 billion words of books + English Wikipedia, no labels needed", ha="center", fontsize=9.5, color=MUTED)
    toks_ = ["[CLS]", "the", "scientist", "[MASK]", "brain", "signals", "[SEP]"]
    cw = 1.65
    for i, t in enumerate(toks_):
        box(ax, 0.6 + i * cw, 1.0, cw - 0.12, 0.65, t, "mask" if t == "[MASK]" else ("special" if t.startswith("[") else "tok"), fs=9.3, r=0.08)
    arrow(ax, (6.3, 1.65), (6.3, 2.3))
    box(ax, 0.6, 2.3, 11.4, 1.6, "BERT  (12 layers, starts from random numbers)", "enc", fs=11, bold=True, lw=1.8)
    arrow(ax, (0.6 + 3 * cw + (cw - 0.12) / 2, 3.9), (0.6 + 3 * cw + (cw - 0.12) / 2, 4.6))
    box(ax, 2.6, 4.6, 7.4, 1.0, "guess the hidden word:  'measured'?", "head", fs=10.5)
    ax.text(6.3, 7.3, "Masked language model: hide 15 % of the tokens and\nlearn to guess them from BOTH sides. Repeat billions of times.",
            ha="center", fontsize=9.5, color=INK)
    ax.text(6.3, 5.95, "", ha="center")
    ax.text(6.3, 0.45, "(the original also learned: does sentence B follow sentence A?)", ha="center", fontsize=8.8, color=MUTED)
    # arrow between
    arrow(ax, (12.4, 3.1), (13.9, 3.1), lw=2.2, color=C["enc"][0])
    ax.text(13.15, 3.5, "copy the\nweights", ha="center", fontsize=8.8, color=C["enc"][0])
    # fine-tuning
    ax.text(19.6, 9.0, "2  Fine-tuning  (done by you, minutes to hours)", ha="center", fontsize=12.5, fontweight="bold", color=C["head"][0])
    ax.text(19.6, 8.5, "a few thousand labelled examples of YOUR task", ha="center", fontsize=9.5, color=MUTED)
    toks_ = ["[CLS]", "a", "moving", "and", "clever", "film", "[SEP]"]
    for i, t in enumerate(toks_):
        box(ax, 14.0 + i * cw, 1.0, cw - 0.12, 0.65, t, "special" if t.startswith("[") else "tok", fs=9.3, r=0.08)
    arrow(ax, (19.6, 1.65), (19.6, 2.3))
    box(ax, 14.0, 2.3, 11.4, 1.6, "the same BERT  (pre-trained weights)", "enc", fs=11, bold=True, lw=1.8)
    arrow(ax, (14.0 + (cw - 0.12) / 2, 3.9), (16.2, 4.6))
    box(ax, 15.6, 4.6, 8.0, 1.0, "NEW small head:  [CLS] → positive / negative", "head", fs=10.5)
    ax.text(19.6, 7.3, "Compare the answer with the true label, and nudge ALL weights a\nlittle (small learning rate, 2-4 passes over the data).",
            ha="center", fontsize=9.5, color=INK)
    ax.text(19.6, 6.1, "true label: positive", ha="center", fontsize=10, color="#15803D", fontweight="semibold")
    save(fig, "fig9_pretrain_finetune.png")


# ================================================================= Figure 10: Spyder layout
def fig10():
    fig, ax = canvas(20, 12, 13)
    box(ax, 0.4, 0.4, 19.2, 11.2, "", "norm", r=0.2, lw=1.6)
    ax.add_patch(plt.Rectangle((0.42, 10.4), 19.16, 1.18, fc="#E5E7EB", ec="none", zorder=1))
    ax.text(0.8, 11.0, "Spyder", fontsize=13, fontweight="bold", va="center")
    mx = 2.7
    for m in ["File", "Edit", "Search", "Source", "Run", "Debug", "Consoles", "Projects", "Tools", "View", "Help"]:
        ax.text(mx, 11.0, m, fontsize=9.5, color="#374151", va="center")
        mx += 0.16 * len(m) + 0.45
    ax.add_patch(plt.Rectangle((0.42, 9.45), 19.16, 0.95, fc="#F3F4F6", ec="none", zorder=1))
    for x, w, t, k in [(0.7, 1.2, "Open", "norm"), (2.05, 1.2, "Save", "norm"), (3.4, 2.3, "Run file  F5", "input"),
                       (5.85, 3.3, "Run cell  Ctrl+Enter", "input"), (9.3, 4.4, "Run cell, go next  Shift+Enter", "input")]:
        box(ax, x, 9.6, w, 0.65, t, k, fs=9.3, r=0.08)
    box(ax, 13.9, 9.6, 5.4, 0.65, "working folder:  ...\\nlp-bert-family", "norm", fs=8.8, r=0.04)
    # editor
    box(ax, 0.7, 0.7, 10.6, 8.5, "", "norm", r=0.04, lw=1.2)
    ax.add_patch(plt.Rectangle((0.72, 8.6), 10.56, 0.58, fc="#E5E7EB", ec="none", zorder=4))
    ax.text(1.0, 8.89, "00_handson_spyder.py", fontsize=9.5, va="center", zorder=5)
    ax.add_patch(plt.Rectangle((0.72, 5.25), 10.56, 3.2, fc="#FEF9C3", ec="none", zorder=4))
    code = [("# %% CELL 3 - Step 1: the tokenizer turns text into token IDs", "#15803D"),
            ("import pandas as pd", INK), ("", INK),
            ('enc = tokenizer(SENTENCE, return_tensors="pt")', INK),
            ('tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])', INK), ("", INK),
            ("# %% CELL 4 - Step 2: the embedding layer", "#15803D"),
            ("emb = model.bert.embeddings", INK)]
    for i, (line, col) in enumerate(code):
        y = 8.1 - i * 0.48
        ax.text(1.0, y, str(60 + i), fontsize=8.5, color="#9CA3AF", family="DejaVu Sans Mono", zorder=5)
        ax.text(1.55, y, line, fontsize=8.3, color=col, family="DejaVu Sans Mono", zorder=5)
    ax.text(6.0, 1.5, "EDITOR\nyour code; the yellow block is the current cell", ha="center", fontsize=10.5,
            color="#1D4ED8", fontweight="semibold", zorder=5)
    # variable explorer
    box(ax, 11.6, 4.95, 7.7, 4.25, "", "norm", r=0.04, lw=1.2)
    ax.add_patch(plt.Rectangle((11.62, 8.6), 7.66, 0.58, fc="#E5E7EB", ec="none", zorder=4))
    ax.text(11.9, 8.89, "Variable Explorer", fontsize=9.5, va="center", zorder=5)
    rows = [("Name", "Type", "Size"), ("token_table", "DataFrame", "(14, 5)"), ("hidden", "Tensor", "[13, 14, 768]"),
            ("attn", "Tensor", "[12, 12, 14, 14]"), ("tokens", "list", "14")]
    for i, r in enumerate(rows):
        for x, t in zip([11.9, 14.2, 16.4], r):
            ax.text(x, 8.1 - i * 0.5, t, fontsize=8.8, fontweight="semibold" if i == 0 else "normal", zorder=5)
    ax.text(15.45, 5.35, "VARIABLE EXPLORER: what each cell made", ha="center", fontsize=9.5,
            color="#1D4ED8", fontweight="semibold", zorder=5)
    # console
    ax.add_patch(FancyBboxPatch((11.6, 0.7), 7.7, 4.0, boxstyle="round,pad=0,rounding_size=0.04",
                                fc="#111827", ec="#6B7280", lw=1.2, zorder=3))
    ax.add_patch(plt.Rectangle((11.62, 4.1), 7.66, 0.58, fc="#E5E7EB", ec="none", zorder=4))
    ax.text(11.9, 4.39, "IPython Console", fontsize=9.5, va="center", zorder=5)
    for i, t in enumerate(["In [3]: runcell(3, ...)", " position     token  token_id",
                           "        0     [CLS]       101", "        1       the      1996", "In [4]: _"]):
        ax.text(11.9, 3.6 - i * 0.42, t, fontsize=8.3, color="#E5E7EB", family="DejaVu Sans Mono", zorder=5)
    ax.text(15.45, 1.05, "CONSOLE: printed results and errors", ha="center", fontsize=9.5,
            color="#93C5FD", fontweight="semibold", zorder=5)
    save(fig, "fig10_spyder_layout.png")


# ================================================================= Figure 11: fine-tuning results
def fig11():
    d = Path("outputs/classifier")
    if not (d / "metrics.json").exists():
        print("skip fig11: run examples/04_train_classifier.py first"); return
    from sklearn.metrics import confusion_matrix
    m = json.loads((d / "metrics.json").read_text())
    pr = pd.read_csv(d / "test_predictions.csv")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1.1, 1, 0.8]})
    ax = axs[0]
    names = ["accuracy", "f1", "precision", "recall"]
    x = np.arange(4)
    b = [m["baseline_tfidf"][k] for k in names]; t = [m["bert"][k] for k in names]
    ax.bar(x - 0.2, b, 0.38, color="#9CA3AF", label="TF-IDF + logistic regression")
    ax.bar(x + 0.2, t, 0.38, color="#1D4ED8", label=m["model"] + " (fine-tuned)")
    for xi, v in zip(x - 0.2, b): ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=8.5)
    for xi, v in zip(x + 0.2, t): ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=8.5, color="#1D4ED8")
    ax.set_xticks(x, ["accuracy", "F1", "precision", "recall"]); ax.set_ylim(0.5, 0.95)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left"); ax.set_title(f"a   Test set ({m['test_size']} reviews never seen)")
    ax = axs[1]
    labs = ["negative", "positive"]
    cm = confusion_matrix(pr["true"], pr["predicted"], labels=labs)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks([0, 1], labs); ax.set_yticks([0, 1], labs)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("b   Confusion matrix (BERT)")
    for sp in ax.spines.values(): sp.set_visible(False)
    ax = axs[2]
    edges = [0.5, 0.7, 0.9, 0.99, 1.0001]
    names = ["50-70 %", "70-90 %", "90-99 %", "99-100 %"]
    pr["bin"] = pd.cut(pr["probability"], edges, labels=names, right=False)
    g = pr.groupby("bin", observed=False).apply(lambda x: pd.Series({"err": (x.true != x.predicted).mean(), "n": len(x)}))
    bars = ax.bar(names, g["err"] * 100, color=["#C2410C", "#EA580C", "#FB923C", "#FED7AA"], edgecolor="#9A3412")
    for b_, (e, n) in zip(bars, zip(g["err"], g["n"])):
        ax.text(b_.get_x() + b_.get_width() / 2, e * 100 + 1, f"{e * 100:.0f} %\n(n={int(n)})", ha="center", fontsize=8.5)
    ax.set_xlabel("model's confidence"); ax.set_ylabel("share of wrong answers (%)")
    ax.set_ylim(0, max(g["err"]) * 100 + 12)
    ax.set_title("c   Lower confidence, more mistakes")
    fig.suptitle("Your own classifier: real results of script 04", x=0.01, ha="left", fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout(); save(fig, "fig11_finetune_results.png")


# ================================================================= Figure 12: meaning map
def fig12():
    f = Path("outputs/texts_with_clusters.csv")
    if not f.exists():
        print("skip fig12: run examples/03_meaning_search.py first"); return
    df = pd.read_csv(f)
    cols = {"brain": "#1D4ED8", "speech": "#7C3AED", "cooking": "#C2410C", "sport": "#15803D"}
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for t, c in cols.items():
        m = df["topic"] == t
        ax.scatter(df.loc[m, "map_x"], df.loc[m, "map_y"], s=70, color=c, label=t, edgecolor="white", zorder=3)
    # label only the outermost text of each topic, so the labels do not overlap
    cx, cy = df["map_x"].mean(), df["map_y"].mean()
    for t in cols:
        sub = df[df["topic"] == t]
        r = sub.loc[((sub["map_x"] - cx) ** 2 + (sub["map_y"] - cy) ** 2).idxmax()]
        short = " ".join(r["text"].split()[:6]) + " …"
        ax.annotate(short, (r["map_x"], r["map_y"]), xytext=(8, -12), textcoords="offset points",
                    fontsize=8.5, color=cols[t])
    ax.set_xlabel("map axis 1"); ax.set_ylabel("map axis 2")
    ax.legend(frameon=False, title="real topic"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Sentence-BERT places texts by meaning: 24 sample texts, coloured by topic\n"
                 "(k-means found the 4 groups with no mistakes)", fontsize=12)
    fig.tight_layout(); save(fig, "fig12_meaning_map.png")


if __name__ == "__main__":
    import sys
    wanted = sys.argv[1:]
    for f in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11, fig12]:
        if not wanted or f.__name__ in wanted:
            f()
