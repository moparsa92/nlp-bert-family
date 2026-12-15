# -*- coding: utf-8 -*-
"""
00 - HANDS-ON: put one sentence into BERT and look at every step and every layer.

Made for Spyder (also works in VS Code, PyCharm or Jupyter). The file is split into CELLS.
A cell starts with a line "# %%".

    Run one cell:            click inside it and press  Ctrl+Enter
    Run a cell and go next:  Shift+Enter
    Run the whole file:      F5

After each cell, open the "Variable Explorer" pane (top right in Spyder) to look at the
variables it made. Double-click an array to see its numbers.

Before the first run, in the Anaconda Prompt:
    conda activate bert
    pip install -r requirements.txt
then start Spyder from that same prompt by typing:  spyder

The full explanation of every cell is in docs/how-bert-works.md, Lesson 12.
"""

# %% CELL 1 - Settings: change these to try your own sentence or another model
from pathlib import Path

MODEL_NAME = "bert-base-uncased"    # the original BERT (12 layers). Try "distilbert-base-uncased" (6 layers)
SENTENCE = "The scientist measured brain signals with a new EEG device."
MASKED_SENTENCE = "The scientist measured brain [MASK] with a new EEG device."   # one word hidden
OUTPUT_DIR = Path("outputs")        # everything this file saves goes here
OUTPUT_DIR.mkdir(exist_ok=True)

# %% CELL 2 - Load the tokenizer and the model (downloads about 440 MB the first time)
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)        # text <-> token IDs
model = AutoModelForMaskedLM.from_pretrained(                 # BERT + the "fill the blank" head
    MODEL_NAME,
    attn_implementation="eager",   # the simple attention code, so we can read the attention weights
).to(device).eval()                # eval() = "use" mode, not "training" mode

n_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"{MODEL_NAME} loaded on {device}: {n_params:.0f} million parameters")
print("layers:", model.config.num_hidden_layers,
      "| vector size:", model.config.hidden_size,
      "| attention heads:", model.config.num_attention_heads,
      "| vocabulary:", model.config.vocab_size, "tokens")

# %% CELL 3 - Step 1: the tokenizer turns text into token IDs
import pandas as pd

enc = tokenizer(SENTENCE, return_tensors="pt").to(device)   # "pt" = give PyTorch tensors
tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])

token_table = pd.DataFrame({
    "position": range(len(tokens)),
    "token": tokens,
    "token_id": enc["input_ids"][0].tolist(),
    "attention_mask": enc["attention_mask"][0].tolist(),     # 1 = real token, 0 = padding
    "token_type_id": enc["token_type_ids"][0].tolist(),      # 0 = sentence A, 1 = sentence B
})
print(token_table.to_string(index=False))
print("\nwords:", len(SENTENCE.split()), "-> tokens:", len(tokens))

# %% CELL 4 - Step 2: the embedding layer (word + position + segment, then LayerNorm)
emb = model.bert.embeddings                     # the first layer of BERT
ids = enc["input_ids"]
positions = torch.arange(ids.shape[1], device=device).unsqueeze(0)

with torch.no_grad():                           # no training here, so no gradients needed
    word_part = emb.word_embeddings(ids)                        # what the token is
    position_part = emb.position_embeddings(positions)          # where it is (0, 1, 2, ...)
    segment_part = emb.token_type_embeddings(enc["token_type_ids"])  # sentence A or B
    summed = word_part + position_part + segment_part
    embedding_output = emb.LayerNorm(summed)                    # rescale each vector

print("each part has shape (sentences, tokens, numbers):", tuple(word_part.shape))
print("first 5 numbers of the vector for 'brain':")
i_brain = tokens.index("brain")
for name, part in [("word", word_part), ("position", position_part),
                   ("segment", segment_part), ("after LayerNorm", embedding_output)]:
    print(f"  {name:15s}", part[0, i_brain, :5].cpu().numpy().round(3))

# %% CELL 5 - Steps 3 and 4: run the whole model and keep the output of EVERY layer
with torch.no_grad():
    out = model(**enc, output_hidden_states=True, output_attentions=True)

hidden = torch.stack(out.hidden_states)[:, 0].cpu()   # (13, tokens, 768): embeddings + 12 layers
attn = torch.stack(out.attentions)[:, 0].cpu()        # (12 layers, 12 heads, tokens, tokens)
print("hidden states:", tuple(hidden.shape), " = (embedding + 12 layers, tokens, 768 numbers)")
print("attention    :", tuple(attn.shape), " = (layers, heads, from-token, to-token)")

# check: our own embedding output from cell 4 is exactly the model's layer 0
print("cell 4 matches layer 0:", torch.allclose(embedding_output[0].cpu(), hidden[0], atol=1e-5))

# %% CELL 6 - Look at one layer's output as a picture
import matplotlib.pyplot as plt

LAYER = 6
plt.figure(figsize=(10, 3.5))
plt.imshow(hidden[LAYER, :, :100].numpy(), aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
plt.yticks(range(len(tokens)), tokens)
plt.xlabel("first 100 of the 768 numbers"); plt.title(f"output of layer {LAYER}: one row per token")
plt.colorbar(); plt.tight_layout(); plt.show()

# %% CELL 7 - Attention: which words does each word look at?
LAYER, HEAD = 7, 10      # try others: (3, 10) looks at the next word, (4, 6) at the previous word
a = attn[LAYER - 1, HEAD - 1].numpy()
plt.figure(figsize=(6, 5))
plt.imshow(a, cmap="Blues", vmin=0, vmax=a.max())
plt.xticks(range(len(tokens)), tokens, rotation=90); plt.yticks(range(len(tokens)), tokens)
plt.xlabel("looks at (to)"); plt.ylabel("word (from)")
plt.title(f"attention, layer {LAYER}, head {HEAD}"); plt.colorbar(); plt.tight_layout(); plt.show()

# the strongest link for each word (ignoring [CLS], [SEP] and itself)
for i, t in enumerate(tokens):
    row = a[i].copy(); row[[0, len(tokens) - 1, i]] = 0
    print(f"{t:10s} -> {tokens[row.argmax()]:10s} ({a[i, row.argmax()]:.2f})")

# %% CELL 8 - How the same word changes meaning through the layers ("bank")
import torch.nn.functional as F

def word_vectors(sentence, word):
    """Vector of `word` at every layer (13 x 768) for one sentence."""
    e = tokenizer(sentence, return_tensors="pt").to(device)
    with torch.no_grad():
        h = model(**e, output_hidden_states=True).hidden_states
    pos = tokenizer.convert_ids_to_tokens(e["input_ids"][0]).index(word)
    return torch.stack([layer[0, pos] for layer in h]).cpu()

river = word_vectors("He sat on the bank of the river.", "bank")
river2 = word_vectors("The boat stopped near the muddy bank.", "bank")
money = word_vectors("She put her money in the bank.", "bank")

print("layer  river-vs-river  river-vs-money")
for L in range(hidden.shape[0]):
    print(f"{L:5d}  {F.cosine_similarity(river[L], river2[L], dim=0):14.2f}"
          f"  {F.cosine_similarity(river[L], money[L], dim=0):14.2f}")

# %% CELL 9 - The top head: fill in the [MASK]
enc_m = tokenizer(MASKED_SENTENCE, return_tensors="pt").to(device)
with torch.no_grad():
    logits = model(**enc_m).logits                 # (1, tokens, 30522): a score for every word
mask_pos = (enc_m["input_ids"][0] == tokenizer.mask_token_id).nonzero().item()
probs = logits[0, mask_pos].softmax(dim=-1)        # scores -> probabilities that add up to 1
top = probs.topk(5)
print(MASKED_SENTENCE)
for p, i in zip(top.values, top.indices):
    print(f"  {tokenizer.decode([i]):12s} {p:.3f}")

# %% CELL 10 - One vector for a whole sentence: [CLS] vector or the mean of all tokens
def sentence_vector(sentence, layer=-1, how="mean"):
    e = tokenizer(sentence, return_tensors="pt").to(device)
    with torch.no_grad():
        h = model(**e, output_hidden_states=True).hidden_states[layer][0]
    return (h[0] if how == "cls" else h[1:-1].mean(0)).cpu()   # mean leaves out [CLS] and [SEP]

s1 = "The scientist measured brain signals with a new EEG device."
s2 = "A researcher recorded electrical activity of the brain."
s3 = "I bought fresh bread at the market this morning."
for how in ["cls", "mean"]:
    v1, v2, v3 = (sentence_vector(s, how=how) for s in (s1, s2, s3))
    print(f"{how:4s}  similar pair: {F.cosine_similarity(v1, v2, dim=0):.2f}   "
          f"unrelated pair: {F.cosine_similarity(v1, v3, dim=0):.2f}")
# Plain BERT gives high similarity to almost everything. For real meaning search,
# use a Sentence-BERT model (script 03), which was trained for exactly this.

# %% CELL 11 - Save everything so you can use it later (or in another program, like MATLAB)
import numpy as np

np.savez(OUTPUT_DIR / "bert_layers.npz",
         tokens=np.array(tokens), hidden_states=hidden.numpy(), attentions=attn.numpy())
token_table.to_csv(OUTPUT_DIR / "tokens.csv", index=False)
print("saved:", (OUTPUT_DIR / "bert_layers.npz").resolve())
# load it again later with:  d = np.load("outputs/bert_layers.npz"); d["hidden_states"].shape

# %% CELL 12 - Your own sentences: one vector per sentence per layer, in one table
my_sentences = [
    "Write your first sentence here.",
    "And a second one here.",
    "Add as many as you like.",
]
rows = []
for s in my_sentences:
    e = tokenizer(s, return_tensors="pt").to(device)
    with torch.no_grad():
        h = model(**e, output_hidden_states=True).hidden_states
    for L, layer in enumerate(h):
        rows.append({"sentence": s, "layer": L, "n_tokens": e["input_ids"].shape[1],
                     "vector": layer[0, 1:-1].mean(0).cpu().numpy()})
my_table = pd.DataFrame(rows)
print(my_table[["sentence", "layer", "n_tokens"]].head(15))
