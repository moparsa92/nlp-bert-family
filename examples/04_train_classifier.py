# -*- coding: utf-8 -*-
"""
04 - Train (fine-tune) your own BERT classifier, measure it, and compare it with a classic method.

Fine-tuning = take a pre-trained BERT-family model, put a small new layer on top that
outputs one score per label, and train everything for a short time on labelled examples.

By default it uses the Rotten Tomatoes movie-review dataset (about 10,000 short reviews,
labelled positive / negative). It downloads by itself. Use --file for your own data.

    python examples/04_train_classifier.py                          # about 10-20 min on a laptop CPU
    python examples/04_train_classifier.py --max-train 2000         # a quick test (a few minutes)
    python examples/04_train_classifier.py --file my_data.csv --text-col text --label-col label
    python examples/04_train_classifier.py --model bert-base-uncased --epochs 3   # bigger, slower, better

Your own file needs two columns: the text and its label (any words or numbers, e.g.
"relevant" / "not relevant", or 3 or more classes). It is split 80 % train / 20 % test.

Saves in outputs/classifier/:
    model/                     the trained model + tokenizer (load it with script 07)
    metrics.json               accuracy, F1, precision, recall for BERT and the baseline
    confusion_matrix.png       which labels get mixed up
    training_curve.png         loss during training
    test_predictions.csv       every test text with its true label, prediction and probability
"""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", default="distilbert-base-uncased", help="any BERT-family model name")
ap.add_argument("--file", help="your own .csv / .xlsx file (default: Rotten Tomatoes reviews)")
ap.add_argument("--text-col", default="text")
ap.add_argument("--label-col", default="label")
ap.add_argument("--max-train", type=int, default=0, help="use only this many training texts (0 = all)")
ap.add_argument("--epochs", type=int, default=2, help="how many times to go through the training data")
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--lr", type=float, default=3e-5, help="learning rate: how big each training step is")
ap.add_argument("--max-length", type=int, default=128, help="longer texts are cut to this many tokens")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="outputs/classifier")
args = ap.parse_args()

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)   # same result every run
device = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------------------------------------------------ 1. data
if args.file:
    path = Path(args.file)
    df = pd.read_excel(path) if path.suffix in (".xlsx", ".xls") else pd.read_csv(path)
    df = df[[args.text_col, args.label_col]].dropna().rename(columns={args.text_col: "text", args.label_col: "label_name"})
    label_names = sorted(df["label_name"].astype(str).unique())
    df["label"] = df["label_name"].astype(str).map({n: i for i, n in enumerate(label_names)})
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=args.seed)
else:
    from datasets import load_dataset
    ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
    train_df = pd.concat([ds["train"].to_pandas(), ds["validation"].to_pandas()])
    test_df = ds["test"].to_pandas()
    label_names = ["negative", "positive"]
if args.max_train:
    train_df = train_df.sample(n=min(args.max_train, len(train_df)), random_state=args.seed)
print(f"train: {len(train_df)} texts   test: {len(test_df)} texts   labels: {label_names}")
print("labels in train:", train_df["label"].value_counts().sort_index().tolist())

# ------------------------------------------------------------------ 2. classic baseline: TF-IDF + logistic regression
# Counts important words; knows nothing about word order or meaning. Fast, and a fair yardstick.
t0 = time.time()
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
Xtr, Xte = tfidf.fit_transform(train_df["text"]), tfidf.transform(test_df["text"])
base = LogisticRegression(max_iter=2000, C=4).fit(Xtr, train_df["label"])
base_pred = base.predict(Xte)
print(f"\nbaseline (TF-IDF + logistic regression) trained in {time.time() - t0:.1f} s")

# ------------------------------------------------------------------ 3. BERT: tokenizer, model with a new head
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(
    args.model, num_labels=len(label_names),
    id2label=dict(enumerate(label_names)), label2id={n: i for i, n in enumerate(label_names)},
).to(device)
# The warning "Some weights ... are newly initialized" is expected: that is the new head we will train.


def batches(frame, shuffle):
    """Cut the table into small groups (batches) of tokenized texts."""
    idx = np.random.permutation(len(frame)) if shuffle else np.arange(len(frame))
    for s in range(0, len(frame), args.batch_size):
        part = frame.iloc[idx[s:s + args.batch_size]]
        enc = tok(part["text"].tolist(), padding=True, truncation=True,
                  max_length=args.max_length, return_tensors="pt").to(device)
        yield enc, torch.tensor(part["label"].values, device=device)


# ------------------------------------------------------------------ 4. training loop
steps = args.epochs * int(np.ceil(len(train_df) / args.batch_size))
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=int(0.1 * steps), num_training_steps=steps)
losses, step, t0 = [], 0, time.time()
model.train()                                        # "training" mode (turns on dropout)
for epoch in range(args.epochs):
    for enc, y in batches(train_df, shuffle=True):
        loss = model(**enc, labels=y).loss          # how wrong the model is on this batch
        loss.backward()                              # work out how to change every weight
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()    # change the weights a little
        losses.append(loss.item()); step += 1
        if step % 50 == 0 or step == steps:
            print(f"epoch {epoch + 1}  step {step}/{steps}  loss {np.mean(losses[-50:]):.3f}  "
                  f"({time.time() - t0:.0f} s)")

# ------------------------------------------------------------------ 5. test: predict texts the model never saw
model.eval()
probs = []
with torch.no_grad():
    for enc, _ in batches(test_df, shuffle=False):
        probs.append(model(**enc).logits.softmax(-1).cpu().numpy())
probs = np.concatenate(probs)
bert_pred = probs.argmax(1)
y = test_df["label"].values


def scores(pred):
    avg = "binary" if len(label_names) == 2 else "macro"
    return {"accuracy": round(accuracy_score(y, pred), 4),
            "f1": round(f1_score(y, pred, average=avg), 4),
            "precision": round(precision_score(y, pred, average=avg), 4),
            "recall": round(recall_score(y, pred, average=avg), 4)}


metrics = {"bert": scores(bert_pred), "baseline_tfidf": scores(base_pred),
           "model": args.model, "train_size": len(train_df), "test_size": len(test_df),
           "epochs": args.epochs, "train_seconds": round(time.time() - t0)}
print("\n            accuracy    F1   precision  recall")
for k in ["baseline_tfidf", "bert"]:
    m = metrics[k]
    print(f"{k:14s} {m['accuracy']:.3f}  {m['f1']:.3f}    {m['precision']:.3f}   {m['recall']:.3f}")
print("\n" + classification_report(y, bert_pred, target_names=label_names, digits=3))

# ------------------------------------------------------------------ 6. save everything
model.save_pretrained(out / "model"); tok.save_pretrained(out / "model")
(out / "metrics.json").write_text(json.dumps(metrics, indent=2))
res = test_df[["text", "label"]].copy()
res["true"] = [label_names[i] for i in y]
res["predicted"] = [label_names[i] for i in bert_pred]
res["probability"] = probs.max(1).round(3)
res["baseline_predicted"] = [label_names[i] for i in base_pred]
res.drop(columns="label").to_csv(out / "test_predictions.csv", index=False)

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_predictions(y, bert_pred, display_labels=label_names, cmap="Blues", ax=ax, colorbar=False)
ax.set_title("BERT on the test set"); fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=150)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(losses, alpha=0.3, label="each batch")
ax.plot(pd.Series(losses).rolling(25, min_periods=1).mean(), label="average of 25")
ax.set_xlabel("training step"); ax.set_ylabel("loss (lower = better)"); ax.legend()
fig.tight_layout(); fig.savefig(out / "training_curve.png", dpi=150)
print("saved model and results in", out.resolve())
