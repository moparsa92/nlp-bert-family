# -*- coding: utf-8 -*-
"""
03 - Meaning search and grouping for YOUR texts, with Sentence-BERT.

Sentence-BERT is a BERT model trained so that sentences with the same MEANING get
vectors that point in the same direction, even when they use different words.

What it does with a table of texts (CSV or Excel):
    1. turns every text into one vector (an "embedding")
    2. finds the texts closest in meaning to your question (semantic search)
    3. groups the texts into clusters (k-means) and names each cluster by its key words
    4. draws a 2-D map of all texts

    python examples/03_meaning_search.py
    python examples/03_meaning_search.py --file data/sample_texts.csv --column text --query "measuring brain activity"
    python examples/03_meaning_search.py --file my_abstracts.xlsx --column abstract --clusters 6

Saves in outputs/:
    embeddings.npy            one row of numbers per text (load with np.load)
    texts_with_clusters.csv   your table + cluster number + 2-D map position
    meaning_map.png           the map
Example output:
    Closest to: "measuring brain activity"
      0.52  We recorded EEG from 24 adults while they listened to short sentences.
      0.51  Brain waves were filtered between 1 and 40 Hz before the analysis.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--file", default="data/sample_texts.csv", help="a .csv or .xlsx file")
ap.add_argument("--column", default="text", help="the column that holds the text")
ap.add_argument("--query", default="measuring brain activity", help="a question or phrase to search for")
ap.add_argument("--top", type=int, default=5, help="how many search results to show")
ap.add_argument("--clusters", type=int, default=4, help="how many groups to make")
ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2",
                help="all-MiniLM-L6-v2 (fast) | all-mpnet-base-v2 (better) | "
                     "paraphrase-multilingual-MiniLM-L12-v2 (50+ languages)")
ap.add_argument("--out", default="outputs")
args = ap.parse_args()
out = Path(args.out); out.mkdir(exist_ok=True)

# 1. read your table
path = Path(args.file)
df = pd.read_excel(path) if path.suffix in (".xlsx", ".xls") else pd.read_csv(path)
texts = df[args.column].astype(str).tolist()
print(f"{len(texts)} texts from {path.name}, column '{args.column}'")

# 2. one vector per text
model = SentenceTransformer(args.model)
emb = model.encode(texts, batch_size=32, show_progress_bar=True,
                   normalize_embeddings=True)          # length 1, so dot product = cosine similarity
np.save(out / "embeddings.npy", emb)
print("embeddings:", emb.shape, "(texts x numbers)")

# 3. semantic search
q = model.encode(args.query, normalize_embeddings=True)
scores = util.cos_sim(q, emb)[0].numpy()
print(f'\nClosest to: "{args.query}"')
for i in scores.argsort()[::-1][:args.top]:
    print(f"  {scores[i]:.2f}  {texts[i]}")

# 4. clusters, named by their most typical words (TF-IDF)
km = KMeans(n_clusters=args.clusters, n_init=10, random_state=0).fit(emb)
df["cluster"] = km.labels_
tfidf = TfidfVectorizer(stop_words="english")
X = tfidf.fit_transform(texts)
words = np.array(tfidf.get_feature_names_out())
names = {}
for c in range(args.clusters):
    mean = np.asarray(X[km.labels_ == c].mean(axis=0)).ravel()
    names[c] = ", ".join(words[mean.argsort()[::-1][:3]])
    print(f"\ncluster {c} ({(km.labels_ == c).sum()} texts): {names[c]}")
    for t in np.array(texts)[km.labels_ == c][:3]:
        print("   -", t)

# if your table already has true groups (like "topic" in the sample), compare them with the clusters
if "topic" in df.columns:
    print("\nclusters (columns) vs. the real topics (rows):")
    print(pd.crosstab(df["topic"], df["cluster"]))

# 5. a 2-D map (PCA squeezes 384 numbers into 2, keeping as much spread as possible)
xy = PCA(n_components=2, random_state=0).fit_transform(emb)
df["map_x"], df["map_y"] = xy[:, 0], xy[:, 1]
fig, ax = plt.subplots(figsize=(8, 6))
for c in range(args.clusters):
    m = km.labels_ == c
    ax.scatter(xy[m, 0], xy[m, 1], s=40, label=f"{c}: {names[c]}")
for i, t in enumerate(texts):
    ax.annotate(t[:28] + "...", xy[i], fontsize=6, alpha=0.7, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("map axis 1"); ax.set_ylabel("map axis 2"); ax.set_title("texts placed by meaning")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "meaning_map.png", dpi=150)
df.to_csv(out / "texts_with_clusters.csv", index=False)
print("\nsaved:", (out / "texts_with_clusters.csv").resolve())
