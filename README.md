# Natural Language Processing (BERT family)

### From zero to your own text models: how BERT works inside, and how to use it on your own data

A beginner-friendly, hands-on course on **BERT and its family** (DistilBERT, RoBERTa, DeBERTa, ModernBERT, Sentence-BERT, SciBERT, PubMedBERT and more): what they are, how they work inside, layer by layer, and practical Python code to classify, search, group and analyse **your own texts**.

If you have never used a language model before, start here.

---

## What is NLP, and what is BERT, in one minute

- **NLP** (Natural Language Processing) means teaching a computer to read, understand and work with human language. The first step is always to turn text into numbers.
- **BERT** is a free, open-source model that *reads* text and turns every word into a vector of numbers that describes its meaning **in context**. It was published by **Google** in 2018.
- **How:** an **encoder-only Transformer**. A tokenizer cuts the text into pieces, an embedding layer turns them into vectors, and 12 layers of **self-attention** let every word look at every other word. A small **head** on top gives the answer for your task.
- **Why it matters:** it was pre-trained once on 3.3 billion words, so you can **fine-tune** it for your own task with a few thousand examples, on a normal laptop.

```
"The scientist measured brain signals with a new EEG device."
   → TOKENIZER   [CLS] the scientist measured brain signals with a new ee ##g device . [SEP]   (14 tokens)
   → EMBEDDINGS  token + position + segment                                                    (14 × 768)
   → 12 ENCODER LAYERS  (self-attention + MLP)                                                 (14 × 768)
   → HEAD        fill a blank · classify · find names · answer questions · sentence vector
```

![BERT architecture](docs/figures/fig1_overview.png)

📖 **The full course (19 lessons): how BERT works layer by layer, then a hands-on Spyder walkthrough with your own data:** [docs/how-bert-works.md](docs/how-bert-works.md)

---

## What's in this repo

| Script | What you learn | Output |
|---|---|---|
| [`00_handson_spyder.py`](examples/00_handson_spyder.py) | **start here:** follow one sentence through BERT, cell by cell: tokens, embeddings, every layer, attention, fill the blank, sentence vectors | tables, plots, `bert_layers.npz` |
| [`01_ready_made_tasks.py`](examples/01_ready_made_tasks.py) | six tasks with no training: fill the blank, sentiment, find names, answer questions, zero-shot labels, similarity | printed results |
| [`02_look_inside_bert.py`](examples/02_look_inside_bert.py) | look inside **any** BERT-family model with **any** sentence | attention maps, layer-change plot, token table |
| [`03_meaning_search.py`](examples/03_meaning_search.py) | search your texts by meaning, group them into topics, draw a map (Sentence-BERT) | `embeddings.npy`, clusters CSV, map |
| [`04_train_classifier.py`](examples/04_train_classifier.py) | **fine-tune** your own classifier, measure accuracy / F1 / confusion matrix, compare with a classic baseline | trained model, `metrics.json`, plots, predictions |
| [`05_layer_probing.py`](examples/05_layer_probing.py) | for researchers: which layer holds which information (probing with cross-validation) | layer features, scores per layer, plot |
| [`06_science_models.py`](examples/06_science_models.py) | SciBERT and PubMedBERT vs. BERT on scientific and medical text | printed comparison |
| [`07_predict_my_file.py`](examples/07_predict_my_file.py) | use your trained model on a whole CSV or Excel file | predictions CSV |

Every script starts with a comment that explains what it does, how to run it, and an example of its real output. All of them accept your own CSV or Excel file and any BERT-family model name (run any script with `--help`).

---

## Getting started (step by step)

**1. Install Python.** The easiest way is [Anaconda](https://www.anaconda.com/download). Open the **Anaconda Prompt** (Windows) or a Terminal (Mac).

**2. Make a clean environment and install the packages** (in the course folder):
```
conda create -n bert python=3.11 -y
conda activate bert
pip install -r requirements.txt spyder
```

**3. Open Spyder** (type `spyder` in the same prompt), set the working folder to this course folder, open `examples/00_handson_spyder.py` and run it cell by cell with Ctrl+Enter. The model (about 440 MB) downloads by itself the first time.

**4. Try the ready-made tasks:**
```
python examples/01_ready_made_tasks.py
```

**5. Use your own texts:**
```
python examples/03_meaning_search.py --file data/my_texts.xlsx --column text --query "your question here"
python examples/04_train_classifier.py --file data/my_labels.csv --text-col text --label-col label
```

**No GPU?** Everything works on a normal laptop CPU. Fine-tuning DistilBERT on about 10,000 short texts takes 15–20 minutes. With a GPU (or in Google Colab with a free T4 GPU), the scripts use it automatically.

---

## Real results from this course

| | |
|---|---|
| Fill the blank: *"The scientist measured brain [MASK] with a new EEG device."* | **activity** (0.74) |
| Meaning search + k-means on 24 sample texts, 4 topics | **24 / 24** grouped correctly, with no labels |
| Fine-tuned DistilBERT, 1,066 unseen film reviews | **84.2 %** accuracy, F1 0.842 (word-count baseline: 79.4 %, F1 0.790) |
| Layer probing, bert-base | layer 0: 69.5 % → best layer 10: **78.6 %** |
| *"treated with [MASK] to lower blood pressure"* | BERT: "moderate" · PubMedBERT: **"diuretics", "losartan"** |

![What the layers know](docs/figures/fig6_layers_know.png)

---

## Practical tips

- **Pick the model:** `distilbert-base-uncased` to start (fast), `roberta-base` or `microsoft/deberta-v3-base` for more accuracy, a Sentence-BERT model for search and similarity, SciBERT / PubMedBERT for science and medicine, `xlm-roberta-base` for other languages, `answerdotai/ModernBERT-base` for long documents.
- **Match tokenizer and model:** always load both with the same name.
- **512 tokens at most** (about 350–400 words) for BERT: longer texts are cut. Split them, or use ModernBERT.
- **Always compare with a simple baseline,** and keep a test set the model never sees.
- **A high score is not proof:** a model trained on film reviews called *"The new method gives much cleaner signals"* negative with 98 % confidence. Check your own data by hand.

---

## References

- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL. [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
- Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Liu, Y., et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* [arXiv:1907.11692](https://arxiv.org/abs/1907.11692)
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). *DistilBERT, a distilled version of BERT.* [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)
- He, P., Gao, J., & Chen, W. (2021). *DeBERTaV3.* [arXiv:2111.09543](https://arxiv.org/abs/2111.09543)
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT.* EMNLP. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)
- Beltagy, I., Lo, K., & Cohan, A. (2019). *SciBERT.* EMNLP. [arXiv:1903.10676](https://arxiv.org/abs/1903.10676)
- Gu, Y., et al. (2021). *Domain-Specific Language Model Pretraining for Biomedical NLP (PubMedBERT).* [arXiv:2007.15779](https://arxiv.org/abs/2007.15779)
- Warner, B., et al. (2024). *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder (ModernBERT).* [arXiv:2412.13663](https://arxiv.org/abs/2412.13663)
- Tenney, I., Das, D., & Pavlick, E. (2019). *BERT Rediscovers the Classical NLP Pipeline.* ACL. [arXiv:1905.05950](https://arxiv.org/abs/1905.05950)
- Rogers, A., Kovaleva, O., & Rumshisky, A. (2020). *A Primer in BERTology.* TACL. [arXiv:2002.12327](https://arxiv.org/abs/2002.12327)
- Pang, B., & Lee, L. (2005). *Seeing stars* (the Rotten Tomatoes review dataset). ACL.
- Hugging Face Transformers: [huggingface.co/docs/transformers](https://huggingface.co/docs/transformers)

## License

MIT, see [LICENSE](LICENSE). BERT's weights are released by Google under the Apache 2.0 license; other models have their own licenses on their Hugging Face pages.
