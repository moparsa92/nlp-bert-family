# -*- coding: utf-8 -*-
"""
01 - Ready-made tasks: six things the BERT family can do, each in a few lines.

Every task uses a model from the BERT family that someone already trained (fine-tuned)
for that job, so you need no training at all. Each model downloads once (100-700 MB)
and is then saved on your computer.

    python examples/01_ready_made_tasks.py
    python examples/01_ready_made_tasks.py --task ner --text "Marie Curie worked in Paris."

Tasks:
    fill        fill in a hidden word ([MASK])                  bert-base-uncased
    sentiment   positive or negative?                           distilbert fine-tuned on SST-2
    ner         find names of people, places, organisations      bert-base-NER
    qa          answer a question from a paragraph               distilbert fine-tuned on SQuAD
    zeroshot    sort text into YOUR labels with no training      deberta-v3 zero-shot
    similarity  how close in meaning are two sentences?          Sentence-BERT (MiniLM)

Example output (sentiment):
    POSITIVE 0.9998  | The new method gives much cleaner signals than the old one.
"""
import argparse

from transformers import pipeline

MODELS = {
    "fill": "bert-base-uncased",
    "sentiment": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    "ner": "dslim/bert-base-NER",
    "qa": "distilbert/distilbert-base-cased-distilled-squad",
    "zeroshot": "MoritzLaurer/deberta-v3-base-zeroshot-v2.0",
    "similarity": "sentence-transformers/all-MiniLM-L6-v2",
}


def fill(text=None):
    fill_mask = pipeline("fill-mask", model=MODELS["fill"])
    text = text or "The patient was given a new [MASK] for the pain."
    print(text)
    for r in fill_mask(text, top_k=5):                    # the 5 most likely words
        print(f"  {r['token_str']:12s} {r['score']:.3f}")


def sentiment(text=None):
    clf = pipeline("sentiment-analysis", model=MODELS["sentiment"])
    texts = [text] if text else [
        "The new method gives much cleaner signals than the old one.",
        "The software crashed twice and lost all my recordings.",
        "The results were not as bad as we expected.",
    ]
    for t, r in zip(texts, clf(texts)):                    # a list in, a list out
        print(f"{r['label']:8s} {r['score']:.4f}  | {t}")


def ner(text=None):
    find = pipeline("ner", model=MODELS["ner"], aggregation_strategy="simple")  # joins word pieces
    text = text or "Marie Curie worked at the University of Paris with Pierre Curie in France."
    print(text)
    for r in find(text):
        print(f"  {r['entity_group']:4s} {r['word']:25s} {r['score']:.3f}  (characters {r['start']}-{r['end']})")


def qa(text=None):
    # BERT answers by pointing at the START and the END of the answer inside the paragraph.
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS["qa"])
    model = AutoModelForQuestionAnswering.from_pretrained(MODELS["qa"]).eval()
    context = text or ("Electroencephalography (EEG) records the electrical activity of the brain "
                       "using small electrodes placed on the scalp. It was first recorded in humans "
                       "by Hans Berger in 1924.")
    for q in ["Who first recorded EEG in humans?", "Where are the electrodes placed?", "When was it first recorded?"]:
        enc = tok(q, context, return_tensors="pt", truncation=True)   # [CLS] question [SEP] paragraph [SEP]
        with torch.no_grad():
            out = model(**enc)
        start = out.start_logits[0].argmax().item()            # most likely first token of the answer
        end = out.end_logits[0][start:].argmax().item() + start  # most likely last token (not before start)
        score = (out.start_logits[0].softmax(-1)[start] * out.end_logits[0].softmax(-1)[end]).item()
        answer = tok.decode(enc["input_ids"][0, start:end + 1])
        print(f"Q: {q}\nA: {answer}   (score {score:.2f}, tokens {start}-{end})\n")


def zeroshot(text=None):
    clf = pipeline("zero-shot-classification", model=MODELS["zeroshot"])
    text = text or "We recorded EEG from 30 adults while they listened to their own altered voice."
    labels = ["neuroscience", "sports", "cooking", "finance"]   # any labels you like
    r = clf(text, candidate_labels=labels)
    print(text)
    for lab, s in zip(r["labels"], r["scores"]):
        print(f"  {lab:14s} {s:.3f}")


def similarity(text=None):
    from sentence_transformers import SentenceTransformer, util
    model = SentenceTransformer(MODELS["similarity"])
    a = text or "A researcher recorded the electrical activity of the brain."
    others = ["The scientist measured brain signals with a new EEG device.",
              "Brain waves were captured using scalp electrodes.",
              "I bought fresh bread at the market this morning."]
    va, vo = model.encode(a), model.encode(others)          # 384 numbers per sentence
    print(a)
    for s, sim in zip(others, util.cos_sim(va, vo)[0]):
        print(f"  {sim:.2f}  {s}")


TASKS = {"fill": fill, "sentiment": sentiment, "ner": ner, "qa": qa,
         "zeroshot": zeroshot, "similarity": similarity}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(TASKS) + ["all"], default="all")
    ap.add_argument("--text", help="your own text (for 'fill' it must contain [MASK]; for 'qa' it is the paragraph)")
    args = ap.parse_args()
    for name in (TASKS if args.task == "all" else [args.task]):
        print(f"\n===== {name} ({MODELS[name]}) =====")
        TASKS[name](args.text)
