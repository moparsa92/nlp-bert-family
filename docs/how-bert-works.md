# Natural Language Processing (BERT family): from zero to your own text models

**Who this is for:** anyone who wants to understand and use BERT and its family, even with no background in machine learning or language. You need a computer and some patience. Basic Python helps, but everything you type is shown and explained.

**How it works:** Part 1 explains *how BERT works*, one idea at a time, as one continuous story that follows a single real sentence through the whole model. Part 2 is *hands-on*: you install everything, open Spyder, and run the code cell by cell. It says exactly what to click, what to type, what each line does, and what you should see. Then it shows you how to use the model on **your own data**: search, group, classify, train, and read the layers for research.

**Everything is real.** Every number, output and figure in this course comes from running the real models on the same example sentence, *"The scientist measured brain signals with a new EEG device."* You can reproduce all of it with the scripts in `examples/` and `docs/make_figures.py`.

---

## Contents

**Part 1: Understanding BERT**
- [Lesson 1. What is NLP, and what problem does BERT solve?](#lesson-1-what-is-nlp-and-what-problem-does-bert-solve)
- [Lesson 2. Seven ideas you need first](#lesson-2-seven-ideas-you-need-first)
- [Lesson 3. The BERT family](#lesson-3-the-bert-family)
- [Lesson 4. The journey of one sentence through BERT](#lesson-4-the-journey-of-one-sentence-through-bert)
- [Lesson 5. Step 1: the tokenizer](#lesson-5-step-1-the-tokenizer)
- [Lesson 6. Step 2: the embedding layer](#lesson-6-step-2-the-embedding-layer)
- [Lesson 7. Step 3: inside one encoder layer](#lesson-7-step-3-inside-one-encoder-layer)
- [Lesson 8. Step 4: what the output of each layer contains](#lesson-8-step-4-what-the-output-of-each-layer-contains)
- [Lesson 9. Step 5: the heads on top](#lesson-9-step-5-the-heads-on-top)
- [Lesson 10. How BERT learned: pre-training and fine-tuning](#lesson-10-how-bert-learned-pre-training-and-fine-tuning)

**Part 2: Using BERT, hands-on**
- [Lesson 11. Set up your computer](#lesson-11-set-up-your-computer)
- [Lesson 12. Run the course notebook, cell by cell](#lesson-12-run-the-course-notebook-cell-by-cell)
- [Lesson 13. Ready-made tasks in a few lines](#lesson-13-ready-made-tasks-in-a-few-lines)
- [Lesson 14. Your own data: files in, results out](#lesson-14-your-own-data-files-in-results-out)
- [Lesson 15. Meaning search and grouping with Sentence-BERT](#lesson-15-meaning-search-and-grouping-with-sentence-bert)
- [Lesson 16. Train your own classifier and measure it](#lesson-16-train-your-own-classifier-and-measure-it)
- [Lesson 17. For researchers: layers, science models, and good practice](#lesson-17-for-researchers-layers-science-models-and-good-practice)
- [Lesson 18. Saving, sharing and running bigger jobs](#lesson-18-saving-sharing-and-running-bigger-jobs)
- [Lesson 19. Problems and fixes, and a glossary](#lesson-19-problems-and-fixes-and-a-glossary)

---

# Part 1: Understanding BERT

## Lesson 1. What is NLP, and what problem does BERT solve?

**NLP** (*Natural Language Processing*) means teaching a computer to work with human language: to read it, understand it, and sometimes write it. You use NLP every day: the spam filter in your email, the translation app, the search box that understands what you *meant*, the star rating that a website guesses from a review, and chat assistants.

Language is hard for a computer for three reasons:

1. **The computer only understands numbers.** Before anything else, text must become numbers.
2. **Words change meaning with context.** "Bank" in *"the bank of the river"* is not "bank" in *"money in the bank"*. A good model must look at the words around each word.
3. **The same meaning can be written in many ways.** *"The scientist measured brain signals"* and *"A researcher recorded electrical activity of the brain"* share almost no words, but they mean nearly the same thing.

NLP has gone through four stages. **Rules** written by hand (1950s–1980s). **Statistics** that counted words (1990s–2000s, for example "TF-IDF", which you will use as a baseline in Lesson 16). **Neural networks** that learned one vector per word (word2vec, 2013). And since 2017, the **Transformer**, a network design that looks at all words at once and decides which words matter for which.

**BERT** is one of the most important Transformer models. Its name means *Bidirectional Encoder Representations from Transformers*. It was published by **Google** in **October 2018** (Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*). Three ideas made it special:

- **Bidirectional:** it reads the whole sentence at once, so each word is understood using the words on its left **and** on its right.
- **Pre-trained once, used for many jobs:** Google trained it on 3.3 billion words to guess hidden words. That gave it a general knowledge of English. Anyone can then **fine-tune** it, with a small amount of labelled data, for their own job.
- **Free and open:** the code and trained weights are public (Apache 2.0 license).

BERT is an **encoder**: it *reads and understands* text and gives back numbers that describe it. It does not *write* long text. Models that write, like the GPT family behind ChatGPT, are **decoders**. For reading jobs such as classifying, searching, finding names, or measuring meaning, BERT-family models are still the most used tools, because they are small, fast, cheap, and very accurate after fine-tuning.

**What BERT can do for you** (each one is in this course):
1. **Classify texts**: positive or negative, relevant or not, topic A, B or C. *(Lessons 13, 16)*
2. **Find names** of people, places, organisations, drugs, genes in text. *(Lesson 13)*
3. **Answer questions** by pointing at the answer inside a paragraph. *(Lesson 13)*
4. **Measure meaning**: how similar two texts are, find texts by meaning, group texts into topics. *(Lesson 15)*
5. **Give numbers that describe text**, layer by layer, for research and analysis. *(Lessons 8, 17)*

---

## Lesson 2. Seven ideas you need first

Here are seven short ideas that everything else builds on.

### Idea 1: Text must become numbers

A neural network only does arithmetic. So the first job is always to turn text into numbers. BERT does this by cutting the text into pieces called **tokens** and giving each token an ID number from a fixed list (the **vocabulary**). In BERT, *"brain"* is token **4167**.

### Idea 2: Tokens are words or pieces of words

BERT's vocabulary has **30,522** tokens. Common words are one token ("brain", "scientist"). Rare words are cut into known pieces: *"EEG"* becomes **"ee" + "##g"**. The `##` means "this piece is glued to the piece before it". This way, BERT can read *any* word, even one it never saw, without needing millions of tokens.

### Idea 3: A neural network is a chain of layers with learned numbers

A **neural network** takes numbers in, transforms them step by step, and puts numbers out. Each step is a **layer**. Each layer does simple math (mostly multiplications and additions) with numbers it learned during training. These learned numbers are called **parameters** or **weights**. BERT-base has about **110 million** of them.

### Idea 4: Information travels as vectors

Inside BERT, every token is represented by a **vector**: a list of **768** numbers. Think of it as a very detailed description, a bit like describing a colour with three numbers (red, green, blue), except with 768 "ingredients" that the model invented for itself. Tokens with similar meaning get similar vectors. We measure "how similar" with **cosine similarity**: 1 means the same direction, 0 means unrelated, and negative means opposite.

### Idea 5: Context changes the vector

In older methods, a word always had the same vector. In BERT, the vector of a word **depends on the sentence**. "Bank" near "river" and "bank" near "money" start the same, but after a few layers they become very different (you will see this with real numbers in Lesson 8). This is why BERT's vectors are called **contextual**.

### Idea 6: Attention lets words look at each other

**Attention** is the key part of a Transformer. For every word, the model computes how much it should "look at" each other word, and then mixes in information from those words. In *"The scientist measured brain signals"*, the word "signals" learns to look at "measured" (what was done to the signals). These "how much" numbers are called **attention weights**, and you can draw them as a picture (Lesson 7).

### Idea 7: Scores become probabilities with softmax

When BERT has to choose (which word fits the blank? positive or negative?), it first gives a **score** to each option. A function called **softmax** turns scores into **probabilities**: numbers between 0 and 1 that add up to 1.

| option | score | e^score | probability = e^score ÷ total |
|---|---|---|---|
| positive | 2.0 | 7.39 | 7.39 ÷ 8.39 = **0.88** |
| negative | 0.0 | 1.00 | 1.00 ÷ 8.39 = **0.12** |
| | | total 8.39 | sum = 1.00 |

Softmax is also used inside attention, to turn "how well do these two words match" scores into weights that add up to 1.

---

## Lesson 3. The BERT family

After 2018, many teams built improved versions of BERT. They all have the **same basic design** (an encoder-only Transformer, as in Lesson 4), but differ in **size**, **training data**, or **training method**. Knowing the family helps you pick the right model for your job.

![The BERT family](figures/fig8_family.png)

| Model | Year, by | Parameters | What is different | Use it when |
|---|---|---|---|---|
| **BERT** base / large | 2018, Google | 110 M / 340 M | the original; 12 or 24 layers | learning, and as a standard to compare with |
| **RoBERTa** | 2019, Facebook AI | 125 M / 355 M | same design, trained longer on 10× more text, no "next sentence" task | you want better accuracy than BERT for English |
| **DistilBERT** | 2019, Hugging Face | 66 M | a smaller "student" that copies BERT: 6 layers, 60 % faster, keeps about 97 % of the quality | you need speed, or have no GPU |
| **ALBERT** | 2019, Google | 12 M (base) | shares weights between layers, so it is tiny on disk | memory is very limited |
| **ELECTRA** | 2020, Google & Stanford | 14 M – 335 M | learns by spotting *replaced* words, which is more efficient | you want good accuracy from a small model |
| **DeBERTa-v3** | 2021, Microsoft | 184 M (base) | treats word content and position separately; very strong | you want top accuracy on classification |
| **Sentence-BERT** (e.g. *all-MiniLM-L6-v2*, 22 M) | 2019, UKP Darmstadt | 22 M – 110 M | trained so that similar *sentences* get similar vectors | search, similarity, clustering (Lesson 15) |
| **BioBERT**, **SciBERT**, **PubMedBERT** | 2019–2020, Korea Univ., AllenAI, Microsoft | 110 M | trained on medical or scientific papers; SciBERT and PubMedBERT also have their own vocabulary | scientific or medical text (Lesson 17) |
| **mBERT**, **XLM-RoBERTa** | 2018–2019, Google, Facebook AI | 178 M, 270 M | trained on about 100 languages at once | non-English text, or many languages (there are also single-language models, e.g. ParsBERT for Persian) |
| **ModernBERT** | Dec 2024, Answer.AI & LightOn | 149 M / 395 M | a modern rebuild: reads up to 8,192 tokens (BERT: 512), faster, trained on 2 trillion tokens including code | long documents, newest default for English |
| **NeoBERT**, **mmBERT** | 2025 | 250 M, multilingual | further modern rebuilds (NeoBERT for English, mmBERT for 1,800+ languages) | you want the newest models |

**How to choose, in one sentence each:**
- **Just learning?** `bert-base-uncased` (this course's main model).
- **Classifying English text on a normal computer?** start with `distilbert-base-uncased`, then try `roberta-base` or `microsoft/deberta-v3-base` if you need more accuracy.
- **Search, similarity, grouping?** a Sentence-BERT model: `sentence-transformers/all-MiniLM-L6-v2` (fast) or `all-mpnet-base-v2` (better).
- **Science or medicine?** `allenai/scibert_scivocab_uncased` or `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` (PubMedBERT).
- **Long documents?** `answerdotai/ModernBERT-base`.
- **Other languages?** `xlm-roberta-base`, or a model trained for your language.

The great news: **all of them are used with the same code**. In every script you only change the model name. That's because the Hugging Face `transformers` library gives them all the same interface (`AutoTokenizer`, `AutoModel`).

"**uncased**" means the model lower-cases everything first ("EEG" and "eeg" are the same). "**cased**" models keep capitals, which helps for names (Lesson 13 uses a cased model to find names).

---

## Lesson 4. The journey of one sentence through BERT

Now let's follow our example sentence through the whole model. The figure below is the map for the rest of Part 1. Every later lesson zooms into one part of it.

![BERT architecture](figures/fig1_overview.png)

BERT is an **encoder-only Transformer**. "Transformer" is the type of network (the same family as Whisper and ChatGPT). "Encoder-only" means it has just one job: to *read* the text and describe it. There's no writer half.

Here is the whole journey in six steps. Each has its own lesson.

1. **Text (green).** *"The scientist measured brain signals with a new EEG device."*: 10 words.
2. **Tokenizer (teal).** The text is lower-cased, cut into **14 tokens** (including `[CLS]` at the start, `[SEP]` at the end, and "EEG" cut into "ee" + "##g"), and each token is replaced by its ID. *(Lesson 5)*
3. **Embedding layer (cyan).** Each ID becomes a vector of 768 numbers. Information about the **position** of the token is added. Now we have a table of **14 × 768** numbers. *(Lesson 6)*
4. **Encoder layers (blue, × 12).** Twelve layers with the same design, each with its own learned weights. In each layer, every token **looks at every other token** (self-attention) and then **thinks about what it found** (the MLP). The table stays 14 × 768, but the numbers get richer at every layer. *(Lessons 7 and 8)*
5. **Output (purple).** 14 vectors of 768 numbers: one **contextual vector** per token. This is the main product of BERT.
6. **Head (orange).** A small extra layer turns those vectors into the answer for one specific job: fill a blank, classify, find names, answer a question, or give a sentence vector. *(Lesson 9)*

For our sentence with "signals" hidden (`[MASK]`), the fill-in-the-blank head answers:

```
The scientist measured brain [MASK] with a new EEG device.
  activity     0.744
  function     0.027
  waves        0.016
```

BERT never saw "signals", but from the words on **both sides** ("measured brain ... with a new EEG device") it guesses "activity" with 74 % probability. That is the "bidirectional" idea at work.

**How BERT differs from Whisper** (if you did the Whisper course): Whisper has an encoder (*listens*) **and** a decoder (*writes* text, one token at a time). BERT is only the encoder part, for text instead of sound. There's no writing loop: one pass through the 12 layers gives all the answers at once, which is why BERT is fast.

---

## Lesson 5. Step 1: the tokenizer

The **tokenizer** turns text into the numbers BERT needs. In code it's a single line (`tokenizer(text)`), but knowing the steps will help you understand errors, limits and options. The figure shows the real steps for our sentence.

![The tokenizer](figures/fig2_tokenizer.png)

**Row a: your text.** Any string of characters.

**Row b: clean and split.** The *uncased* tokenizer lower-cases everything ("EEG" → "eeg"), removes accents, and splits on spaces and punctuation. The full stop becomes its own piece.

**Row c: WordPiece.** Each piece is looked up in the vocabulary of 30,522 tokens. If it's there, it stays whole. If not, it's cut into the **longest known pieces**, from left to right. "eeg" is not in BERT's vocabulary, so it becomes `ee` + `##g`. This is called **WordPiece** tokenization. (RoBERTa and ModernBERT use a similar method called *BPE*; the idea is the same.) Science words are often cut into many pieces: "electroencephalography" becomes 5 pieces in BERT but only 2 in SciBERT (Lesson 17).

**Row d: special tokens.** BERT adds:
- `[CLS]` ("classification") at the start. Its output vector is often used as a summary of the whole text (Lesson 9).
- `[SEP]` ("separator") at the end, and between two texts when you give a pair.

Other special tokens: `[PAD]` (filler, see row f), `[MASK]` (a hidden word to guess), `[UNK]` (unknown; rare, thanks to WordPiece).

**Row e: IDs.** Each token is replaced by its row number in the vocabulary: `[CLS]` = 101, "the" = 1996, "brain" = 4167, `[SEP]` = 102. These **input IDs** are what the model really receives.

**Row f: many texts at once.** To be fast, models process several texts together in a **batch**. But a batch must be a neat rectangle, so shorter texts are filled with `[PAD]` tokens. The tokenizer also gives two extra lists:
- **`attention_mask`**: 1 for real tokens, 0 for padding. The model ignores tokens with 0.
- **`token_type_ids`**: 0 for the first text, 1 for the second text, when you give a pair (for example a question and a paragraph).

**The 512-token limit.** BERT can read at most **512 tokens** at once (ModernBERT: 8,192). Longer texts must be **cut** (`truncation=True`) or split into pieces. A rough guide: 512 tokens is about 350–400 English words.

**The tokenizer must match the model.** Always load both with the **same** name. A BERT tokenizer with a RoBERTa model gives nonsense, because the ID numbers mean different things.

---

## Lesson 6. Step 2: the embedding layer

The token IDs are just row numbers. The **embedding layer** turns each one into a vector of 768 numbers that the network can work with.

![The embedding layer](figures/fig3_embeddings.png)

**Panel a: three lookup tables, added together.** The embedding layer contains three tables of learned numbers:

| table | size | what it adds | example |
|---|---|---|---|
| **token** embeddings | 30,522 × 768 | *what* the token is | row 4167 is the vector for "brain" |
| **position** embeddings | 512 × 768 | *where* the token is (1st, 2nd, …) | row 4 means "5th token" |
| **segment** embeddings | 2 × 768 | *which text* it belongs to (A or B) | row 0 = first text |

For each token, BERT takes its three rows, **adds** them (number by number), and then applies **LayerNorm**, which rescales each vector so its numbers have an average of 0 and a spread of 1 (then multiplies by learned scale values). In our sentence, the first 5 numbers for "brain" are:

```
  word            [-0.017  0.006 -0.023 -0.003  0.026]
  position        [-0.006 -0.01  -0.007 -0.003 -0.015]
  segment         [0.    0.011 0.004 0.002 0.001]
  after LayerNorm [-0.09   0.392 -0.106  0.308  0.43 ]
```

**Why position?** Attention (next lesson) treats the tokens as a *set*: without position information, "dog bites man" and "man bites dog" would look the same. Adding a position vector tells the model the order.

**Panel b** shows that BERT *learned* sensible positions: the cosine similarity between position vectors is high on the diagonal and for neighbours, and low for distant positions. Nobody told it to do this.

**Panel c** is the real output of the embedding layer for our sentence: 14 rows (tokens) × 768 numbers (we show the first 64). This table is called **layer 0** or the **embedding output**. At this point, each row depends **only on the token and its position**, not yet on the other words. That's why "bank" has the same vector in every sentence at layer 0.

---

## Lesson 7. Step 3: inside one encoder layer

Now the main part: twelve **encoder layers** in a row. All twelve have the same design (but their own weights). Each one takes the 14 × 768 table and gives back a new 14 × 768 table.

![Inside one encoder layer](figures/fig4_encoder_layer.png)

**Left: one layer has two main parts and two helpers.**

**Main part 1: multi-head self-attention ("look around").** Every token gathers information from the other tokens (explained below).

**Helper: the residual connection (⊕) and LayerNorm.** The input of the attention part is **added back** to its output (the grey line). So each layer only needs to learn a *change*, and old information is never lost. Then LayerNorm rescales the vectors. In BERT this order is called "Add & Norm".

**Main part 2: the MLP ("think about it").** A small two-step network applied to **each token on its own**: it expands the 768 numbers to 3,072, applies a smooth function called **GELU** (it lets positive values pass and squashes negative ones), and shrinks back to 768. About two-thirds of BERT's weights are in these MLPs. Research suggests that much of the model's *knowledge* (facts, word meanings) is stored here. It's again followed by Add & Norm.

**Right: how self-attention works, for one head.** For each token, three new vectors are made by multiplying with three learned weight tables:

- **Query (Q)**: *"what am I looking for?"*
- **Key (K)**: *"what do I contain?"*
- **Value (V)**: *"what will I pass on if someone looks at me?"*

Then:
1. **Scores.** The query of each token is compared with the key of every token (a dot product), and divided by √64 = 8 to keep the numbers in a good range. This gives a 14 × 14 table of scores.
2. **Weights.** Softmax turns each row into weights that add up to 1. This is the **attention map**.
3. **Mix.** Each token's new vector is the weighted average of all the **values**. If "signals" gives weight 0.79 to "measured", most of its new information comes from "measured".

**Multi-head** means this happens **12 times in parallel**, each "head" with its own small Q, K, V of 64 numbers (12 × 64 = 768). Each head can learn a different kind of relationship. The 12 results are joined and passed through one more learned table.

Here are four real heads for our sentence (each row is a token, each column is the token it looks at; dark = strong):

![Real attention heads](figures/fig5_attention_heads.png)

- **Layer 3, head 10** looks at the **next** token, almost 100 %.
- **Layer 4, head 6** looks at the **previous** token.
- **Layer 7, head 10** links words with the word they depend on: "brain" and "signals" look at **"measured"** (their verb, 0.79 for "signals"), and "a", "new", "ee", "device" look at **"with"**. Nobody taught it grammar: it learned this from guessing hidden words.
- **Layer 9, head 3** sends almost all attention to `[SEP]`. Researchers think this is a "no-op": when a head has nothing useful to do, it "parks" its attention on `[SEP]`.

You'll draw these maps yourself in Lesson 12, cell 7, and with script 02 for any sentence and any head.

**A warning for researchers:** attention maps are fascinating, but they're **not a full explanation** of why the model decides something. The values, the MLP and the residual path matter too. Use them as hints, not proof.

---

## Lesson 8. Step 4: what the output of each layer contains

Each of the 13 outputs (the embedding layer + 12 encoder layers) is a 14 × 768 table. In code they are called **hidden states**. They all have the same shape, but they contain different information. This is useful: you can choose which layer to use for your job.

![What the layers know](figures/fig6_layers_know.png)

**Panel a: meaning appears with depth.** We took the vector of "bank" in three sentences: *"He sat on the bank of the river"*, *"The boat stopped near the muddy bank"* and *"She put her money in the bank"*. At **layer 0**, all three are almost the same (0.95): the model only knows the word. From layer 1 on, the two *river* banks stay similar (about 0.8), while the *money* bank moves away (down to 0.42 at layer 9). The model has separated the two meanings using the context.

**Panel b: the answer forms in the upper layers.** We applied the fill-the-blank head (which was trained for layer 12) to every layer's output, for *"The scientist measured brain [MASK] ..."*. Layers 0–6 give nonsense ("back", "cut", ","). From layer 7, "activity" appears, and it becomes clear (0.74) only at layer 12.

**Panel c: where is the information easiest to read?** We trained a very simple classifier (a *probe*, Lesson 17) to tell positive from negative film reviews, using only one layer at a time. The probe works much better on the middle-to-upper layers than on layer 0. (This panel is made by script 05.)

**What research has found** about BERT's layers (e.g. Tenney et al., 2019; Rogers et al., 2020, *A Primer in BERTology*):

| layers | contain mostly | good for |
|---|---|---|
| 0 (embeddings) | the word itself and its position | word identity; a baseline to compare with |
| 1–4 (lower) | surface form, word order, parts of speech | spelling, word type, local patterns |
| 5–8 (middle) | **grammar**: which word depends on which | syntax, often the best general features |
| 9–12 (upper) | **meaning in context**, and what the training task needs | meaning, topic, sentiment |

**Practical rules:**
- For **features** (using BERT's vectors in your own analysis or classifier), the **average of the last 4 layers** or a **middle-upper layer** often works best. Test several (script 05 does this for you).
- For **fine-tuning** (Lesson 16), you don't choose: the head uses layer 12, and training adjusts all layers.
- For **sentence similarity**, plain BERT vectors are poor (Lesson 12, cell 10). Use Sentence-BERT.

---

## Lesson 9. Step 5: the heads on top

The 12 layers are the **shared body**. On top, a small **head** turns the output vectors into the answer for one job. A model uses one head at a time. Changing the job means changing the head (and fine-tuning).

![The heads](figures/fig7_heads.png)

| Head | Uses | Gives | Hugging Face class |
|---|---|---|---|
| **Fill the blank** (masked language model) | the vector at `[MASK]` | a probability for each of the 30,522 tokens | `AutoModelForMaskedLM` |
| **Classify the text** (sequence classification) | the `[CLS]` vector | one probability per label (e.g. positive / negative) | `AutoModelForSequenceClassification` |
| **Label every token** (token classification, NER) | every token's vector | a label per token (person, place, organisation, other) | `AutoModelForTokenClassification` |
| **Answer a question** (extractive QA) | every token of the paragraph | two scores per token: "answer starts here" and "answer ends here" | `AutoModelForQuestionAnswering` |
| **Sentence vector** (pooling) | all tokens, averaged | one vector for the whole text | `AutoModel` + mean, or `SentenceTransformer` |

Each head is tiny compared with the body: the classification head of BERT-base is a 768 × 768 layer plus a 768 × 2 layer, about 0.6 million weights out of 110 million.

**`AutoModel` gives the body without a head.** It returns the hidden states (Lesson 8). Use it when you want the vectors themselves.

---

## Lesson 10. How BERT learned: pre-training and fine-tuning

![Pre-training and fine-tuning](figures/fig9_pretrain_finetune.png)

**1. Pre-training (done once, by Google).** BERT started with random weights and read **3.3 billion words** (BooksCorpus, 800 million words, and English Wikipedia, 2.5 billion words). It needs **no labels**, because the task is made from the text itself:

- **Masked language model (MLM):** choose 15 % of the tokens at random and hide them. (Of those: 80 % become `[MASK]`, 10 % a random token, 10 % stay the same, so the model can't just look for `[MASK]`.) The model must guess the original tokens, using the context on **both sides**.
- **Next sentence prediction (NSP):** given two sentences, guess whether B really followed A. (Later work, like RoBERTa, showed this task was not very helpful and dropped it.)

By guessing billions of hidden words, the model has to learn grammar, word meanings, and a lot of facts about the world. Pre-training BERT-base took 4 days on 16 Google TPU chips. You never need to do this yourself.

**2. Fine-tuning (done by you).** You take the pre-trained BERT, add a new small head (with random weights), and train **everything** for a short time on your labelled examples, with a small *learning rate* so the existing knowledge is only nudged, not destroyed. Typically 2–4 passes over a few thousand examples are enough. On a laptop CPU this takes minutes to an hour. In Lesson 16 you'll fine-tune DistilBERT on about 9,600 film reviews in about 15–20 minutes, and reach 84 % accuracy.

**Why this works so well:** the model doesn't have to learn English from your few thousand examples. It already knows the language. It only has to learn *your* task. This idea, called **transfer learning**, is the main reason BERT changed NLP.

**A third option, no training at all:** use a model that someone else already fine-tuned (Lesson 13), or use the vectors directly as features (Lessons 15 and 17).

---

# Part 2: Using BERT, hands-on

## Lesson 11. Set up your computer

You need: **Anaconda** (Python + package manager), a separate **environment** for this course, the **course files**, and **Spyder** (the code editor). If you already did this for the Whisper course, the steps are the same, only the environment name changes.

### 11.1 Install Anaconda

1. Go to [anaconda.com/download](https://www.anaconda.com/download) and download the installer for your system.
2. Run it and accept the default options.
3. Open the **Anaconda Prompt** (Windows: Start menu → type "Anaconda Prompt"). On Mac or Linux, open the **Terminal**.

### 11.2 Create a separate environment for this course

An **environment** is a separate box of Python packages, so different projects can't break each other. Type these lines one by one and press Enter after each:

```
conda create -n bert python=3.11 -y
conda activate bert
```

After the second line, the start of your prompt changes from `(base)` to `(bert)`. That means you're inside the new environment. **You must type `conda activate bert` every time you open a new Anaconda Prompt.**

### 11.3 Get the course files

Download the course folder (from [github.com/moparsa92/nlp-bert-family](https://github.com/moparsa92/nlp-bert-family): green **Code** button → **Download ZIP**, then unzip it), or with git:

```
git clone https://github.com/moparsa92/nlp-bert-family.git
cd nlp-bert-family
```

If you downloaded the ZIP, go into the folder with `cd`, for example `cd C:\Users\yourname\Documents\nlp-bert-family`.

### 11.4 Install the packages

```
pip install -r requirements.txt spyder
```

This installs:

| package | what it does |
|---|---|
| `torch` | PyTorch, the engine that runs neural networks |
| `transformers` | Hugging Face library: all BERT-family models and tokenizers |
| `datasets` | downloads ready-made datasets (we use film reviews) |
| `sentence-transformers` | Sentence-BERT models for meaning search |
| `scikit-learn` | classic machine learning: baselines, probes, clustering, scores |
| `pandas`, `numpy`, `matplotlib`, `openpyxl` | tables, numbers, plots, Excel files |
| `spyder` | the editor |

It downloads about 1–2 GB, so it takes a few minutes. **Have an NVIDIA GPU?** Install the GPU version of PyTorch first, using the command that [pytorch.org](https://pytorch.org/get-started/locally/) gives you, then run the line above. Everything in this course also works without a GPU.

### 11.5 Start Spyder

In the same Anaconda Prompt (with `(bert)` showing), type `spyder` and press Enter. It is important to start Spyder **from this prompt**, so that it uses the `bert` environment.

### 11.6 A quick tour of Spyder

![Spyder layout](figures/fig10_spyder_layout.png)

- **Editor** (left): your code. The course files are split into **cells**: each cell starts with a line `# %%`. The current cell is highlighted.
- **Variable Explorer** (top right): every variable the code made, with its type and size. Double-click a table or array to look inside it.
- **IPython Console** (bottom right): printed results, errors, and pictures. You can also type Python commands here.

**Set the working folder:** in the top right of the toolbar there's a folder path. Click the folder icon next to it and choose the course folder (the one with `examples`, `docs`, `data`). The scripts use paths like `data/sample_texts.csv`, which only work if Spyder's working folder is the course folder.

| to do this | press | or click |
|---|---|---|
| run the current cell | **Ctrl + Enter** | "Run cell" button |
| run the cell and jump to the next | **Shift + Enter** | "Run cell and advance" button |
| run the whole file | **F5** | green ▶ "Run file" button |

**Pictures in their own window:** by default, Spyder shows plots inside the Plots pane. To get zoomable windows instead: *Tools → Preferences → IPython console → Graphics → Backend: Automatic*, then restart the console.

**Run the cells one at a time, in order.** Later cells use variables made by earlier ones. If you restart Spyder, start again from cell 1.

---

## Lesson 12. Run the course notebook, cell by cell

Open `examples/00_handson_spyder.py` in Spyder (*File → Open*). For each cell you'll find: **what it's for**, **the code explained line by line**, **what you should see** (real output), and **something to try**.

### Cell 1: settings

**What it's for:** all the choices you might want to change live in one place at the top.

```python
from pathlib import Path

MODEL_NAME = "bert-base-uncased"
SENTENCE = "The scientist measured brain signals with a new EEG device."
MASKED_SENTENCE = "The scientist measured brain [MASK] with a new EEG device."
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)
```

| Line | Meaning |
|---|---|
| `from pathlib import Path` | a helper for file paths that works on Windows and Mac |
| `MODEL_NAME = ...` | which model to download. Any BERT-family name from Lesson 3 works for cells 3–8 and 10–12. |
| `SENTENCE = ...` | the sentence we follow through the model. Change it to your own. |
| `MASKED_SENTENCE = ...` | the same sentence with one word replaced by `[MASK]`, for cell 9 |
| `OUTPUT_DIR.mkdir(exist_ok=True)` | makes the folder `outputs`; `exist_ok=True` means "no error if it already exists" |

**What to do:** click in cell 1, press **Ctrl + Enter**. Nothing is printed. That's normal.

### Cell 2: load the tokenizer and the model

**What it's for:** downloads BERT the first time (about 440 MB) and loads it. Next time it loads from your computer in seconds.

```python
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForMaskedLM.from_pretrained(
    MODEL_NAME,
    attn_implementation="eager",
).to(device).eval()
```

| Line | Meaning |
|---|---|
| `import torch` | loads PyTorch |
| `AutoTokenizer`, `AutoModelForMaskedLM` | "Auto" classes look at the model name and pick the right code (BERT, RoBERTa, …) by themselves |
| `torch.manual_seed(0)` | makes any random steps repeatable |
| `device = "cuda" if ... else "cpu"` | use an NVIDIA GPU if you have one, otherwise the normal processor |
| `AutoTokenizer.from_pretrained(...)` | downloads and loads the tokenizer (Lesson 5) |
| `AutoModelForMaskedLM.from_pretrained(...)` | the model: BERT body + the fill-the-blank head (Lesson 9) |
| `attn_implementation="eager"` | uses the simple version of the attention code, which can give back the attention maps (the faster version can't) |
| `.to(device).eval()` | moves the model to the CPU/GPU and switches to "use" mode (turns off *dropout*, a training trick) |

**What you should see:**
```
bert-base-uncased loaded on cpu: 110 million parameters
layers: 12 | vector size: 768 | attention heads: 12 | vocabulary: 30522 tokens
```
You may also see a table about "UNEXPECTED" keys, or other yellow or red warnings. **They are not errors.** (Here it means the saved file also contains the old "next sentence" head, which we don't use.)

### Cell 3: step 1, the tokenizer

```python
enc = tokenizer(SENTENCE, return_tensors="pt").to(device)
tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
token_table = pd.DataFrame({ ... })
print(token_table.to_string(index=False))
```

| Line | Meaning |
|---|---|
| `tokenizer(SENTENCE, return_tensors="pt")` | does all of Lesson 5: lower-case, WordPiece, special tokens, IDs. `"pt"` asks for PyTorch **tensors** (multi-dimensional arrays). |
| `enc["input_ids"]` | the IDs, shape `[1, 14]`: 1 sentence, 14 tokens. `[0]` takes the first (only) sentence. |
| `convert_ids_to_tokens(...)` | turns IDs back into readable tokens |
| `pd.DataFrame({...})` | puts everything in a table: position, token, ID, attention mask, token type |

**What you should see:**
```
 position     token  token_id  attention_mask  token_type_id
        0     [CLS]       101               1              0
        1       the      1996               1              0
        2 scientist      7155               1              0
        3  measured      7594               1              0
        4     brain      4167               1              0
        5   signals      7755               1              0
        6      with      2007               1              0
        7         a      1037               1              0
        8       new      2047               1              0
        9        ee     25212               1              0
       10       ##g      2290               1              0
       11    device      5080               1              0
       12         .      1012               1              0
       13     [SEP]       102               1              0

words: 10 -> tokens: 14
```

**Check:** in the Variable Explorer, double-click `token_table` to see it as a spreadsheet.

**Try it:** in the Console, type `tokenizer.tokenize("electroencephalography")` and press Enter. You get `['electro', '##ence', '##pha', '##log', '##raphy']`.

### Cell 4: step 2, the embedding layer by hand

**What it's for:** does what the embedding layer does (Lesson 6), one part at a time, so you can see each part.

```python
emb = model.bert.embeddings
ids = enc["input_ids"]
positions = torch.arange(ids.shape[1], device=device).unsqueeze(0)

with torch.no_grad():
    word_part = emb.word_embeddings(ids)
    position_part = emb.position_embeddings(positions)
    segment_part = emb.token_type_embeddings(enc["token_type_ids"])
    summed = word_part + position_part + segment_part
    embedding_output = emb.LayerNorm(summed)
```

| Line | Meaning |
|---|---|
| `model.bert.embeddings` | the embedding layer inside the model. (For other models the name differs: `model.distilbert.embeddings`, `model.roberta.embeddings`.) |
| `torch.arange(14)` | the positions 0, 1, …, 13. `.unsqueeze(0)` adds the "sentence" dimension: shape `[1, 14]`. |
| `with torch.no_grad():` | "we are not training", so PyTorch doesn't keep extra memory for learning |
| `emb.word_embeddings(ids)` | looks up the 768 numbers for each token ID |
| `emb.position_embeddings(positions)` | looks up the 768 numbers for each position |
| `emb.token_type_embeddings(...)` | looks up the 768 numbers for segment A (all 0 here) |
| `summed = ... + ... + ...` | adds them number by number |
| `emb.LayerNorm(summed)` | rescales each vector |

**What you should see:**
```
each part has shape (sentences, tokens, numbers): (1, 14, 768)
first 5 numbers of the vector for 'brain':
  word            [-0.017  0.006 -0.023 -0.003  0.026]
  position        [-0.006 -0.01  -0.007 -0.003 -0.015]
  segment         [0.    0.011 0.004 0.002 0.001]
  after LayerNorm [-0.09   0.392 -0.106  0.308  0.43 ]
```

### Cell 5: steps 3 and 4, run the whole model and keep every layer

```python
with torch.no_grad():
    out = model(**enc, output_hidden_states=True, output_attentions=True)

hidden = torch.stack(out.hidden_states)[:, 0].cpu()
attn = torch.stack(out.attentions)[:, 0].cpu()
```

| Line | Meaning |
|---|---|
| `model(**enc, ...)` | runs the whole model. `**enc` passes `input_ids`, `attention_mask` and `token_type_ids` in one go. |
| `output_hidden_states=True` | also give back the output of **every** layer (13 tables) |
| `output_attentions=True` | also give back the attention maps of every head in every layer |
| `torch.stack(...)` | joins the 13 tables into one array. `[:, 0]` drops the "sentence" dimension. `.cpu()` brings it to normal memory. |

**What you should see:**
```
hidden states: (13, 14, 768)  = (embedding + 12 layers, tokens, 768 numbers)
attention    : (12, 12, 14, 14)  = (layers, heads, from-token, to-token)
cell 4 matches layer 0: True
```

The last line proves that our hand-made embedding output from cell 4 is **exactly** the model's layer 0.

**`hidden` is the most useful variable in this course.** `hidden[L]` is the output of layer L (0 = embeddings, 12 = last). `hidden[L, i]` is the 768-number vector of token i at layer L.

**Try it:** in the Console, `hidden[12, 4]` is the final vector of "brain" (token 4).

### Cell 6: look at one layer's output as a picture

```python
LAYER = 6
plt.imshow(hidden[LAYER, :, :100].numpy(), aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
plt.yticks(range(len(tokens)), tokens)
```

**What you should see:** a colourful picture with one row per token and 100 columns (the first 100 of 768 numbers). Red = positive, blue = negative. Most numbers are small; a few columns are large for every token (known "outlier dimensions" in BERT).

**Try it:** change `LAYER = 6` to `0` and to `12` and run the cell again. Compare.

### Cell 7: attention, who looks at whom

```python
LAYER, HEAD = 7, 10
a = attn[LAYER - 1, HEAD - 1].numpy()
plt.imshow(a, cmap="Blues", vmin=0, vmax=a.max())
...
for i, t in enumerate(tokens):
    row = a[i].copy(); row[[0, len(tokens) - 1, i]] = 0
    print(f"{t:10s} -> {tokens[row.argmax()]:10s} ({a[i, row.argmax()]:.2f})")
```

| Line | Meaning |
|---|---|
| `attn[LAYER - 1, HEAD - 1]` | Python counts from 0, people count from 1, so we subtract 1 |
| `row[[0, len(tokens) - 1, i]] = 0` | ignore `[CLS]`, `[SEP]` and the token itself, to find the most interesting link |
| `row.argmax()` | the position of the largest weight |

**What you should see** (part):
```
scientist  -> the        (0.24)
brain      -> measured   (0.63)
signals    -> measured   (0.79)
a          -> with       (0.86)
new        -> with       (0.68)
device     -> with       (0.52)
```
"brain" and "signals" look at their verb "measured", and the words of "with a new EEG device" look at "with". These are the same values as in the Lesson 7 figure (layer 7, head 10).

**Try it:** set `LAYER, HEAD = 3, 10` (looks at the next token) or `4, 6` (previous token).

### Cell 8: the same word through the layers ("bank")

```python
def word_vectors(sentence, word):
    e = tokenizer(sentence, return_tensors="pt").to(device)
    with torch.no_grad():
        h = model(**e, output_hidden_states=True).hidden_states
    pos = tokenizer.convert_ids_to_tokens(e["input_ids"][0]).index(word)
    return torch.stack([layer[0, pos] for layer in h]).cpu()
```

| Line | Meaning |
|---|---|
| `def word_vectors(sentence, word):` | defines a **function**: a reusable recipe with two inputs |
| `.index(word)` | finds the position of the word in the token list |
| `[layer[0, pos] for layer in h]` | takes that token's vector from each of the 13 layers |
| `F.cosine_similarity(a, b, dim=0)` | compares two vectors: 1 = same direction |

**What you should see:**
```
layer  river-vs-river  river-vs-money
    0            0.95            0.95
    1            0.87            0.72
    3            0.83            0.56
    6            0.79            0.49
    9            0.80            0.42
   12            0.81            0.49
```
(some rows left out). At layer 0, all "bank"s are the same. Deeper, the money bank moves away. This is panel a of the Lesson 8 figure.

**Try it:** test another word with two meanings, like "bat" (animal / sports) or "cell" (biology / prison / phone). The word must be one token: check with `tokenizer.tokenize("bat")`.

### Cell 9: the top head, fill in the [MASK]

```python
enc_m = tokenizer(MASKED_SENTENCE, return_tensors="pt").to(device)
with torch.no_grad():
    logits = model(**enc_m).logits
mask_pos = (enc_m["input_ids"][0] == tokenizer.mask_token_id).nonzero().item()
probs = logits[0, mask_pos].softmax(dim=-1)
top = probs.topk(5)
```

| Line | Meaning |
|---|---|
| `model(**enc_m).logits` | **logits** = the raw scores. Shape `[1, 14, 30522]`: a score for every vocabulary token, at every position. |
| `== tokenizer.mask_token_id` | finds where `[MASK]` is (ID 103) |
| `.softmax(dim=-1)` | scores → probabilities (Lesson 2, Idea 7) |
| `.topk(5)` | the 5 highest probabilities and their token IDs |

**What you should see:**
```
The scientist measured brain [MASK] with a new EEG device.
  activity     0.744
  function     0.027
  waves        0.016
  damage       0.014
  size         0.013
```

**Try it:** write your own sentence with `[MASK]` in cell 1 and rerun cells 1 and 9. Hide a fact: *"Paris is the capital of [MASK]."*

### Cell 10: one vector for a whole sentence

```python
def sentence_vector(sentence, layer=-1, how="mean"):
    ...
    return (h[0] if how == "cls" else h[1:-1].mean(0)).cpu()
```

Two common ways to get one vector per sentence from plain BERT: take the `[CLS]` vector (`h[0]`), or **average** all the real tokens (`h[1:-1].mean(0)`, which leaves out `[CLS]` and `[SEP]`). `layer=-1` means the last layer.

**What you should see:**
```
cls   similar pair: 0.91   unrelated pair: 0.83
mean  similar pair: 0.83   unrelated pair: 0.54
```

The "similar pair" is two sentences about recording brain activity. The "unrelated pair" compares the brain sentence with *"I bought fresh bread at the market this morning."*. With `[CLS]`, even the unrelated pair gets 0.83: plain BERT's `[CLS]` is **not** a good meaning vector without fine-tuning. Averaging is better, but the gap is still small. For real meaning search, use Sentence-BERT (Lesson 15), which gives 0.75 vs 0.02 on the same kind of test.

### Cell 11: save everything

```python
np.savez(OUTPUT_DIR / "bert_layers.npz",
         tokens=np.array(tokens), hidden_states=hidden.numpy(), attentions=attn.numpy())
token_table.to_csv(OUTPUT_DIR / "tokens.csv", index=False)
```

`.npz` is NumPy's file format for several arrays at once. Load it later with `d = np.load("outputs/bert_layers.npz")` and use `d["hidden_states"]`. MATLAB users: `scipy.io.savemat("bert_layers.mat", {"hidden": hidden.numpy()})` saves a `.mat` file instead.

### Cell 12: your own sentences

Write your sentences in the list `my_sentences` and run the cell. It makes a table `my_table` with one row per sentence per layer, with the averaged vector of that layer in the column `vector`. For many sentences, use scripts 03 or 05 instead: they work on whole files.

---

## Lesson 13. Ready-made tasks in a few lines

Script `examples/01_ready_made_tasks.py` shows six jobs, each using a BERT-family model that someone already fine-tuned. You don't train anything. Run it in Spyder (F5), or in the Anaconda Prompt:

```
python examples/01_ready_made_tasks.py
python examples/01_ready_made_tasks.py --task ner --text "Marie Curie worked in Paris."
```

The core of most tasks is the **pipeline**, Hugging Face's easiest tool: you give it a task name and a model name, and it does tokenizing, running the model, and reading the head for you.

```python
from transformers import pipeline
clf = pipeline("sentiment-analysis", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")
clf(["The software crashed twice and lost all my recordings."])
# [{'label': 'NEGATIVE', 'score': 0.9997}]
```

**Real results** of the script:

**1. Fill the blank** (`bert-base-uncased`):
```
The patient was given a new [MASK] for the pain.
  treatment    0.295
  medication   0.101
  name         0.094
```

**2. Sentiment** (DistilBERT fine-tuned on SST-2, a film-review dataset):
```
NEGATIVE 0.9766  | The new method gives much cleaner signals than the old one.
NEGATIVE 0.9997  | The software crashed twice and lost all my recordings.
POSITIVE 0.9977  | The results were not as bad as we expected.
```
Look at the first line: a clearly positive sentence is called **negative**, with 98 % confidence! The model learned from *film reviews*, and science writing is different. It handles the tricky third sentence ("not as bad") well. **Lesson: a model is only reliable on text similar to its training data, and a high score does not mean it's right.** Always check a sample of your own data by hand. If it fails, fine-tune on your own labelled examples (Lesson 16).

**3. Find names** (`dslim/bert-base-NER`, a cased BERT):
```
Marie Curie worked at the University of Paris with Pierre Curie in France.
  PER  Marie Curie               0.990  (characters 0-11)
  ORG  University of Paris       0.998  (characters 26-45)
  PER  Pierre Curie              0.988  (characters 51-63)
  LOC  France                    1.000  (characters 67-73)
```
`aggregation_strategy="simple"` joins word pieces and multi-word names back together. PER = person, ORG = organisation, LOC = location, MISC = other.

**4. Answer a question** (DistilBERT fine-tuned on SQuAD). This one is written out by hand, so you can see exactly how the "start and end" head works:

```python
enc = tok(question, context, return_tensors="pt")   # [CLS] question [SEP] paragraph [SEP]
out = model(**enc)
start = out.start_logits[0].argmax()                # most likely first token of the answer
end = out.end_logits[0][start:].argmax() + start    # most likely last token, not before start
answer = tok.decode(enc["input_ids"][0, start:end + 1])
```
```
Q: Who first recorded EEG in humans?
A: Hans Berger   (score 0.99, tokens 44-45)
Q: Where are the electrodes placed?
A: on the scalp   (score 0.47, tokens 32-34)
Q: When was it first recorded?
A: 1924   (score 0.97, tokens 45-45)
```
The model can only answer with words **from the paragraph**. It cannot invent or summarise.

**5. Sort into YOUR labels with no training** (zero-shot, `MoritzLaurer/deberta-v3-base-zeroshot-v2.0`):
```
We recorded EEG from 30 adults while they listened to their own altered voice.
  neuroscience   0.994
  sports         0.002
  cooking        0.002
  finance        0.002
```
You choose the labels in the code (`labels = [...]`). This is great for a first sort of unlabelled texts. It works because the model was trained to judge whether a sentence like "This text is about neuroscience" follows from your text.

**6. Similarity** (Sentence-BERT `all-MiniLM-L6-v2`):
```
A researcher recorded the electrical activity of the brain.
  0.75  The scientist measured brain signals with a new EEG device.
  0.66  Brain waves were captured using scalp electrodes.
  0.02  I bought fresh bread at the market this morning.
```

**Finding more models:** go to [huggingface.co/models](https://huggingface.co/models), filter by task on the left (e.g. "Text Classification", "Token Classification"), and search for your topic ("emotion", "biomedical NER", "toxicity", "Persian"). Copy the model name into the script. Check the model card for its training data, its labels and its license.

---

## Lesson 14. Your own data: files in, results out

Every script from 03 on works with **your own CSV or Excel file**. You choose the file and the column with command-line options.

**Prepare your file:**
- One row per text. One column with the text. Give the column a simple name, like `text`.
- For training (04) or probing (05): also a column with the **label** (any words or numbers, e.g. `relevant` / `not relevant`).
- Save as `.csv` (UTF-8) or `.xlsx`. Put it in the `data` folder.
- Excel tip: *File → Save As → "CSV UTF-8 (Comma delimited)"* keeps special characters correct.

**Run a script on it** (Anaconda Prompt, in the course folder, with `(bert)` active):
```
python examples/03_meaning_search.py --file data/my_texts.xlsx --column abstract --query "speech in noise"
python examples/04_train_classifier.py --file data/my_labels.csv --text-col text --label-col label
python examples/07_predict_my_file.py --file data/new_texts.csv --column text
```

**In Spyder instead of the prompt:** *Run → Configuration per file…* → tick **Command line options** → type the options (e.g. `--file data/my_texts.xlsx --column abstract`) → Run. Or simply change the `default=` values in the `ap.add_argument(...)` lines at the top of the script.

**All options, for every script:** run it with `--help`, for example `python examples/04_train_classifier.py --help`.

**The options that matter most:**

| option | in scripts | what it changes | tip |
|---|---|---|---|
| `--model` | all | which BERT-family model | Lesson 3 table |
| `--max-length` | 04 (07: fixed 256) | texts longer than this many tokens are cut | 128 for short texts, up to 512 for paragraphs; longer = slower |
| `--batch-size` | 03, 04, 07 | how many texts at once | lower it (8 or 4) if you run out of memory |
| `--epochs` | 04 | passes over the training data | 2–4 |
| `--lr` | 04 | learning rate, the size of each training step | 2e-5 to 5e-5 for BERT-base |
| `--pooling` | 05 | `mean` or `cls` sentence vector | `mean` is usually better |
| `--clusters` | 03 | number of groups | try a few values and read the groups |

**Long texts (more than 512 tokens):** BERT can't read them in one go. Three choices: (1) cut them (`truncation=True`, the default in the scripts, keeps the start); (2) split into overlapping chunks of ~400 words, run each, and average the vectors or predictions; (3) use a long-text model like `answerdotai/ModernBERT-base` (8,192 tokens).

**Other languages:** change `--model` to a multilingual model (`xlm-roberta-base` for training; `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` for script 03).

---

## Lesson 15. Meaning search and grouping with Sentence-BERT

**Sentence-BERT** (Reimers & Gurevych, 2019) is a BERT model fine-tuned on millions of sentence pairs so that **texts with the same meaning get vectors pointing in the same direction**. It's the right tool to search texts by meaning, find duplicates, group texts into topics, or get one vector per text for further analysis.

Script `examples/03_meaning_search.py` does all of this on a file. By default it uses `data/sample_texts.csv`: 24 short texts, 6 each about the brain, speech, cooking and sport.

```
python examples/03_meaning_search.py --query "measuring brain activity"
```

**Step by step, what the script does:**

1. **Read the table** with pandas (`pd.read_csv` or `pd.read_excel`).
2. **One vector per text:** `model.encode(texts, normalize_embeddings=True)`. With `all-MiniLM-L6-v2`, each text becomes **384 numbers**. `normalize_embeddings=True` gives every vector length 1, so a simple dot product equals cosine similarity. The vectors are saved in `outputs/embeddings.npy`.
3. **Search:** encode the query the same way and compare it with every text (`util.cos_sim`). The highest scores are the closest in meaning.
4. **Group:** **k-means** clustering splits the vectors into k groups. To name each group, the script finds the words that are most typical of it (TF-IDF).
5. **Map:** **PCA** squeezes the 384 numbers into 2, so you can draw the texts on paper.

**Real results:**
```
Closest to: "measuring brain activity"
  0.52  We recorded EEG from 24 adults while they listened to short sentences.
  0.51  Brain waves were filtered between 1 and 40 Hz before the analysis.
  0.40  Functional MRI showed stronger activity in the auditory cortex during speech.
  0.38  Alpha power over the occipital electrodes increased when participants closed their eyes.
  0.31  Neurons in the motor cortex fired before the hand started to move.
```
The top two results don't contain the words "measuring" or "activity": the search works by **meaning**, not by matching words.

```
clusters (columns) vs. the real topics (rows):
cluster  0  1  2  3
topic
brain    0  0  6  0
cooking  0  6  0  0
speech   6  0  0  0
sport    0  0  0  6
```
Each topic landed in exactly one cluster: **24 out of 24** correct, without the model ever seeing the topic labels.

![Meaning map](figures/fig12_meaning_map.png)

In the 2-D map, sport and cooking are far apart, while brain and speech (both science) are close to each other, as you would expect.

**What you can use this for:**
- **Literature search:** put a few hundred abstracts in a CSV, ask questions in plain words.
- **Find duplicates:** pairs with similarity above ~0.9 are almost always the same text reworded.
- **Explore open-ended answers** (surveys, interviews, free-text reports): cluster them, then read a few texts per cluster to name the themes.
- **Features for your analysis:** `embeddings.npy` is a normal table of numbers. Use it in a regression, compare groups, or correlate with other measures.

**Choosing the number of clusters:** there's no single right answer. Try several values (`--clusters 3`, `5`, `8`), read the texts in each cluster, and keep the one that makes the most sense. For a number, compute the *silhouette score* with `sklearn.metrics.silhouette_score(emb, labels)` (higher is better).

---

## Lesson 16. Train your own classifier and measure it

This is the most practical skill in the course: **fine-tune a BERT-family model on your own labelled texts**, and measure how good it is, honestly. Script `examples/04_train_classifier.py` does the whole job and saves everything. By default it uses the **Rotten Tomatoes** dataset: 10,662 short film reviews labelled positive or negative (Pang & Lee, 2005), which downloads by itself.

```
python examples/04_train_classifier.py                      # full run, about 15-20 min on a 4-core laptop CPU
python examples/04_train_classifier.py --max-train 2000     # quick test, a few minutes
python examples/04_train_classifier.py --file data/my_labels.csv --text-col text --label-col label
```

### What the script does, part by part

**Part 1, data.** The texts are split into a **training set** (the model learns from these, 9,596 reviews) and a **test set** (kept hidden until the end, 1,066 reviews). Your own file is split 80 % / 20 %, keeping the same share of each label in both (`stratify`). **Never** judge a model on texts it trained on: it would look much better than it really is.

**Part 2, a classic baseline.** Before BERT, the script trains **TF-IDF + logistic regression**: it counts which words (and word pairs) appear in each review, weights rare words more, and learns one weight per word. It knows nothing about word order or meaning, trains in about 1 second, and is a fair yardstick. If BERT doesn't beat it clearly, BERT isn't worth the extra cost for that task.

**Part 3, the model.**
```python
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2, id2label=..., label2id=...)
```
This loads DistilBERT's body and adds a **new, random classification head** (Lesson 9). You will see a report that lists some weights as **MISSING** ("newly initialized"). That's expected: they are the new head, which training will fill in.

**Part 4, the training loop.** This is the heart of all deep learning, written out so you can see every step:

```python
for epoch in range(args.epochs):
    for enc, y in batches(train_df, shuffle=True):
        loss = model(**enc, labels=y).loss     # 1. how wrong is the model on these 16 reviews?
        loss.backward()                         # 2. for every weight: which direction reduces the loss?
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # safety: no huge steps
        opt.step(); sched.step(); opt.zero_grad()                  # 3. move every weight a little
```

| term | meaning |
|---|---|
| **batch** | 16 reviews processed together |
| **loss** | one number for "how wrong": here *cross-entropy*, which is low when the model gives a high probability to the true label. A random guess between 2 labels gives 0.69. |
| **`backward()`** | computes the **gradient**: for each of the 66 million weights, how the loss would change if the weight changed |
| **optimizer** (`AdamW`) | uses the gradients to update the weights; `lr=3e-5` is the step size |
| **scheduler** | the step size first grows for 10 % of the steps (*warm-up*), then shrinks to 0 |
| **epoch** | one pass over all training texts. 2 epochs here = 1,200 steps |

**What you should see** while it trains (real output):
```
epoch 1  step 50/1200  loss 0.694  (38 s)
epoch 1  step 100/1200  loss 0.585  (76 s)
...
epoch 2  step 1150/1200  loss 0.203  (971 s)
epoch 2  step 1200/1200  loss 0.199  (1007 s)
```
The loss starts at 0.69 (a coin flip) and goes down: the model is learning.

**Part 5, testing.** The model predicts the 1,066 test reviews it never saw. **Part 6** saves the model, the scores, the predictions and the plots.

### Real results

```
train: 9596 texts   test: 1066 texts   labels: ['negative', 'positive']

            accuracy    F1   precision  recall
baseline_tfidf 0.794  0.790    0.804   0.777
bert           0.842  0.842    0.841   0.842

              precision    recall  f1-score   support
    negative      0.842     0.841     0.841       533
    positive      0.841     0.842     0.842       533
    accuracy                          0.841      1066
```

Fine-tuned DistilBERT gets **84.2 %** of the never-seen reviews right, against **79.4 %** for the word-counting baseline: almost a quarter fewer mistakes (169 instead of about 220). The training took 17 minutes on a 4-core laptop CPU. Larger models such as RoBERTa or DeBERTa usually score several points higher on this dataset, so there's room to grow (see *Making it better* below).

![Fine-tuning results](figures/fig11_finetune_results.png)

### How to read the scores

Think of "positive" as the label we are looking for:

| | the model says positive | the model says negative |
|---|---|---|
| **really positive** | true positive (TP) | false negative (FN), a miss |
| **really negative** | false positive (FP), a false alarm | true negative (TN) |

- **Accuracy** = (TP + TN) / all: the share of correct answers. Easy to understand, but misleading when one label is rare (if 95 % of texts are "not relevant", always saying "not relevant" gives 95 % accuracy).
- **Precision** = TP / (TP + FP): when the model says positive, how often is it right?
- **Recall** = TP / (TP + FN): of all the real positives, how many did it find?
- **F1** = 2 × precision × recall / (precision + recall): one number that is high only when **both** are high. With 3 or more labels, the script uses **macro-F1**: the F1 of each label, averaged, so small labels count as much as big ones.
- **Confusion matrix** (panel b): the 2 × 2 table above with real counts. Read it to see *which* mistakes the model makes.

**Panel c** shows something very useful in practice: when the model is 99–100 % sure, it's wrong only **2 %** of the time (391 reviews), but when it's 50–90 % sure, it's wrong **36–40 %** of the time. So you can let the model decide the confident cases automatically and send the uncertain ones to a person.

### Look at the mistakes

Open `outputs/classifier/test_predictions.csv` in Excel and sort by `probability`. Reading the errors teaches you more than any score: sarcasm, mixed opinions, or labels that are simply wrong in the data. Here are real mistakes of our model:

```
true      predicted  confidence  text
negative  positive   0.995   never again , while nothing special , is pleasant , diverting and modest -- definitely a step in the right direction .
negative  positive   0.994   an encouraging effort from mccrudden
negative  positive   0.992   more successful at relating history than in creating an emotionally complex , dramatically satisfying heroine
positive  negative   0.990   the wonderful combination of the sweetness and the extraordinary technical accomplishments of the first film are maintained , but its overall impact f...
```

Are these really "negative"? *"Pleasant, diverting and modest, definitely a step in the right direction"* reads as positive to most people. Many "errors" are **mixed** reviews, or **unclear labels** in the dataset. No model can be better than its labels.

### Making it better

In order of effort:
1. **More epochs** (`--epochs 3` or `4`) and the full training set.
2. **A bigger or better model:** `--model bert-base-uncased`, `roberta-base` or `microsoft/deberta-v3-base` (2–4× slower, usually 2–5 points better on this task).
3. **Longer texts:** raise `--max-length` if your texts are long and get cut.
4. **More and cleaner labelled data.** Usually the biggest win.
5. **Report the variation:** run with 3 different `--seed` values and report the mean and spread. Fine-tuning results move by about ±0.5–1 point between seeds.

### Use your trained model

The model is saved in `outputs/classifier/model`. Use it on any new file with script 07:
```
python examples/07_predict_my_file.py --model outputs/classifier/model --file data/new_texts.csv --column text
```
It adds a probability column for each label and a `predicted` column, and saves `outputs/new_texts_predictions.csv`.

**A classifier always picks one of its labels.** If you run the film-review model on the science sentences in `data/sample_texts.csv` (the default of script 07), it calls most of them "negative": it has no "neutral" option, and those texts are nothing like its training data. Only use a classifier on the same kind of text it was trained on.

---

## Lesson 17. For researchers: layers, science models, and good practice

### 17.1 Which layer knows what: probing

A **probe** is a very simple classifier trained on the output of **one** layer, with BERT itself **frozen** (not trained). If a simple probe can read a property from layer 8 but not from layer 1, the information is stored more clearly in layer 8. This is the text version of what the Whisper course did with encoder layers.

Script `examples/05_layer_probing.py`:
1. takes 1,000 film reviews (or your file);
2. gets the **mean vector** of each review at **each of the 13 layers** (padding is masked out of the average);
3. trains a logistic regression per layer, scored with **5-fold cross-validation** (the data is split into 5 parts; each part is tested once by a probe trained on the other 4);
4. saves the features (`layer_features.npz`), the scores (`probe_scores.csv`) and the plot.

```
python examples/05_layer_probing.py
python examples/05_layer_probing.py --file data/my_data.csv --text-col text --label-col group
```

**Real results** (bert-base-uncased, 1,000 reviews):
```
 layer  accuracy  accuracy_sd    f1
     0     0.695        0.036 0.695
     2     0.717        0.016 0.717
     4     0.730        0.025 0.729
     6     0.744        0.029 0.743
     8     0.773        0.028 0.773
    10     0.786        0.030 0.785
    11     0.779        0.035 0.779
    12     0.780        0.033 0.780
```
(some rows left out; panel c of the Lesson 8 figure shows all of them.) Even layer 0, which only knows the words, reaches 70 %: some words alone ("wonderful", "boring") give the answer. The accuracy then rises with depth, to its best at **layer 10 (78.6 %)**, as the model combines words into the meaning of the whole review. Notice that a frozen BERT + a simple probe (78.6 %) is about as good as the TF-IDF baseline (79.4 %, which learned from about 10× more texts), and fine-tuning (84.2 %) is clearly better: for a specific task, training the whole model pays off.

The whole run took under 1.5 minutes on a laptop CPU.

**Ways to use the layer features in research:**
- **As predictors:** `layer_features.npz` holds an array `X` of shape (texts, 13, 768). Use any layer as input to a regression (e.g. predict reading times, ratings, or brain responses from text). Reduce the 768 numbers first with PCA if you have few texts.
- **Representational similarity:** compute the similarity of every pair of texts at each layer, and correlate it with a similarity matrix from your own measurements (behaviour, EEG, fMRI). The layer with the highest correlation tells you which level of description (word form, grammar, meaning) best matches your data.
- **Compare groups:** average the vectors of two groups of texts (e.g. two conditions, two populations), and test the difference with a permutation test.

**Careful:** with 768 features and few texts, a probe can find patterns by chance. Always use cross-validation, compare with layer 0 and with a shuffled-label control (`y` randomly permuted), and use a strong regularisation (the script uses `C=0.1`).

### 17.2 Models for science and medicine

General BERT learned from Wikipedia and books. **SciBERT** (AllenAI, 2019) learned from 1.14 million scientific papers, and **PubMedBERT** (Microsoft, 2020) from PubMed abstracts, each with **its own vocabulary**. Script `examples/06_science_models.py` compares them (real output):

```
word                            bert     scibert  pubmedbert
electroencephalography             5           2           2
hippocampus                        4           1           1
neurotransmitter                   6           2           1
acetylcholinesterase               6           3           1
formant                            2           2           2
spectrogram                        3           2           2
myelination                        3           2           1

the pieces for the first word:
  bert        ['electro', '##ence', '##pha', '##log', '##raphy']
  scibert     ['electroencephal', '##ography']
  pubmedbert  ['electroencephal', '##ography']

The patient was treated with [MASK] to lower blood pressure.
  bert        moderate (0.17), medication (0.07), antibiotics (0.07), caution (0.05), treatment (0.05)
  scibert     insulin (0.09), aspirin (0.08), steroids (0.04), corticosteroids (0.04), metformin (0.04)
  pubmedbert  diuretics (0.39), losartan (0.11), medication (0.06), nifedipine (0.05), medications (0.05)
```

General BERT guesses "moderate" and "antibiotics" (antibiotics don't lower blood pressure). PubMedBERT's top answers, **diuretics, losartan, nifedipine**, are real blood-pressure drugs. Fewer pieces per word and more domain knowledge usually mean **better results on scientific text after fine-tuning**. For science or medical texts, start from one of these models: just change `--model` in scripts 04 and 05.

### 17.3 Good practice for research use

- **Report the exact model name and version** (e.g. `bert-base-uncased`), the `transformers` version (`pip show transformers`), the layer and the pooling you used.
- **Fix the random seeds** (`--seed`), and for fine-tuning report the mean and spread over several seeds.
- **Split your data before you look at it,** and keep the test set untouched until the very end.
- **Watch for leakage:** if the same person, document or item appears in both training and test sets, scores will be too high. Split by person or document (`sklearn.model_selection.GroupKFold`).
- **Always compare with a simple baseline** (TF-IDF, or layer 0), and with chance.
- **Know the biases:** BERT learned from internet-scale text and copies its social biases. Check your results for different groups before you draw conclusions.
- **Cite** the model's paper (see References in the README).

---

## Lesson 18. Saving, sharing and running bigger jobs

**Save and load your own model.** Script 04 already saves it:
```python
model.save_pretrained("outputs/classifier/model"); tok.save_pretrained("outputs/classifier/model")
# later, or on another computer:
model = AutoModelForSequenceClassification.from_pretrained("outputs/classifier/model")
```
The folder holds the weights (`model.safetensors`), the settings (`config.json`, including your label names) and the tokenizer files. Copy the whole folder.

**Share it on the Hugging Face Hub.** Make a free account at [huggingface.co](https://huggingface.co), create an access token (*Settings → Access Tokens*), then:
```
pip install huggingface_hub
hf auth login
python -c "from transformers import AutoModelForSequenceClassification as M, AutoTokenizer as T; p='outputs/classifier/model'; M.from_pretrained(p).push_to_hub('my-review-classifier'); T.from_pretrained(p).push_to_hub('my-review-classifier')"
```
Anyone (or only you, if you make it private) can then load it with `from_pretrained("your-username/my-review-classifier")`. Write a short model card: data, scores, limits.

**Go faster:**
- **Free GPU in Google Colab:** upload the course folder to Google Drive, open [colab.research.google.com](https://colab.research.google.com), choose *Runtime → Change runtime type → T4 GPU*, and run the scripts with `!python examples/04_train_classifier.py`. Fine-tuning becomes about 10–20× faster. The scripts use the GPU automatically.
- **Use a smaller model** (DistilBERT, MiniLM) and a shorter `--max-length`.
- **Larger batches on GPU** (`--batch-size 32` or `64`).

**Bigger jobs in the cloud.** For thousands of hours of compute or for a model that runs as a service, the big cloud platforms all run Hugging Face models directly (for example AWS SageMaker, Google Vertex AI and Azure Machine Learning). You give them the same model folder or Hub name and the same training script. Hugging Face's own *Inference Endpoints* is the simplest way to put a model behind a web address.

**Make it lighter for use in an app:** *dynamic quantization* stores the weights as 8-bit integers, which makes the model smaller and faster on a CPU with almost the same accuracy:
```python
import torch
small = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
```
For apps in other languages (C#, Java, JavaScript), export the model to the ONNX format with Hugging Face's [Optimum](https://huggingface.co/docs/optimum) library.

---

## Lesson 19. Problems and fixes, and a glossary

### Problems and fixes

| Problem | Why | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'transformers'` | Spyder is not using the `bert` environment | close Spyder; in the Anaconda Prompt type `conda activate bert`, then `spyder` |
| `FileNotFoundError: data/sample_texts.csv` | Spyder's working folder is not the course folder | set the working folder (Lesson 11.6) |
| `KeyError: 'text'` | your file has no column with that name | check the column name (capitals and spaces count) and pass `--column` / `--text-col` |
| `ValueError: ... not in list` in cell 8 | your word is split into several tokens | check with `tokenizer.tokenize("word")`; pick a word that is one token |
| download is very slow or stops | internet, or Hugging Face limits anonymous downloads | try again later; or make a free Hugging Face account and run `hf auth login` |
| `CUDA out of memory` or the computer freezes | batch or texts too big | `--batch-size 8` (or 4), `--max-length 128` |
| warnings about "UNEXPECTED" or "MISSING" weights | normal: the saved model has a head you don't use, or you added a new head | ignore (they're not errors) |
| results change a bit every run | random start of the new head, random batches | set `--seed`; report several seeds |
| the model is very confident but wrong | it was trained on different text (Lesson 13) | check a sample by hand; fine-tune on your data |
| `IndexError: index out of range in self` | a text is longer than 512 tokens without `truncation=True` | add `truncation=True` to the tokenizer call |
| Excel shows strange characters | the CSV isn't UTF-8 | open with *Data → From Text/CSV → UTF-8*, or save as `.xlsx` |

### Glossary

| Word | Meaning |
|---|---|
| **attention** | how much each token looks at each other token; a 14 × 14 table per head |
| **attention mask** | 1 for real tokens, 0 for padding |
| **baseline** | a simple method to compare with (here TF-IDF + logistic regression) |
| **batch** | several texts processed together |
| **BERT** | Bidirectional Encoder Representations from Transformers (Google, 2018) |
| **[CLS], [SEP], [PAD], [MASK]** | special tokens: start, separator/end, filler, hidden word |
| **cosine similarity** | how alike two vectors are: 1 same direction, 0 unrelated |
| **cross-validation** | testing on each part of the data in turn, training on the rest |
| **embedding** | a vector that represents a token or a text |
| **encoder** | a network that reads and describes its input (BERT); a **decoder** writes (GPT) |
| **epoch** | one pass over all training data |
| **F1** | a score that combines precision and recall |
| **fine-tuning** | training a pre-trained model a little more, on your task |
| **GELU** | the smooth function inside the MLP |
| **gradient** | for each weight, the direction that reduces the loss |
| **head** (1) | the small layer on top that gives the answer for one task |
| **head** (2) | one of the 12 parallel attention calculations in a layer |
| **hidden states** | the output of each layer: 13 tables of tokens × 768 |
| **layer** | one step of the network; BERT-base has an embedding layer + 12 encoder layers |
| **LayerNorm** | rescales each vector to mean 0 and spread 1 |
| **learning rate** | the size of each training step |
| **logits** | raw scores before softmax |
| **loss** | one number for "how wrong" the model is |
| **MLM** | masked language model: guess hidden words |
| **MLP / feed-forward** | the 768 → 3,072 → 768 part of each layer |
| **NER** | named-entity recognition: finding names of people, places, … |
| **NLP** | natural language processing |
| **parameters / weights** | the learned numbers inside the model |
| **pipeline** | Hugging Face's easiest tool: task name + model name → answers |
| **pooling** | turning many token vectors into one (mean, or [CLS]) |
| **pre-training** | the first, big training on unlabelled text |
| **probe** | a simple classifier trained on one frozen layer |
| **residual connection** | adding a layer's input to its output (⊕) |
| **Sentence-BERT** | BERT trained so similar sentences get similar vectors |
| **softmax** | turns scores into probabilities |
| **tensor** | a multi-dimensional array (PyTorch's version of a NumPy array) |
| **token** | a word or a piece of a word |
| **tokenizer** | turns text into tokens and IDs |
| **Transformer** | the network design based on attention (2017) |
| **vocabulary** | the fixed list of tokens a model knows (30,522 in BERT) |
| **WordPiece** | BERT's method of cutting words into known pieces |
