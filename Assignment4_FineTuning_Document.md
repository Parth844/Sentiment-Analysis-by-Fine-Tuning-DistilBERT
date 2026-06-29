# Assignment 4 – Fine Tuning
## Project Document

---

### 1. Use Case

**Sentiment Analysis of Movie Reviews.**

Businesses receive large volumes of free-text customer feedback (reviews, comments,
support messages). Manually reading and classifying each one is slow and inconsistent.
Our use case is to **automatically classify a piece of text as expressing a *positive*
or *negative* sentiment**.

A general-purpose pre-trained language model understands English well but is *not*
tuned for this specific task. By **fine-tuning** it on labelled review data, we adapt
its existing language knowledge to our narrow classification problem — achieving high
accuracy with a small amount of training, instead of training a model from scratch.

**Why fine-tuning (and not training from scratch?)**
- Pre-trained transformers already understand grammar, context, and word meaning.
- We only need to teach the *task* (sentiment → label), not the *language*.
- Requires far less data, compute, and time, and gives much better accuracy.

---

### 2. Dataset

**IMDB Movie Reviews dataset** (`imdb` on the Hugging Face Hub).

| Property | Detail |
|----------|--------|
| Source | Stanford AI Lab / Hugging Face `datasets` |
| Size | 50,000 reviews (25k train / 25k test) |
| Labels | Binary — `0 = negative`, `1 = positive` (perfectly balanced) |
| Type | Free-text English movie reviews |

**Subset used:** To keep training fast on a free Colab GPU, we sample a balanced
subset (e.g. 3,000 train / 1,000 test). The full dataset can be used by changing one
variable in the notebook.

**Preprocessing steps:**
1. Load the dataset and take a balanced, shuffled subset.
2. **Tokenize** the text with the model's tokenizer (truncation + padding, `max_length=256`).
3. Convert to PyTorch tensors via the 🤗 `Trainer` data pipeline.

---

### 3. Model

**DistilBERT** — `distilbert-base-uncased`.

| Property | Detail |
|----------|--------|
| Architecture | Transformer encoder (distilled version of BERT) |
| Parameters | ~66 million (40% smaller than BERT, ~60% faster) |
| Head | `AutoModelForSequenceClassification` with 2 output labels |
| Why this model | Small enough to fine-tune on a free Colab GPU, yet retains ~97% of BERT's accuracy |

We load the pre-trained weights and attach a new classification head, then fine-tune
on our sentiment data.

---

### 4. Technique

**Supervised full fine-tuning** using the Hugging Face `Trainer` API.

- All layers of DistilBERT are updated during training (simplest, most reliable approach).
- Loss: Cross-Entropy (handled internally by `AutoModelForSequenceClassification`).
- Optimizer: AdamW with linear learning-rate warm-up/decay (Trainer default).

**Key hyperparameters:**

| Hyperparameter | Value |
|----------------|-------|
| Learning rate | 2e-5 |
| Epochs | 2 |
| Batch size | 16 |
| Max sequence length | 256 |
| Weight decay | 0.01 |
| Evaluation | Once per epoch |

> *Note:* The notebook also mentions **LoRA / PEFT** as a parameter-efficient
> alternative. Full fine-tuning was chosen as the simplest reliable technique for this task.

---

### 5. Evaluation Metrics

Because the dataset is balanced and the task is binary classification, we report:

| Metric | What it measures |
|--------|------------------|
| **Accuracy** | Fraction of reviews classified correctly |
| **Precision** | Of those predicted positive, how many were truly positive |
| **Recall** | Of all truly positive reviews, how many we caught |
| **F1-score** | Harmonic mean of precision & recall (balanced single number) |
| **Confusion matrix** | Breakdown of correct vs. incorrect predictions per class |

---

### 6. Results

Results obtained on the 1,000-review balanced test set (512 negative / 488 positive),
after 2 epochs of fine-tuning on a 3,000-review subset:

| Metric | Before fine-tuning (baseline) | After fine-tuning |
|--------|-------------------------------|-------------------|
| Accuracy | ~0.50 (random) | **0.8750** |
| Precision | – | 0.8580 |
| Recall | – | 0.8914 |
| F1-score | – | 0.8744 |

**Training/validation loss (epoch 2):** train loss 0.2156, validation loss 0.3197.

**Per-class classification report:**

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| NEGATIVE | 0.89 | 0.86 | 0.88 | 512 |
| POSITIVE | 0.86 | 0.89 | 0.87 | 488 |
| **Accuracy** | | | **0.88** | 1000 |
| Macro avg | 0.88 | 0.88 | 0.87 | 1000 |
| Weighted avg | 0.88 | 0.88 | 0.88 | 1000 |

**Observations:**
- The pre-trained model alone cannot classify sentiment (≈ random guessing).
- After only 2 epochs of fine-tuning, accuracy rises to **87.5%** (F1 = 0.874).
- Precision and recall are well balanced across both classes (0.86–0.89), so the model
  is **not biased** toward either label.
- The modest gap between training loss (0.22) and validation loss (0.32) indicates the
  model generalises well, with no significant overfitting.
- Accuracy can be pushed higher (≈0.92+) by increasing `N_TRAIN`/`N_TEST` toward the
  full 25,000-review dataset and training for more epochs.

**Conclusion:** Fine-tuning a small pre-trained transformer (DistilBERT) on a modest,
labelled dataset produces a high-accuracy sentiment classifier quickly and cheaply,
demonstrating the power of transfer learning over training from scratch.

---

### 7. How to Reproduce
1. Open `Assignment4_FineTuning.ipynb` in Google Colab.
2. `Runtime → Change runtime type → GPU`.
3. `Runtime → Run all`.
4. Copy the printed metrics into the **Results** table above.
