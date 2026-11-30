<div align="center">

<img src="assets/hero.svg" width="100%" alt="Sentiment, from Raw Text to Transformers">

<br>

**[Overview](#-overview)** · **[Pipeline](#-the-pipeline)** · **[Data](#-data)** · **[Architecture](#-model-architecture)** · **[Results](#-results)** · **[Tokenization](#-beyond-word-level-tokenization)** · **[Attention](#-attention)** · **[Tech Stack](#-tech-stack)** · **[Roadmap](#-roadmap)**

<br>

<img src="assets/stats.svg" width="100%" alt="50,000 reviews, 85.26% test accuracy, 0.3759 test loss, 17x fewer embedding parameters">

</div>

<img src="assets/divider.svg" width="100%" alt="">

## ✨ Overview

A real-world **sentiment classifier in PyTorch**, built from the fundamentals up and growing toward Transformers, retrieval and LLM applications. The approach is **Pareto-focused**: learn what matters most for AI engineering, and skip outdated or overly theoretical detours.

| Stage | What it covers | Status |
|:--|:--|:--:|
| 🧱 Word-level NLP | Tokenizer, vocabulary, padding, LSTM classifier | ✅ Built |
| ⚡ Optimization | Top-20K vocabulary, parameter reduction | ✅ Built |
| 🧩 Subword tokenization | Why `<UNK>` hurts, BPE | 📘 Studied |
| 🎯 Attention | Q, K, V and weighted values | 🔄 Learning now |
| 🤖 Transformers → RAG → LLM apps | Pretrained models, fine-tuning, search | 🗺️ Planned |

<img src="assets/divider.svg" width="100%" alt="">

## 🌊 The Pipeline

<img src="assets/pipeline.svg" width="100%" alt="Nine-stage NLP pipeline from raw text to evaluation">

<img src="assets/divider.svg" width="100%" alt="">

## 📚 Data

**IMDb movie reviews**: 50,000 rows, two columns (`review`, `sentiment`), 25,000 positive and 25,000 negative. 418 duplicate reviews were found.

<img src="assets/data-split.svg" width="100%" alt="40,000 train, 5,000 validation, 5,000 test">

<img src="assets/encoding.svg" width="100%" alt="Tokens to IDs to padded sequence of length 592">

> [!IMPORTANT]
> **Vocabulary size ≠ sequence length.** Vocabulary size counts the *distinct token types*. Sequence length counts the *positions in one input*. Shrinking the vocabulary turns words into `<UNK>`, but never makes a review shorter.

| Tensor | Shape | dtype |
|:--|:--:|:--:|
| `X_train` / `X_val` / `X_test` | `[40000, 592]` / `[5000, 592]` / `[5000, 592]` | `int64` |
| `y_train` / `y_val` / `y_test` | `[40000, 1]` / `[5000, 1]` / `[5000, 1]` | `float32` |

<img src="assets/divider.svg" width="100%" alt="">

## 🧠 Model Architecture

<img src="assets/architecture.svg" width="100%" alt="Embedding, LSTM and linear layers with tensor shapes">

<img src="assets/lstm-unrolled.svg" width="100%" alt="LSTM unrolled over 592 time steps">

### Tensor journey

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#151F42','primaryTextColor':'#EEF2FF','primaryBorderColor':'#8B5CF6','lineColor':'#22D3EE','actorBkg':'#151F42','actorTextColor':'#EEF2FF','actorBorder':'#8B5CF6','signalColor':'#22D3EE','signalTextColor':'#8B5CF6','noteBkgColor':'#FBBF24','noteTextColor':'#0B1020'}}}%%
sequenceDiagram
    autonumber
    participant D as DataLoader
    participant E as Embedding
    participant L as LSTM
    participant F as Linear
    participant C as Loss
    D->>E: token IDs [64, 592]
    E->>L: vectors [64, 592, 128]
    L->>F: final hidden [64, 128]
    F->>C: logits [64, 1]
    D->>C: labels [64, 1]
    Note over C: BCEWithLogitsLoss, then backward and Adam step
```

### Parameter budget (Top-20K model)

| Layer | Formula | Parameters | Share |
|:--|:--|--:|--:|
| Embedding | 20,002 × 128 | 2,560,256 | 95.1% |
| LSTM | 4 × (128×128 + 128×128 + 2×128) | 132,096 | 4.9% |
| Linear | 128 + 1 | 129 | < 0.1% |
| **Total** | | **2,692,481** | **100%** |

<img src="assets/divider.svg" width="100%" alt="">

## 🔁 Training

<img src="assets/training-loop.svg" width="100%" alt="Forward, loss, backward, optimizer step">

| Setting | Value |
|:--|:--|
| Loss | `BCEWithLogitsLoss` (no sigmoid inside the model) |
| Optimizer | `Adam`, learning rate `0.001` |
| Batch size | `64` (`shuffle=True` for training only) |
| Epochs | `10` |
| Prediction rule | `logit > 0` → positive, else negative |

<img src="assets/divider.svg" width="100%" alt="">

## 📈 Results

<img src="assets/vocabulary.svg" width="100%" alt="Embedding parameters reduced from 43.6 million to 2.56 million">

<img src="assets/results.png" width="100%" alt="Validation and test accuracy and loss for both models">

| Model | Vocabulary | Val Acc | Val Loss | Test Acc | Test Loss |
|:--|--:|--:|--:|--:|--:|
| Original LSTM | 340,729 | 84.64% | 0.4616 | 85.10% | 0.4502 |
| 🏆 **Top-20K LSTM** | **20,002** | **85.26%** | **0.3846** | **85.26%** | **0.3759** |

<img src="assets/training-loss.png" width="100%" alt="Training loss curves over ten epochs">

### Reading the numbers

- **Loss is the clear win.** Test loss fell by about 16.5%, with far fewer parameters.
- **Accuracy is effectively a tie.** A 0.16-point gap on 5,000 reviews is 8 predictions, from single runs. Runs vary with initialization and shuffling.
- **Less memorization is the likely reason.** Higher training loss with lower validation and test loss is consistent with less overfitting.

<details>
<summary><b>📋 Epoch-by-epoch training loss</b></summary>

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Original | 0.6938 | 0.6908 | 0.6806 | 0.6655 | 0.6598 | 0.6104 | 0.4391 | 0.2909 | 0.1945 | 0.1210 |
| Top-20K | 0.6941 | 0.6911 | 0.6831 | 0.6688 | 0.6613 | 0.6586 | 0.5397 | 0.3719 | 0.3284 | 0.2413 |

</details>

<img src="assets/divider.svg" width="100%" alt="">

## 🚀 Code Walkthrough

```bash
pip install torch pandas scikit-learn
```

> For GPU training, install the CUDA build of PyTorch that matches your system. This project ran on PyTorch `2.14.1+cu126`.

<details open>
<summary><b>1 · Load and split</b></summary>

```python
import pandas as pd
import torch
from collections import Counter
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

df = pd.read_csv("path/to/imdb.csv")  # columns: review, sentiment
X = df["review"]
y = df["sentiment"].map({"positive": 1, "negative": 0})

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.1, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.1/0.9,
    stratify=y_train_val, random_state=42
)
```

</details>

<details>
<summary><b>2 · Tokenize, build the vocabulary, encode</b></summary>

```python
MAX_LEN = 592

def tokenize(series):
    return series.str.lower().str.split(" ")

train_tokens = tokenize(X_train)
word_count = Counter(w for review in train_tokens for w in review)  # train only

words_to_id = {"<PAD>": 0, "<UNK>": 1}
for index, (word, _) in enumerate(word_count.most_common(20000)):
    words_to_id[word] = index + 2

def encode(series):
    rows = []
    for tokens in tokenize(series):
        ids = [words_to_id.get(w, 1) for w in tokens[:MAX_LEN]]
        rows.append(ids + [0] * (MAX_LEN - len(ids)))
    return torch.tensor(rows, dtype=torch.long)

def to_labels(series):
    return torch.tensor(series.values, dtype=torch.float32).unsqueeze(1)
```

</details>

<details>
<summary><b>3 · Dataset and DataLoader</b></summary>

```python
class IMDBDATASET(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]

def make_loader(text, labels, shuffle=False):
    data = IMDBDATASET(encode(text), to_labels(labels))
    return DataLoader(data, batch_size=64, shuffle=shuffle)

train_loader = make_loader(X_train, y_train, shuffle=True)
val_loader = make_loader(X_val, y_val)
test_loader = make_loader(X_test, y_test)
```

</details>

<details>
<summary><b>4 · The model</b></summary>

```python
class SentimentLSTM(torch.nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = torch.nn.Embedding(num_embeddings=vocab_size, embedding_dim=128)
        self.lstm = torch.nn.LSTM(input_size=128, hidden_size=128, batch_first=True)
        self.linear = torch.nn.Linear(128, 1)

    def forward(self, x):
        embedded = self.embedding(x)
        output, (hidden, cell) = self.lstm(embedded)
        hidden = hidden.squeeze(0)
        return self.linear(hidden)
```

</details>

<details>
<summary><b>5 · Train and evaluate</b></summary>

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentimentLSTM(len(words_to_id)).to(device)
criterion = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(10):
    model.train()
    total = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(xb)
    print(f"epoch {epoch + 1}: {total / len(train_loader.dataset):.4f}")

@torch.no_grad()
def evaluate(loader):
    model.eval()
    total, correct = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total += criterion(logits, yb).item() * len(xb)
        correct += ((logits > 0).float() == yb).sum().item()
    n = len(loader.dataset)
    return total / n, correct / n

print("val ", evaluate(val_loader))
print("test", evaluate(test_loader))
```

</details>

> [!NOTE]
> The walkthrough condenses the project into one script. The split, dataset class and model follow the original code (the model takes `vocab_size` as an argument); helper functions and the training and evaluation loops are a reference implementation. Expect results to differ slightly between runs.

<img src="assets/divider.svg" width="100%" alt="">

## 🧩 Beyond Word-Level Tokenization

Splitting on spaces treats `movie`, `movie!`, `movie.` and `movie,` as different words, and leaves HTML debris behind (`/><br` appeared about **80,607** times). That is how the vocabulary reached **340,727** unique tokens.

<img src="assets/tokenization.svg" width="100%" alt="Word-level versus subword tokenization and BPE merges">

Subwords keep the embedding idea unchanged:

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#151F42','primaryTextColor':'#EEF2FF','primaryBorderColor':'#22D3EE','lineColor':'#8B5CF6'}}}%%
flowchart LR
    A(["unhappily"]) --> B["un · happy · ily"] --> C["IDs<br/>42 · 817 · 193"] --> D["Embedding"] --> E(["3 × 128"])
    E --> F(["batch of 32<br/>32 × 3 × 128"])
```

<img src="assets/divider.svg" width="100%" alt="">

## 🎯 Attention

An LSTM passes information along one step at a time. Attention lets every token **look directly** at every other token and decide what matters.

<img src="assets/attention.svg" width="100%" alt="The word excellent attending to service and but">

<img src="assets/qkv.svg" width="100%" alt="Query, Key, Value flow">

$$\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V$$

| Vector | Question it answers |
|:--:|:--|
| 🔵 **Query** | What information am I looking for? |
| 🟣 **Key** | How relevant am I to a particular query? |
| 🌸 **Value** | What information do I provide if selected? |

<img src="assets/divider.svg" width="100%" alt="">

## 🛠 Tech Stack

<img src="assets/tech-stack.svg" width="100%" alt="Layered technology stack">

<img src="assets/divider.svg" width="100%" alt="">

## 🔬 Known Limitations and Next Experiments

| Observation | Next experiment |
|:--|:--|
| The final hidden state is read after the padding. This may explain the near-`0.693` loss in early epochs. | Use `pack_padded_sequence` and `padding_idx=0` |
| 418 duplicate reviews were found; if kept, copies can cross splits. | Drop duplicates before splitting |
| Whitespace tokenizer keeps punctuation and HTML. | Clean HTML, then try a subword tokenizer |
| Single runs, no fixed training seed. | Set seeds and report mean ± std over several runs |
| Validation loss is well above final training loss. | Early stopping and dropout |

<img src="assets/divider.svg" width="100%" alt="">

## 🗺 Roadmap

<img src="assets/roadmap.svg" width="100%" alt="Roadmap from word-level LSTM to deployment">

**Deliberately deprioritized:** deep derivations, every historical RNN variant, in-depth character-level NLP, niche preprocessing tricks, and re-implementing every tokenizer from scratch.

<img src="assets/divider.svg" width="100%" alt="">

## 📁 README Assets

```text
.
├── README.md
└── assets/
    ├── hero · stats · divider                 (.svg)
    ├── pipeline · data-split · encoding       (.svg)
    ├── architecture · lstm-unrolled           (.svg)
    ├── training-loop · vocabulary             (.svg)
    ├── tokenization · attention · qkv         (.svg)
    ├── tech-stack · roadmap                   (.svg)
    └── training-loss · results                (.png)
```

<div align="center">

<br>

**Understand the pipeline well enough to build it, and to explain it.**

⭐ *Star the repo if it helped you learn something.*

</div>
