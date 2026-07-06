# TuneRank : Optimizer Benchmarking for Music Recommender Systems

A controlled comparison of **6 stochastic optimizers** (SGD, SGD+Momentum, Adagrad, RMSprop, Adam, FTRL) across **4 collaborative-filtering architectures** (MF-BPR, BPR-MF, NCF, LightGCN), trained on implicit listening feedback from **Last.fm**. 

## Dataset

**LastFM HetRec 2011**, from the [2nd International Workshop on Information Heterogeneity and Fusion in Recommender Systems](https://grouplens.org/datasets/hetrec-2011/) (GroupLens).

The notebook downloads it automatically, no manual setup needed:

```python
url = "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip"
```

Raw data: 1,892 users, 17,632 artists, 92,834 listening records (`user_artists.dat`). After filtering (≥5 interactions per user/item, implicit binarization, leave-one-out split with 99 negative samples per test user): **1,859 users, 2,823 items, 71,355 interactions, 98.64% sparse**.

## Repository structure

```
tunerank/
├── README.md
├── optimization_projet4_option2.ipynb   # full pipeline: data → models → training → eval → demo
└── models/
    ├── MF-BPR_checkpoint.pt              # full training checkpoint (model + optimizer state)
    ├── MF-BPR_weights.pt                 # model weights only (state_dict), for inference
    ├── BPR-MF_checkpoint.pt
    ├── BPR-MF_weights.pt
    ├── NCF_checkpoint.pt
    ├── NCF_weights.pt
    ├── LightGCN_checkpoint.pt
    ├── LightGCN_weights.pt
    ├── mappings.json                     # user2idx / item2idx (human-readable)
    └── mappings.pkl                      # same mappings, pickled (used by the notebook's demo cells)
```

One saved model per architecture — the best-performing optimizer for that architecture (per the results below), not all 24 model×optimizer combinations trained during the sweep in the notebook.

| File pair | Architecture | Best optimizer used |
|---|---|---|
| `MF-BPR_*` | Matrix Factorization + BPR loss (with bias terms) | Adam |
| `BPR-MF_*` | Pure BPR Matrix Factorization (no bias) | Adagrad |
| `NCF_*` | Neural Collaborative Filtering | RMSprop |
| `LightGCN_*` | Graph Convolutional recommender | Adagrad |

`checkpoint.pt` vs `weights.pt`: the checkpoint is the fuller artifact (typically model state + optimizer state, useful if you want to resume training); the weights file is the lean `state_dict()` you'd load for inference only. `mappings.pkl`/`mappings.json` hold the `user2idx`/`item2idx` re-indexing used at training time — you need these to translate real Last.fm user/artist IDs to the model's internal indices.

## What the notebook actually does

| Section | Contents |
|---|---|
| Setup & data | Installs deps, downloads LastFM HetRec 2011, binarizes/filters/re-indexes |
| Split & metrics | Leave-one-out split + 99 negatives per test user; Precision/Recall/NDCG/HitRate@10 |
| Models | `MatrixFactorization` (MF-BPR), `BPRMF`, `NCF`, `LightGCN` |
| Optimizers | SGD, SGD+Momentum, Adagrad, RMSprop, Adam, FTRL (via `pytorch-optimizer`) |
| Full grid | Trains all **4 models × 6 optimizers = 24 combinations**, 60 epochs each, early stopping (patience=10) |
| FTRL diagnostics | Isolated re-runs confirming FTRL's weight collapse (flat loss at 0.693 across all 4 models) |
| Analysis | Results table, convergence curves, NDCG bar charts, training-time cost, cold-start generalization, learning-rate sensitivity sweep |
| Recommendation demo | Loads the 4 trained models and prints top-10 recommendations per user, with cross-model overlap analysis |

## Results (best optimizer per architecture)

| Model | Best Optimizer | NDCG@10 | Recall@10 / HitRate@10 | Train Time |
|---|---|---|---|---|
| LightGCN | Adagrad | 0.5579 | 0.8015 | 387s |
| NCF | RMSprop | 0.5567 | 0.7961 | 220s |
| MF-BPR | Adam | 0.4278 | 0.6600 | 198s |
| BPR-MF | Adagrad | 0.3533 | 0.5455 | 186s |

Adaptive optimizers (Adam/Adagrad/RMSprop) beat SGD-family optimizers by 2–5× on NDCG@10 across every architecture. FTRL never learns on any of the four architectures — its L1 sparsification zeroes out dense embeddings, collapsing training to the random-guess baseline.

## Loading a saved model for inference

```python
import torch, pickle

with open("models/mappings.pkl", "rb") as f:
    mappings = pickle.load(f)
user2idx, item2idx = mappings["user2idx"], mappings["item2idx"]

# Example: LightGCN
from_scratch_model = LightGCN(n_users=len(user2idx), n_items=len(item2idx), emb_dim=64, n_layers=3)
state = torch.load("models/LightGCN_weights.pt", map_location="cpu")
from_scratch_model.load_state_dict(state)
from_scratch_model.eval()
```

(Model class definitions — `MatrixFactorization`, `BPRMF`, `NCF`, `LightGCN` — are in the notebook's model cells; copy them into a `.py` file if you want to load weights outside the notebook.)

## Requirements

```
torch
torchvision
numpy
pandas
scikit-learn
matplotlib
seaborn
requests
tqdm
pytorch-optimizer   # provides the FTRL implementation used in the sweep
```

## Running it

1. Run the setup/download/preprocessing cells — no manual dataset placement needed.
2. Run the model, metric, and dataset cells to define the four architectures.
3. Run the full grid-search cell to train all 24 model×optimizer combinations (this is the long step).
4. Run the analysis cells for the results table, convergence plots, and cost/generalization breakdowns.
5. Run the recommendation-demo cells to generate and compare top-10 recommendations across models, using the saved weights/mappings in `models/`.