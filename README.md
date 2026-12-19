# DATA304 Final Project: Which Product Are These Reviews About?

Given 5 reviews of one unknown product, return 10 product IDs from a 50,000-product catalog (metric: Recall@10).

## Method (final solution)

1. **Round-1 retriever.** `intfloat/e5-base-v2` fine-tuned as a bi-encoder with an InfoNCE loss (in-batch negatives + one TF-IDF hard negative per query, temperature 0.05, 2 epochs, lr 2e-5, bf16). Queries are 2-5 randomly sampled reviews (augmentation) at train time and all 5 reviews at test time.
2. **Round-2 retriever.** Trained again from the base model, with an additional hard negative mined from the round-1 model.
3. **Ranking.** Z-scored cosine scores of the two models are averaged (a = 0.5) and a TF-IDF cosine term (w = 0.05) is added. A hubness correction over all (unlabeled) test queries then reduces the score of products that rank high for many queries. The top 10 products form the prediction.

No external LLM API and no external data are used. Seeds are fixed to 42 (Python, NumPy, PyTorch).

## Results (Kaggle public leaderboard, Recall@10)

| Method | Recall@10 |
|---|---|
| BM25 + zero-shot MiniLM dense + TF-IDF (RRF) | about 0.44 |
| Fine-tuned e5-base (round 1), cosine | 0.664 |
| + TF-IDF hybrid | 0.717 |
| Round-1 + round-2 models + TF-IDF | 0.735 |
| + hubness correction (T=0.5, lam=0.5) | 0.751 |

The exploratory notebook (BM25, TF-IDF, zero-shot dense, RRF experiments) is `DATA304_Final_Project.ipynb`.

## Reproduce

Environment: AWS SageMaker, 1x NVIDIA L4 (24 GB), `conda_pytorch` kernel, Python 3.10.

```bash
pip install -r requirements.txt
# put catalog.json, train_gold.json, test_queries.json into ./data/
bash run_all.sh                 # trains on all 20,000 labeled queries, writes outputs/2024320307_final.csv
```

Other modes:

```bash
VAL=2000 bash run_all.sh        # hold out 2,000 queries, print validation Recall@10, grid-search (a, w)
SKIP_TRAIN=1 bash run_all.sh    # skip training; needs models/round1 and models/round2 (link below)
```

Pipeline steps (see `run_all.sh`): `mine_tfidf_negatives.py` -> `finetune.py --round 1` -> `mine_model_negatives.py` -> `finetune.py --round 2` -> `predict.py`.

Trained checkpoints (too large for GitHub): **https://drive.google.com/file/d/1FVeZr1IzhKOvGm_rUhGWkHK7KYsx3sCm/view?usp=sharing**. Download and unzip so that `models/round1` and `models/round2` exist.

Note: GPU kernels are not bit-wise deterministic, so a fresh run can differ from the submitted file by a small amount even with fixed seeds.
