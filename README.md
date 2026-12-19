# DATA304 Final Project: Which Product Are These Reviews About?

Student ID: 2024320307. Given 5 reviews of one unknown product, return 10 product IDs from a 50,000-product catalog (metric: Recall@10).

## Method (final solution)

1. **Round-1 retriever.** `intfloat/e5-base-v2` fine-tuned as a bi-encoder with an InfoNCE loss (in-batch negatives + one TF-IDF hard negative per query, temperature 0.05, 2 epochs, lr 2e-5, bf16). Queries are 2-5 randomly sampled reviews (augmentation) at train time and all 5 reviews at test time.
2. **Round-2 retriever.** Trained again from the base model, with an additional hard negative mined from the round-1 model.
3. **First-stage ranking.** Z-scored cosine scores of the two models are averaged (a = 0.5) and a TF-IDF cosine term (w = 0.05) is added. A hubness correction over all (unlabeled) test queries then lowers the score of products that rank high for many queries (T = 0.5, lambda = 0.5). The top 30 products per query are kept.
4. **Cross-encoder reranker.** A cross-encoder (initialised from e5-base-v2, 512 tokens, listwise softmax loss over 1 positive + 7 negatives mined from the first stage) rescores the top 30. Final score = z(first stage) + gamma * z(cross-encoder), with gamma = 0.5. The top 10 form the prediction.

No external LLM API and no external data are used. Only the provided data is used. Seeds are fixed to 42 (Python, NumPy, PyTorch).

## Results (Kaggle public leaderboard, Recall@10)

| Method | Recall@10 |
|---|---|
| BM25 (title x3) | 0.393 |
| TF-IDF | 0.496 |
| Dense e5-base-v2, zero-shot | 0.530 |
| Fine-tuned e5-base (round 1), cosine | 0.664 |
| + TF-IDF hybrid | 0.717 |
| Round-1 + round-2 models + TF-IDF | 0.735 |
| + hubness correction (T=0.5, lambda=0.5) | 0.751 |
| + cross-encoder reranker, gamma = 2 | 0.739 |
| + cross-encoder reranker, gamma = 1 | 0.753 |
| **+ cross-encoder reranker, gamma = 0.5 (final submission)** | **0.759** |

The baselines are produced by `src/baselines.py`. The exploratory notebook is `DATA304_Final_Project.ipynb`. `src/case_study.py` prints success/failure examples locally.

## Reproduce

Environment: AWS SageMaker, 1x NVIDIA L4 (24 GB), conda `pytorch` environment, Python 3.10.

```bash
pip install -r requirements.txt
# put catalog.json, train_gold.json, test_queries.json into ./data/
bash run_all.sh        # writes outputs/2024320307_final.csv (the submitted file)
```

`run_all.sh` holds out the last 2,000 labeled queries for validation (`VAL=2000`, default), trains on the other 18,000, and uses gamma = 0.5. Roughly 2.5 GPU hours for the two bi-encoders, 35 minutes for the reranker, plus scoring.

Skip training and use the released checkpoints:

```bash
SKIP_TRAIN=1 bash run_all.sh     # needs models/round1, models/round2 and models/reranker
```

Pipeline steps (see `run_all.sh`): `mine_tfidf_negatives.py` -> `finetune.py --round 1` -> `mine_model_negatives.py` -> `finetune.py --round 2` -> `predict.py` -> `rerank_train.py` -> `rerank_score.py` -> `blend.py`.

Trained checkpoints (too large for GitHub): **https://drive.google.com/file/d/1FVeZr1IzhKOvGm_rUhGWkHK7KYsx3sCm/view?usp=sharing**. Download `model_weights.zip` and unzip it inside `models/` so that `models/round1`, `models/round2` and `models/reranker` exist.

The submitted file is also in the repo root as `2024320307_final.csv`.

Note: GPU kernels are not bit-wise deterministic, so a fresh run can differ from the submitted file by a small amount even with fixed seeds.
