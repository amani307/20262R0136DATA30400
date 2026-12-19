#!/usr/bin/env bash
# Reproduces the submission (outputs/2024320307_final.csv).
#   bash run_all.sh                 -> full pipeline, 2,000 labeled queries held out (validation picks a, w, gamma)
#   VAL=0 GAMMA=1 bash run_all.sh   -> train on all 20,000 queries; gamma must then be given
#   SKIP_TRAIN=1 bash run_all.sh    -> reuse models/round1, models/round2 and models/reranker (see README)
set -euo pipefail
cd "$(dirname "$0")"
VAL="${VAL:-2000}"
export PYTHONHASHSEED=42

if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  python src/mine_tfidf_negatives.py
  python src/finetune.py --round 1 --val "$VAL"
  python src/mine_model_negatives.py
  python src/finetune.py --round 2 --val "$VAL"
fi
python src/predict.py --val "$VAL"                 # bi-encoders + TF-IDF + hubness correction, top-30 candidates
if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  python src/rerank_train.py --val "$VAL"          # cross-encoder reranker
fi
python src/rerank_score.py --val "$VAL"
if [ "$VAL" = "0" ]; then
  python src/blend.py --val 0 --gamma "${GAMMA:?set GAMMA when VAL=0}"
else
  python src/blend.py --val "$VAL" --gamma "${GAMMA:-0.5}"
fi
