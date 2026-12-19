"""Zero-shot baselines for the report's results table (no training; each writes a Kaggle-format CSV).

  python src/baselines.py --methods bm25 tfidf      # CPU only
  python src/baselines.py --methods dense           # GPU: off-the-shelf e5-base-v2, no fine-tuning

Files: outputs/baselines/<method>/<studentID>_final.csv  (upload each to Kaggle to get its Recall@10).
"""
import argparse

import numpy as np
import pandas as pd

from common import OUT_DIR, STUDENT_ID, clean_review, load_data, set_seed, tfidf_doc

ap = argparse.ArgumentParser()
ap.add_argument("--methods", nargs="+", default=["bm25", "tfidf"], choices=["bm25", "tfidf", "dense"])
args = ap.parse_args()

set_seed()
catalog, train, test = load_data()
product_ids = [p["item_id"] for p in catalog]
queries = [" ".join(clean_review(r["text"]) for r in x["reviews"]) for x in test]


def save(name, top):
    sub = pd.DataFrame(
        [[test[i]["query_id"]] + [product_ids[j] for j in top[i]] for i in range(len(test))],
        columns=["query_id"] + [f"item_id_{k}" for k in range(1, 11)])
    assert sub.iloc[:, 1:].nunique(axis=1).eq(10).all()
    path = OUT_DIR / "baselines" / name / f"{STUDENT_ID}_final.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)
    print("saved", path, sub.shape, flush=True)


if "bm25" in args.methods:
    import bm25s
    docs = [((p.get("title") or "") + " ") * 3 + " ".join(filter(None, [p.get("store"), p.get("features"), p.get("description")]))
            for p in catalog]                                    # title repeated 3x (best BM25 variant)
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize(docs, show_progress=False))
    top = np.zeros((len(test), 10), dtype=np.int64)
    for i, q in enumerate(queries):
        res, _ = retriever.retrieve(bm25s.tokenize([q], show_progress=False), k=10, show_progress=False)
        top[i] = res[0]
    save("bm25", top)

if "tfidf" in args.methods:
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english", dtype=np.float32)
    Dm = vec.fit_transform([tfidf_doc(p) for p in catalog])
    Xt = vec.transform(queries)
    top = np.zeros((len(test), 10), dtype=np.int64)
    for s in range(0, len(test), 1000):
        S = (Xt[s:s + 1000] @ Dm.T).toarray()
        part = np.argpartition(-S, 10, axis=1)[:, :10]
        top[s:s + 1000] = np.take_along_axis(part, np.argsort(-np.take_along_axis(S, part, 1), axis=1), 1)
    save("tfidf", top)

if "dense" in args.methods:
    import torch
    from sentence_transformers import SentenceTransformer
    from common import BASE_MODEL, doc_text, embed, q_text
    model = SentenceTransformer(BASE_MODEL, device="cuda")       # off-the-shelf, never fine-tuned
    D = torch.tensor(embed(model, [doc_text(p) for p in catalog], 256)).cuda().half()
    Q = embed(model, [q_text(x) for x in test], 384)
    top = np.concatenate([(torch.tensor(Q[s:s + 1000]).cuda().half() @ D.T).topk(10, dim=1).indices.cpu().numpy()
                          for s in range(0, len(test), 1000)])
    save("dense_zeroshot_e5", top)
