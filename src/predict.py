"""Step 5: final ranking = z-scored average of the round-1 and round-2 dense scores
(weights 1-a and a) plus a small TF-IDF term (weight w). Writes the Kaggle CSV.

--val N > 0 : models were trained without the last N training queries; grid-search (a, w) on them.
--val 0     : use the fixed values a=0.5, w=0.05 chosen on the validation run.

Hubness correction (test time, uses only the unlabeled test reviews): each product's score is reduced by
lam * log-sum-exp over all test queries of its (temperature-scaled) scores, so products that score high for
many queries ("hubs") stop crowding other queries' top 10. lam=0 disables it.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from common import (MODEL_DIR, OUT_DIR, STUDENT_ID, doc_text, embed, load_data,
                    q_text, qtext_plain, set_seed, split_train, tfidf_doc)

ap = argparse.ArgumentParser()
ap.add_argument("--val", type=int, default=0)
ap.add_argument("--a", type=float, default=0.5)
ap.add_argument("--w", type=float, default=0.05)
ap.add_argument("--hub_T", type=float, default=0.5)     # temperature of the hubness correction
ap.add_argument("--hub_lam", type=float, default=0.5)   # strength of the hubness correction (0 = off)
args = ap.parse_args()

set_seed()
catalog, train, test = load_data()
product_ids = [p["item_id"] for p in catalog]
pid2idx = {p: i for i, p in enumerate(product_ids)}
_, va = split_train(train, args.val)


def encode_all(name):
    model = SentenceTransformer(str(MODEL_DIR / name), device="cuda")
    D = embed(model, [doc_text(p) for p in catalog], 256)
    Qv = embed(model, [q_text(x) for x in va], 384) if va else None
    Qt = embed(model, [q_text(x) for x in test], 384)
    del model
    torch.cuda.empty_cache()
    return D, Qv, Qt


D1, Qv1, Qt1 = encode_all("round1")
D2, Qv2, Qt2 = encode_all("round2")

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english", dtype=np.float32)
Dm = vec.fit_transform([tfidf_doc(p) for p in catalog])

g = lambda x: torch.tensor(x).cuda().half()
zs = lambda S: (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True)
D1g, D2g = g(D1), g(D2)


def scores(Q1, Q2, insts, a, w):
    Z = (1 - a) * zs((g(Q1) @ D1g.T).float()) + a * zs((g(Q2) @ D2g.T).float())
    if w:
        X = vec.transform([qtext_plain(x) for x in insts])
        Z = Z + w * zs(torch.tensor((X @ Dm.T).toarray()).cuda().float())
    return Z


a, w = args.a, args.w
if va:
    gold = torch.tensor([pid2idx[x["item_id"]] for x in va]).cuda()
    S1 = zs((g(Qv1) @ D1g.T).float())
    S2 = zs((g(Qv2) @ D2g.T).float())
    Tv = zs(torch.tensor((vec.transform([qtext_plain(x) for x in va]) @ Dm.T).toarray()).cuda().float())
    r10 = lambda S: (S.topk(10, dim=1).indices == gold[:, None]).any(1).float().mean().item()
    best = (0, a, w)
    for aa in (0, 0.5, 1.0):
        for ww in (0, 0.05, 0.1, 0.15, 0.2):
            r = r10((1 - aa) * S1 + aa * S2 + ww * Tv)
            print(f"a={aa} w={ww}: val Recall@10 {r:.4f}")
            if r > best[0]:
                best = (r, aa, ww)
    print("BEST", best)
    _, a, w = best
    del S1, S2, Tv
    torch.cuda.empty_cache()

K = 30                                       # candidates kept for the reranker
cands = {}
if va:                                       # validation candidates (no hubness correction: too few queries)
    vi, vs = [], []
    for s in range(0, len(va), 1000):
        v, i = scores(Qv1[s:s + 1000], Qv2[s:s + 1000], va[s:s + 1000], a, w).topk(K, dim=1)
        vi.append(i.cpu()); vs.append(v.float().cpu())
    cands["val_idx"] = torch.cat(vi).numpy(); cands["val_score"] = torch.cat(vs).numpy()

T, lam = args.hub_T, args.hub_lam
col = torch.full((len(catalog),), -1e9, device="cuda")
if lam:
    for s in range(0, len(test), 1000):      # pass 1: how attractive is each product over all test queries
        Z = scores(Qt1[s:s + 1000], Qt2[s:s + 1000], test[s:s + 1000], a, w)
        col = torch.logaddexp(col, (Z / T).logsumexp(0))
ti, ts = [], []
for s in range(0, len(test), 1000):          # pass 2: rank with the hub penalty
    Z = scores(Qt1[s:s + 1000], Qt2[s:s + 1000], test[s:s + 1000], a, w)
    Z = Z / T - lam * col if lam else Z
    v, i = Z.topk(K, dim=1)
    ti.append(i.cpu()); ts.append(v.float().cpu())
cands["test_idx"] = torch.cat(ti).numpy(); cands["test_score"] = torch.cat(ts).numpy()
np.savez(OUT_DIR / "cands.npz", **cands)
top = cands["test_idx"][:, :10]

sub = pd.DataFrame(
    [[test[i]["query_id"]] + [product_ids[j] for j in top[i]] for i in range(len(test))],
    columns=["query_id"] + [f"item_id_{k}" for k in range(1, 11)])
assert sub.iloc[:, 1:].nunique(axis=1).eq(10).all()
path = OUT_DIR / f"{STUDENT_ID}_final.csv"
sub.to_csv(path, index=False)
print("saved", path, sub.shape, f"(a={a}, w={w}, hub_T={T}, hub_lam={lam})")
