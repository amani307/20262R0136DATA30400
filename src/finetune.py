"""Fine-tune e5-base-v2 with a contrastive (InfoNCE) loss.

Round 1: one TF-IDF hard negative per query.
Round 2: TF-IDF negative + one negative mined from the round-1 model (hn_model.npy).
Usage: python src/finetune.py --round 1|2 --val 2000|0
"""
import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from common import (BASE_MODEL, MODEL_DIR, OUT_DIR, doc_text, enc, load_data,
                    q_text, set_seed, split_train)

ap = argparse.ArgumentParser()
ap.add_argument("--round", type=int, choices=[1, 2], required=True)
ap.add_argument("--val", type=int, default=0)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--tau", type=float, default=0.05)
args = ap.parse_args()

set_seed()
catalog, train, _ = load_data()
product_ids = [p["item_id"] for p in catalog]
pid2idx = {p: i for i, p in enumerate(product_ids)}
tr, _ = split_train(train, args.val)
hn_tfidf = np.load(OUT_DIR / "hn_tfidf.npy")
hn_model = np.load(OUT_DIR / "hn_model.npy") if args.round == 2 else None


def neg_tfidf(i):
    return int(random.choice([c for c in hn_tfidf[i] if product_ids[int(c)] != train[i]["item_id"]]))


def neg_model(i):  # skip the 2 closest non-gold hits: possible duplicate listings of the true product
    return int(random.choice(hn_model[i][2:]))


model = SentenceTransformer(BASE_MODEL, device="cuda")      # always start from the base model
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
BS = args.bs
model.train()
for ep in range(args.epochs):
    order = np.random.permutation(len(tr))
    run = 0.0
    for step, s in enumerate(range(0, len(order) - BS + 1, BS)):
        b = order[s:s + BS]
        qs = [q_text(tr[i], k=random.randint(2, 5)) for i in b]          # random 2-5 of the 5 reviews
        docs = [doc_text(catalog[pid2idx[tr[i]["item_id"]]]) for i in b]
        docs += [doc_text(catalog[neg_tfidf(i)]) for i in b]
        if args.round == 2:
            docs += [doc_text(catalog[neg_model(i)]) for i in b]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = enc(model, qs, 384)
            d = enc(model, docs, 256)
        loss = F.cross_entropy((q @ d.T).float() / args.tau, torch.arange(BS).cuda())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        run += loss.item()
        if step % 50 == 0:
            print(f"round{args.round} ep{ep} step{step} loss {run / (step + 1):.4f}", flush=True)
    model.save(str(MODEL_DIR / f"round{args.round}"))
    print("saved round", args.round, "epoch", ep, flush=True)
