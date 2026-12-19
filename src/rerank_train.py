"""Step 6: train a cross-encoder reranker.

Input  : (5 cleaned reviews, product text) read together by one transformer (BERT-base, e5-base-v2 weights).
Loss   : listwise softmax cross-entropy over a group = 1 true product + (group-1) hard negatives
         (half mined by the round-1 bi-encoder, half by TF-IDF; the 2 closest bi-encoder hits are skipped
         because they may be duplicate listings of the true product).
Usage  : python src/rerank_train.py --val 2000
"""
import argparse
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from common import DEVICE, MODEL_DIR, OUT_DIR, RERANK_BASE, ce_doc, ce_query, load_data, set_seed, split_train

ap = argparse.ArgumentParser()
ap.add_argument("--val", type=int, default=0)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--qbs", type=int, default=4, help="queries per step")
ap.add_argument("--group", type=int, default=8, help="1 positive + (group-1) negatives per query")
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--max_steps", type=int, default=0, help="debug: stop early")
ap.add_argument("--ckpt", action="store_true", help="gradient checkpointing (use if CUDA out of memory)")
args = ap.parse_args()

set_seed()
catalog, train, _ = load_data()
pid2idx = {p["item_id"]: i for i, p in enumerate(catalog)}
tr, _ = split_train(train, args.val)             # tr is a prefix of train, so indices line up with hn_*
hn_tfidf = np.load(OUT_DIR / "hn_tfidf.npy")
hn_model = np.load(OUT_DIR / "hn_model.npy")
docs = [ce_doc(p) for p in catalog]
qtxt = [ce_query(x) for x in train]

tok = AutoTokenizer.from_pretrained(RERANK_BASE)
model = AutoModelForSequenceClassification.from_pretrained(RERANK_BASE, num_labels=1).to(DEVICE)
if args.ckpt:
    model.gradient_checkpointing_enable()
model.train()


def sample_negs(i, k):
    gold = pid2idx[train[i]["item_id"]]
    pool_m = [int(c) for c in hn_model[i][2:] if int(c) != gold]
    pool_t = [int(c) for c in hn_tfidf[i] if int(c) != gold]
    negs = random.sample(pool_m, min((k + 1) // 2, len(pool_m)))
    rest = [c for c in pool_t if c not in negs]
    return negs + random.sample(rest, k - len(negs))


G, QBS = args.group, args.qbs
steps_per_epoch = len(tr) // QBS
total = steps_per_epoch * args.epochs
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, int(0.05 * total), total)
target = torch.zeros(QBS, dtype=torch.long, device=DEVICE)      # the true product is always index 0
t0, run, n = time.time(), 0.0, 0
for ep in range(args.epochs):
    order = np.random.permutation(len(tr))
    for step in range(steps_per_epoch):
        b = order[step * QBS:(step + 1) * QBS]
        qa, pb = [], []
        for i in b:
            for c in [pid2idx[train[i]["item_id"]]] + sample_negs(i, G - 1):
                qa.append(qtxt[i]); pb.append(docs[c])
        enc = tok(qa, pb, truncation="longest_first", max_length=args.max_len,
                  padding=True, return_tensors="pt").to(DEVICE)
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            logits = model(**enc).logits.squeeze(-1)
        loss = F.cross_entropy(logits.float().view(QBS, G), target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        run += loss.item(); n += 1
        gstep = ep * steps_per_epoch + step + 1
        if gstep % 100 == 0 or gstep == 1:
            el = time.time() - t0
            print(f"ep{ep} step {gstep}/{total} loss {run / n:.4f} | {el / 60:.1f} min elapsed, "
                  f"~{el / gstep * (total - gstep) / 60:.0f} min left", flush=True)
            run, n = 0.0, 0
        if args.max_steps and gstep >= args.max_steps:
            break
    model.save_pretrained(MODEL_DIR / "reranker"); tok.save_pretrained(MODEL_DIR / "reranker")
    print("saved reranker after epoch", ep, flush=True)
    if args.max_steps:
        break
