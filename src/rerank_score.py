"""Step 7: score the top-30 candidates of every validation / test query with the cross-encoder.
Reads outputs/cands.npz (written by predict.py), writes outputs/ce_val.npy and outputs/ce_test.npy.
Existing outputs are reused (delete them to recompute)."""
import argparse
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import DEVICE, MODEL_DIR, OUT_DIR, ce_doc, ce_query, load_data, set_seed, split_train

ap = argparse.ArgumentParser()
ap.add_argument("--val", type=int, default=0)
ap.add_argument("--bs", type=int, default=96)
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--limit", type=int, default=0, help="debug: only the first N queries")
args = ap.parse_args()

set_seed()
catalog, train, test = load_data()
_, va = split_train(train, args.val)
docs = [ce_doc(p) for p in catalog]
cands = np.load(OUT_DIR / "cands.npz")
tok = AutoTokenizer.from_pretrained(MODEL_DIR / "reranker")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR / "reranker").to(DEVICE).eval()


@torch.no_grad()
def score(insts, idx, tag):
    if args.limit:
        insts, idx = insts[:args.limit], idx[:args.limit]
    n, K = idx.shape
    qtxt = [ce_query(x) for x in insts]
    pairs = [(q, int(c)) for q in range(n) for c in idx[q]]
    out = np.zeros(len(pairs), dtype=np.float32)
    t0 = time.time()
    for k, s in enumerate(range(0, len(pairs), args.bs)):
        chunk = pairs[s:s + args.bs]
        enc = tok([qtxt[q] for q, _ in chunk], [docs[c] for _, c in chunk], truncation="longest_first",
                  max_length=args.max_len, padding=True, return_tensors="pt").to(DEVICE)
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            out[s:s + len(chunk)] = model(**enc).logits.squeeze(-1).float().cpu().numpy()
        if k % 200 == 0:
            el = time.time() - t0
            done = s + len(chunk)
            print(f"{tag}: {done}/{len(pairs)} pairs, {el / 60:.1f} min elapsed, "
                  f"~{el / done * (len(pairs) - done) / 60:.0f} min left", flush=True)
    return out.reshape(n, K)


if args.val and "val_idx" in cands.files:
    path = OUT_DIR / "ce_val.npy"
    if not path.exists():
        np.save(path, score(va, cands["val_idx"], "val"))
    print("val scores ready", flush=True)
path = OUT_DIR / "ce_test.npy"
if not path.exists():
    np.save(path, score(test, cands["test_idx"], "test"))
print("test scores ready")
