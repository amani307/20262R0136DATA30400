"""Print example instances for the report's case study. Everything is printed on YOUR machine only
(review text must not leave it: do not paste the output into any chat or LLM service).

Needs outputs/cands.npz, outputs/ce_val.npy (from predict.py / rerank_score.py) and the data files.
  python src/case_study.py --val 2000 --gamma 1.0 --n 3
Shows --n successes (true product ranked first) and --n failures (true product not in the final top 10),
with the product titles and ranks, and the reviews (first 220 characters each).
"""
import argparse
import numpy as np
from common import OUT_DIR, clean_review, load_data, split_train

ap = argparse.ArgumentParser()
ap.add_argument("--val", type=int, default=2000)
ap.add_argument("--gamma", type=float, default=0.0, help="0 = first-stage ranking only")
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

catalog, train, _ = load_data()
pid2idx = {p["item_id"]: i for i, p in enumerate(catalog)}
_, va = split_train(train, args.val)
c = np.load(OUT_DIR / "cands.npz")
vi, vs = c["val_idx"], c["val_score"]
zrow = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)
final = zrow(vs)
if args.gamma:
    final = final + args.gamma * zrow(np.load(OUT_DIR / "ce_val.npy"))
order = np.argsort(-final, axis=1)
ranked = np.take_along_axis(vi, order, axis=1)           # candidates in final order
gold = np.array([pid2idx[x["item_id"]] for x in va])
pos = np.where(ranked == gold[:, None], np.arange(ranked.shape[1]), 99).min(1)   # 0-based rank, 99 = not in top 30

def show(q, kind):
    inst, p = va[q], catalog[gold[q]]
    print("=" * 100)
    print(f"{kind} | validation query #{q} ({inst['query_id']}) | true product rank: "
          f"{pos[q] + 1 if pos[q] < 99 else 'not in top 30'}")
    print("TRUE :", p["item_id"], "|", (p.get("title") or "")[:110], "| store:", p.get("store"))
    if inst.get("category_path"):
        print("CATEGORY:", inst["category_path"])
    for k, idx in enumerate(ranked[q][:5], 1):
        mark = "  <-- true" if idx == gold[q] else ""
        print(f"  top{k}:", catalog[idx]["item_id"], "|", (catalog[idx].get("title") or "")[:100], mark)
    for j, r in enumerate(inst["reviews"], 1):
        print(f"  review {j} (rating {r.get('rating')}):", clean_review(r["text"])[:220])

rng = np.random.default_rng(args.seed)
succ = rng.permutation(np.where(pos == 0)[0])[:args.n]
fail = rng.permutation(np.where(pos >= 10)[0])[:args.n]
for q in succ: show(q, "SUCCESS")
for q in fail: show(q, "FAILURE")
