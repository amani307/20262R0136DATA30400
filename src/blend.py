"""Step 8: final ranking = z-scored bi-encoder/hubness score + gamma * z-scored cross-encoder score, computed
inside each query's top-30 candidate list. gamma is picked on the validation queries (--val > 0), or given
with --gamma. Writes outputs/<id>_final.csv (the previous bi-encoder-only file is kept as *_biencoder.csv)
and, for manual Kaggle comparison, outputs/variants/g<gamma>/<id>_final.csv for every gamma in --variants."""
import argparse
import shutil

import numpy as np
import pandas as pd

from common import OUT_DIR, STUDENT_ID, load_data, split_train

ap = argparse.ArgumentParser()
ap.add_argument("--val", type=int, default=0)
ap.add_argument("--gamma", type=float, default=None, help="fixed gamma (needed when --val 0)")
ap.add_argument("--grid", type=float, nargs="+", default=[0, 0.25, 0.5, 1, 2, 4])
ap.add_argument("--variants", type=float, nargs="*", default=[0.5, 1, 2])
args = ap.parse_args()

catalog, train, test = load_data()
product_ids = [p["item_id"] for p in catalog]
pid2idx = {p: i for i, p in enumerate(product_ids)}
c = np.load(OUT_DIR / "cands.npz")


def zrow(a):
    return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)


def top10(idx, base, ce, gamma):
    final = zrow(base) + gamma * zrow(ce)
    order = np.argsort(-final, axis=1)[:, :10]
    return np.take_along_axis(idx, order, axis=1)


gamma = args.gamma
if args.val:
    _, va = split_train(train, args.val)
    gold = np.array([pid2idx[x["item_id"]] for x in va])
    vi, vs, vc = c["val_idx"], c["val_score"], np.load(OUT_DIR / "ce_val.npy")
    n = len(vc)
    print(f"gold inside the top-30 candidates: {(vi[:n] == gold[:n, None]).any(1).mean():.4f}  (ceiling)")
    best = (-1, None)
    for g in args.grid + [1e6]:                       # 1e6 = cross-encoder only
        r = (top10(vi[:n], vs[:n], vc, g) == gold[:n, None]).any(1).mean()
        print(f"gamma={g:g}: val Recall@10 {r:.4f}")
        if r > best[0]:
            best = (r, g)
    print("BEST", best)
    if gamma is None:
        gamma = min(best[1], 100.0)
if gamma is None:
    gamma = 1.0
print("using gamma =", gamma)

ti, ts, tc = c["test_idx"], c["test_score"], np.load(OUT_DIR / "ce_test.npy")
assert len(tc) == len(test) == len(ti)


def write(top, path):
    sub = pd.DataFrame(
        [[test[i]["query_id"]] + [product_ids[j] for j in top[i]] for i in range(len(test))],
        columns=["query_id"] + [f"item_id_{k}" for k in range(1, 11)])
    assert sub.iloc[:, 1:].nunique(axis=1).eq(10).all()
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)
    print("saved", path)


final = OUT_DIR / f"{STUDENT_ID}_final.csv"
backup = OUT_DIR / f"{STUDENT_ID}_final_biencoder.csv"
if final.exists() and not backup.exists():
    shutil.copy(final, backup)
for g in args.variants:
    write(top10(ti, ts, tc, g), OUT_DIR / "variants" / f"g{g:g}" / f"{STUDENT_ID}_final.csv")
write(top10(ti, ts, tc, gamma), final)
