"""Step 3: mine round-2 hard negatives with the round-1 model (30 per training query, true product removed)."""
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from common import MODEL_DIR, OUT_DIR, doc_text, embed, load_data, q_text, set_seed

set_seed()
catalog, train, _ = load_data()
pid2idx = {p["item_id"]: i for i, p in enumerate(catalog)}
model = SentenceTransformer(str(MODEL_DIR / "round1"), device="cuda")
D = torch.tensor(embed(model, [doc_text(p) for p in catalog], 256)).cuda().half()
Q = embed(model, [q_text(x) for x in train], 384)
gold = np.array([pid2idx[x["item_id"]] for x in train])

hn = np.zeros((len(train), 30), dtype=np.int32)
for s in range(0, len(train), 1000):
    S = (torch.tensor(Q[s:s + 1000]).cuda().half() @ D.T).float()
    S[torch.arange(S.shape[0]), torch.tensor(gold[s:s + 1000]).cuda()] = -1e4
    hn[s:s + 1000] = S.topk(30, dim=1).indices.cpu().numpy()
np.save(OUT_DIR / "hn_model.npy", hn)
print("saved hn_model", hn.shape)
