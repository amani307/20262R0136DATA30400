"""Step 1: mine 30 TF-IDF hard-negative candidates per training query (round-1 negatives)."""
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from common import OUT_DIR, load_data, qtext_plain, tfidf_doc

catalog, train, _ = load_data()
t0 = time.time()
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                      stop_words="english", dtype=np.float32)
Dm = vec.fit_transform([tfidf_doc(p) for p in catalog])
Qm = vec.transform([qtext_plain(x) for x in train])

hn = np.zeros((len(train), 30), dtype=np.int32)
for s in range(0, len(train), 1000):
    S = (Qm[s:s + 1000] @ Dm.T).toarray()
    hn[s:s + 1000] = np.argpartition(-S, 30, axis=1)[:, :30]
np.save(OUT_DIR / "hn_tfidf.npy", hn)
print("saved hn_tfidf", hn.shape, f"{time.time() - t0:.0f}s")
