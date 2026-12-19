"""Shared helpers: paths, seeds, data loading, text preparation, encoding."""
import html
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
OUT_DIR = Path(os.environ.get("OUT_DIR", ROOT / "outputs"))
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "models"))
STUDENT_ID = os.environ.get("STUDENT_ID", "2024320307")
BASE_MODEL = "intfloat/e5-base-v2"
RERANK_BASE = os.environ.get("RERANK_BASE", BASE_MODEL)   # cross-encoder initialisation
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data():
    def load(name):
        with open(DATA_DIR / name, "r", encoding="utf-8") as f:
            return json.load(f)
    return load("catalog.json"), load("train_gold.json"), load("test_queries.json")


def split_train(train, val):
    """Hold out the last `val` training queries for validation (val=0: use everything)."""
    return (train[:-val], train[-val:]) if val else (train, [])


def clean_review(text):
    text = html.unescape(text or "")
    text = re.sub(r"\[\[VIDEOID:.*?\]\]", " ", text)   # video markers
    text = re.sub(r"<[^>]+>", " ", text)                # HTML tags
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def doc_text(p):
    """Product text for the dense model."""
    return "passage: " + " | ".join(filter(None, [
        p.get("title"), p.get("store"), p.get("features"), (p.get("description") or "")[:800]]))


def q_text(inst, k=None):
    """Query text for the dense model: (a random subset of) the 5 cleaned reviews."""
    revs = [clean_review(r["text"])[:500] for r in inst["reviews"]]
    if k:
        revs = random.sample(revs, k)
    return "query: " + " ".join(revs)


def tfidf_doc(p):
    return " ".join(filter(None, [p.get("title"), p.get("store"), p.get("features"), p.get("description")]))


def qtext_plain(inst):
    return " ".join(clean_review(r["text"]) for r in inst["reviews"])


def enc(model, texts, max_len):
    model.max_seq_length = max_len
    tok = model.preprocess(texts) if hasattr(model, "preprocess") else model.tokenize(texts)
    feats = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in tok.items()}
    return F.normalize(model(feats)["sentence_embedding"], dim=-1)


@torch.no_grad()
def embed(model, texts, max_len, bs=128):
    model.eval()
    out = []
    for s in range(0, len(texts), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(enc(model, texts[s:s + bs], max_len).float().cpu())
    return torch.cat(out).numpy()


# ---- cross-encoder (reranker) text ----
def ce_query(inst):
    """All 5 cleaned reviews, 300 characters each."""
    return " ".join(clean_review(r["text"])[:300] for r in inst["reviews"])


def ce_doc(p):
    return " | ".join(filter(None, [p.get("title"), p.get("store"),
                                    (p.get("features") or "")[:300], (p.get("description") or "")[:500]]))
