"""Recherche : dense (BGE-M3) + TF-IDF (mots racinisés + n-grammes de caractères) + fusion hybride."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer

from .ingestion import Chunk
from .text_utils import analyze_word, normalize_ar, split_sentences


# ======================================================================================
# Embedders
# ======================================================================================
class BGEM3Embedder:
    name = "BAAI/bge-m3"

    def __init__(self, model_name: str = "BAAI/bge-m3", max_len: int = 512, batch: int = 16):
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.name = model_name
        self.batch = batch
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_len
        if device == "cuda":
            self.model.half()
        print(f"[BGE-M3] chargé sur {device}")

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=show_progress).astype("float32")


class MockEmbedder:
    """Embedder factice (hachage de n-grammes) pour tester sans GPU ni téléchargement."""
    name = "mock-hash"

    def __init__(self, dim: int = 1024):
        self.vec = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4), n_features=dim,
                                     alternate_sign=False, norm="l2")

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        return self.vec.transform([normalize_ar(t) for t in texts]).toarray().astype("float32")


def make_embedder(cfg):
    if cfg.embed_backend == "mock":
        return MockEmbedder()
    return BGEM3Embedder(cfg.embed_model, cfg.embed_max_len, cfg.embed_batch)


# ======================================================================================
# Index dense (avec cache d'embeddings par hash de texte => ré-indexation incrémentale)
# ======================================================================================
class DenseIndex:
    def __init__(self, embedder, cache_dir: str):
        self.embedder = embedder
        self.cache_path = Path(cache_dir) / f"emb_cache_{hashlib.md5(embedder.name.encode()).hexdigest()[:8]}.npz"
        self.matrix: np.ndarray | None = None

    def _load_cache(self) -> dict:
        if self.cache_path.exists():
            try:
                z = np.load(self.cache_path, allow_pickle=False)
                return dict(zip(z["keys"].tolist(), z["vecs"]))
            except Exception:  # noqa: BLE001
                pass
        return {}

    def fit(self, chunks: list[Chunk], batch_log: bool = True) -> None:
        cache = self._load_cache()
        keys = [hashlib.sha1(c.index_text.encode()).hexdigest()[:20] for c in chunks]
        missing = [i for i, k in enumerate(keys) if k not in cache]
        if missing:
            if batch_log:
                print(f"[dense] encodage de {len(missing)} chunk(s) ({len(chunks) - len(missing)} en cache)")
            vecs = self.embedder.encode([chunks[i].index_text for i in missing], show_progress=batch_log)
            for i, v in zip(missing, vecs):
                cache[keys[i]] = v
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.cache_path, keys=np.array(list(cache.keys())),
                                vecs=np.stack(list(cache.values())))
        self.matrix = np.stack([cache[k] for k in keys]) if keys else np.zeros((0, 1), "float32")

    def scores(self, query: str) -> np.ndarray:
        q = self.embedder.encode([query])[0]
        return self.matrix @ q


# ======================================================================================
# Index TF-IDF
# ======================================================================================
class TfidfIndex:
    """TF-IDF mots (unigrammes+bigrammes, racine légère) + n-grammes de caractères (robuste aux
    variantes morphologiques/orthographiques). Score = w*mots + (1-w)*caractères."""

    def __init__(self, word_w: float = 0.6):
        self.word_w = word_w
        self.word = TfidfVectorizer(analyzer=analyze_word_ngrams, lowercase=False, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False,
                                    sublinear_tf=True, max_features=400_000)
        self.Xw = self.Xc = None

    def fit(self, texts: list[str]) -> None:
        self.Xw = self.word.fit_transform(texts)
        self.Xc = self.char.fit_transform([normalize_ar(t) for t in texts])

    def scores(self, query: str) -> np.ndarray:
        sw = (self.Xw @ self.word.transform([query]).T).toarray().ravel()
        sc = (self.Xc @ self.char.transform([normalize_ar(query)]).T).toarray().ravel()
        return self.word_w * sw + (1 - self.word_w) * sc

    def best_sentences(self, query: str, text: str, n: int = 2) -> list[str]:
        """Phrases du chunk les plus proches de la question (surlignage des preuves)."""
        sents = split_sentences(text)
        if len(sents) <= n:
            return sents
        q = self.word.transform([query])
        S = self.word.transform(sents)
        sc = (S @ q.T).toarray().ravel()
        top = sorted(np.argsort(-sc)[:n])
        return [sents[i] for i in top if sc[i] > 0] or sents[:n]


def analyze_word_ngrams(text: str) -> list[str]:
    toks = analyze_word(text)
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]


# ======================================================================================
# Recherche hybride
# ======================================================================================
@dataclass
class Hit:
    chunk: Chunk
    score: float          # score final (selon le mode)
    dense: float          # cosinus BGE-M3 brut
    tfidf: float          # score TF-IDF brut
    rank: int = 0


def _minmax(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    v = x[mask]
    if v.size == 0:
        return x
    lo, hi = v.min(), v.max()
    out = (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
    return np.where(mask, out, 0.0)


def _rank_scores(x: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    xm = np.where(mask, x, -np.inf)
    order = np.argsort(-xm)
    out = np.zeros_like(x)
    for r, i in enumerate(order[: int(mask.sum())]):
        out[i] = 1.0 / (k + r + 1)
    return out


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], dense: DenseIndex, tfidf: TfidfIndex, cfg):
        self.chunks, self.dense, self.tfidf, self.cfg = chunks, dense, tfidf, cfg

    def search(self, query: str, k: int | None = None, mode: str | None = None,
               corpus: str | None = None, alpha: float | None = None, fusion: str | None = None) -> list[Hit]:
        cfg = self.cfg
        k, mode = k or cfg.top_k, mode or cfg.mode
        alpha = cfg.alpha if alpha is None else alpha
        fusion = fusion or cfg.fusion
        if not self.chunks:
            return []

        mask = np.array([(not corpus or corpus == "Tous") or c.corpus == corpus for c in self.chunks])
        if not mask.any():
            return []
        d = self.dense.scores(query)
        t = self.tfidf.scores(query)

        if mode == "dense":
            final = d
        elif mode == "tfidf":
            final = t
        elif fusion == "rrf":
            final = alpha * _rank_scores(d, mask, cfg.rrf_k) + (1 - alpha) * _rank_scores(t, mask, cfg.rrf_k)
        else:
            final = alpha * _minmax(d, mask) + (1 - alpha) * _minmax(t, mask)

        final = np.where(mask, final, -np.inf)
        order = np.argsort(-final)[:k]
        return [Hit(self.chunks[i], float(final[i]), float(d[i]), float(t[i]), r + 1)
                for r, i in enumerate(order) if np.isfinite(final[i])]
