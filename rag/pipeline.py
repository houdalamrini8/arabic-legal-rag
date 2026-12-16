"""Pipeline RAG complet : ingestion -> index (dense + TF-IDF) -> recherche hybride -> génération ancrée."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from .config import Config
from .generator import make_generator
from .ingestion import Chunk, chunk_document, load_corpora
from .prompts import build_messages
from .retriever import DenseIndex, HybridRetriever, Hit, TfidfIndex, make_embedder
from .text_utils import NO_ANSWER, grounding


class RAGPipeline:
    def __init__(self, cfg: Config, embedder=None, generator=None, load_llm: bool = True):
        self.cfg = cfg
        self.embedder = embedder or make_embedder(cfg)
        self.generator = generator if generator is not None else (make_generator(cfg) if load_llm else None)
        self.chunks: list[Chunk] = []
        self.docs = []
        self.retriever: HybridRetriever | None = None
        self.eval_set: list[dict] = []

    # ------------------------------------------------------------------ indexation
    def build_index(self) -> dict:
        t0 = time.time()
        self.docs = load_corpora(self.cfg.corpora, str(Path(self.cfg.index_dir).parent / "_extracted"))
        chunks: list[Chunk] = []
        for d in self.docs:
            chunks += chunk_document(d, self.cfg.chunk_size, self.cfg.chunk_overlap,
                                     self.cfg.min_chunk_chars, start_id=len(chunks))
        self.chunks = chunks
        dense = DenseIndex(self.embedder, self.cfg.index_dir)
        tfidf = TfidfIndex(self.cfg.tfidf_word_w)
        if chunks:
            dense.fit(chunks)
            tfidf.fit([c.index_text for c in chunks])
        self.retriever = HybridRetriever(chunks, dense, tfidf, self.cfg)
        stats = self.stats()
        stats["seconds"] = round(time.time() - t0, 1)
        print(f"[index] {len(self.docs)} documents, {len(chunks)} chunks en {stats['seconds']} s")
        return stats

    def stats(self) -> dict:
        per = {}
        for d in self.docs:
            per.setdefault(d.corpus, {"documents": 0, "chunks": 0, "caracteres": 0})["documents"] += 1
        for c in self.chunks:
            per.setdefault(c.corpus, {"documents": 0, "chunks": 0, "caracteres": 0})
            per[c.corpus]["chunks"] += 1
            per[c.corpus]["caracteres"] += len(c.text)
        return {"corpora": per, "total_chunks": len(self.chunks), "total_docs": len(self.docs)}

    def add_files(self, corpus: str, files: list[str]) -> dict:
        """Copie des fichiers dans le dossier du corpus puis ré-indexation (embeddings en cache)."""
        folder = Path(self.cfg.corpora.get(corpus) or Path(self.cfg.index_dir).parent / "uploads" / corpus)
        folder.mkdir(parents=True, exist_ok=True)
        self.cfg.corpora.setdefault(corpus, str(folder))
        for f in files:
            shutil.copy(f, folder / Path(f).name)
        return self.build_index()

    # ------------------------------------------------------------------ recherche
    def retrieve(self, question: str, corpus: str | None = None, mode: str | None = None,
                 top_k: int | None = None) -> list[Hit]:
        if self.retriever is None:
            raise RuntimeError("Index non construit : appelez build_index().")
        return self.retriever.search(question, k=top_k, mode=mode, corpus=corpus)

    def evidence(self, question: str, hit: Hit, n: int = 2) -> list[str]:
        return self.retriever.tfidf.best_sentences(question, hit.chunk.text, n)

    def _low_confidence(self, hits: list[Hit], min_conf: float | None) -> bool:
        if not hits:
            return True
        scale = 1.0 if min_conf is None else min_conf
        best_d = max(h.dense for h in hits)
        best_t = max(h.tfidf for h in hits)
        return best_d < self.cfg.min_dense * scale and best_t < self.cfg.min_tfidf * scale

    # ------------------------------------------------------------------ génération
    def answer_stream(self, question: str, corpus: str | None = None, mode: str | None = None,
                      top_k: int | None = None, history: list[dict] | None = None,
                      min_conf: float | None = None):
        """Générateur de (texte_partiel, info). `info` n'est non-None qu'au dernier yield."""
        hits = self.retrieve(question, corpus, mode, top_k)
        info = {"hits": hits, "refused": False, "grounding": None, "weak": []}
        if self._low_confidence(hits, min_conf):
            info["refused"] = True
            yield NO_ANSWER, info
            return
        msgs = build_messages(question, hits, history, self.cfg.max_context_chars, self.cfg.history_turns)
        text = ""
        for piece in self.generator.stream(msgs):
            text += piece
            yield text, None
        text = text.strip()
        info["grounding"], info["weak"] = grounding(text, [h.chunk.text for h in hits])
        info["refused"] = NO_ANSWER in text
        yield text, info

    def ask(self, question: str, **kw) -> dict:
        final_text, info = "", None
        for text, i in self.answer_stream(question, **kw):
            final_text = text
            if i is not None:
                info = i
        return {"answer": final_text, **info}
