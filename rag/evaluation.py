"""Évaluation : génération d'un jeu de questions (Qwen) + métriques de recherche et d'ancrage."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .prompts import QGEN_PROMPT
from .text_utils import NO_ANSWER

MODES = ("dense", "tfidf", "hybrid")


def generate_eval_set(pipe, n: int = 20, seed: int = 42, corpus: str | None = None) -> list[dict]:
    """Une question par chunk échantillonné, générée par le LLM à partir du chunk seul.
    NB : jeu « synthétique » => à compléter par des questions rédigées à la main si possible."""
    rnd = random.Random(seed)
    pool = [c for c in pipe.chunks if len(c.text) >= 0.4 * pipe.cfg.chunk_size and (not corpus or corpus == "Tous" or c.corpus == corpus)]
    rnd.shuffle(pool)
    out = []
    for c in pool[:n]:
        q = pipe.generator.generate([{"role": "user", "content": QGEN_PROMPT.format(passage=c.text[:1500])}],
                                    max_new_tokens=80).strip().split("\n")[0]
        if len(q) > 8:
            out.append({"question": q, "chunk_id": c.id, "source": c.source, "corpus": c.corpus})
    pipe.eval_set = out
    return out


def load_eval_set(path: str) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_eval_set(items: list[dict], path: str) -> None:
    Path(path).write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluate_retrieval(pipe, items: list[dict], ks=(1, 3, 5), modes=MODES) -> list[dict]:
    """Hit@k / MRR pour dense, tfidf, hybrid.
    - item avec `chunk_id` (jeu généré) : Hit@k/MRR sur le chunk exact, Doc@k sur la décision.
    - item avec seulement `source` (ex. "immobilier/100.txt", jeu rédigé à la main) : tout est mesuré sur la décision."""
    rows = []
    kmax = max(ks)
    for mode in modes:
        hit = {k: 0 for k in ks}
        hit_doc = {k: 0 for k in ks}
        rr = 0.0
        for it in items:
            res = pipe.retrieve(it["question"], mode=mode, top_k=kmax)
            srcs = [h.chunk.source for h in res]
            doc_rank = srcs.index(it["source"]) + 1 if it.get("source") in srcs else None
            if it.get("chunk_id") is not None:
                ids = [h.chunk.id for h in res]
                rank = ids.index(it["chunk_id"]) + 1 if it["chunk_id"] in ids else None
            else:
                rank = doc_rank
            if rank:
                rr += 1.0 / rank
            for k in ks:
                hit[k] += bool(rank and rank <= k)
                hit_doc[k] += bool(doc_rank and doc_rank <= k)
        n = max(len(items), 1)
        row = {"mode": mode, "MRR": round(rr / n, 3)}
        row.update({f"Hit@{k}": round(hit[k] / n, 3) for k in ks})
        row.update({f"Doc@{k}": round(hit_doc[k] / n, 3) for k in ks})
        rows.append(row)
    return rows


def evaluate_generation(pipe, items: list[dict], mode: str = "hybrid", top_k: int = 5, limit: int = 10) -> dict:
    """Ancrage moyen des réponses et taux de refus (sur un sous-ensemble : la génération est lente)."""
    gs, refused, answers = [], 0, []
    for it in items[:limit]:
        r = pipe.ask(it["question"], mode=mode, top_k=top_k)
        refused += r["refused"]
        if r["grounding"] is not None:
            gs.append(r["grounding"])
        answers.append({"question": it["question"], "answer": r["answer"], "grounding": r["grounding"]})
    n = max(min(len(items), limit), 1)
    return {"n": n, "grounding_moyen": round(sum(gs) / len(gs), 3) if gs else None,
            "taux_refus": round(refused / n, 3), "details": answers}
