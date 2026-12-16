"""Point d'entrée CLI :  python main.py app|index|ask|eval  [options]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag import Config, RAGPipeline


def parse():
    ap = argparse.ArgumentParser(description="RAG juridique arabe (BGE-M3 + Qwen + TF-IDF)")
    ap.add_argument("command", choices=["app", "index", "ask", "eval"])
    ap.add_argument("--corpus", action="append", default=[], metavar="NOM=CHEMIN",
                    help="Ex: --corpus \"الغرفة العقارية=/kaggle/input/immo\" (répétable)")
    ap.add_argument("--root", help="Dossier dont chaque sous-dossier est un corpus")
    ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--4bit", dest="q4", action="store_true")
    ap.add_argument("--embed", default="BAAI/bge-m3")
    ap.add_argument("--mock", action="store_true", help="Backends factices (tests sans GPU)")
    ap.add_argument("--index-dir", default="./index_cache")
    ap.add_argument("--question", "-q")
    ap.add_argument("--mode", default="hybrid", choices=["dense", "tfidf", "hybrid"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n", type=int, default=20, help="eval : nombre de questions générées")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    return ap.parse_args()


def main():
    a = parse()
    corpora = {}
    for item in a.corpus:
        name, _, path = item.partition("=")
        corpora[name.strip()] = path.strip()
    if a.root:
        for d in sorted(Path(a.root).iterdir()):
            if d.is_dir():
                corpora[d.name] = str(d)
    if not corpora:
        sys.exit("Aucun corpus : utilisez --corpus NOM=CHEMIN ou --root DOSSIER")

    cfg = Config(corpora=corpora, index_dir=a.index_dir, llm_model=a.llm, load_4bit=a.q4,
                 embed_model=a.embed, mode=a.mode, top_k=a.k)
    if a.mock:
        cfg.embed_backend = cfg.llm_backend = "mock"
        cfg.min_dense = 0.0
    pipe = RAGPipeline(cfg, load_llm=a.command != "index")
    stats = pipe.build_index()

    if a.command == "index":
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    elif a.command == "ask":
        r = pipe.ask(a.question or input("Question : "), mode=a.mode, top_k=a.k)
        print("\n" + r["answer"] + f"\n\nAncrage : {r['grounding']}  |  refus : {r['refused']}")
        for i, h in enumerate(r["hits"], 1):
            print(f"  [{i}] {h.chunk.source} p.{h.chunk.page}  score={h.score:.3f}")
    elif a.command == "eval":
        from rag.evaluation import evaluate_retrieval, generate_eval_set, save_eval_set
        items = generate_eval_set(pipe, a.n)
        save_eval_set(items, "eval_set.json")
        for row in evaluate_retrieval(pipe, items):
            print(row)
    else:
        from rag.app import launch
        launch(pipe, share=a.share, port=a.port)


if __name__ == "__main__":
    main()
