from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class Config:
    # --- Corpus : {nom_affiché: chemin_du_dossier} --------------------------------
    corpora: dict = field(default_factory=dict)
    index_dir: str = "./index_cache"

    # --- Embeddings (BGE-M3) -------------------------------------------------------
    embed_backend: str = "bge-m3"          # "bge-m3" | "mock" (tests sans GPU)
    embed_model: str = "BAAI/bge-m3"
    embed_max_len: int = 512
    embed_batch: int = 16

    # --- LLM (Qwen) ------------------------------------------------------------------
    llm_backend: str = "qwen"              # "qwen" | "mock"
    llm_model: str = "Qwen/Qwen2.5-3B-Instruct"   # qualité++ : "Qwen/Qwen2.5-7B-Instruct" + load_4bit=True
    load_4bit: bool = False
    max_new_tokens: int = 600
    temperature: float = 0.1
    top_p: float = 0.9
    repetition_penalty: float = 1.05

    # --- Découpage -----------------------------------------------------------------
    chunk_size: int = 1200                 # caractères
    chunk_overlap: int = 200
    min_chunk_chars: int = 80

    # --- Recherche -------------------------------------------------------------------
    top_k: int = 5
    mode: str = "hybrid"                   # "dense" | "tfidf" | "hybrid"
    fusion: str = "weighted"               # "weighted" | "rrf"
    alpha: float = 0.6                     # poids du dense dans la fusion pondérée
    tfidf_word_w: float = 0.6              # TF-IDF mots vs 0.4 TF-IDF caractères (n-grammes)
    rrf_k: int = 60

    # --- Garde-fous anti-hallucination -------------------------------------------------
    min_dense: float = 0.35                # sous ces deux seuils => « pas d'information »
    min_tfidf: float = 0.03
    max_context_chars: int = 8000
    history_turns: int = 2

    def to_dict(self) -> dict:
        return asdict(self)
