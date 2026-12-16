"""RAG juridique arabe : BGE-M3 (embeddings) + Qwen (LLM) + TF-IDF (recherche hybride)."""
from .config import Config
from .pipeline import RAGPipeline

__all__ = ["Config", "RAGPipeline"]
__version__ = "1.0.0"
