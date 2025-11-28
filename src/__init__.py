"""
BhagvadPath - RAG-based Document Search System

This package provides a complete Retrieval-Augmented Generation (RAG) system
for semantic search and intelligent querying of document collections.

Modules:
    - data_loader: Load and parse documents from various formats
    - embedding: Generate vector embeddings from text chunks
    - vectorstore: Store and search embeddings using FAISS
    - search: RAG pipeline combining vector search with LLM responses

Key Features:
    - Multi-format document loading (PDF, TXT, CSV, Excel, Word, JSON)
    - Efficient vector similarity search using FAISS
    - LLM-powered response generation via Groq API
    - Persistent vector store for fast retrieval

Example Usage:
    >>> from src.search import RAGSearch
    >>> rag = RAGSearch()
    >>> answer = rag.search_and_summarize("Your question here")
    >>> print(answer)

For more information on each module, see their respective documentation.
"""

__version__ = "1.0.0"
__author__ = "BhagvadPath Team"

# Import main classes for convenient access
from src.data_loader import load_all_documents
from src.embedding import EmbeddingPipeline
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch

__all__ = [
    'load_all_documents',
    'EmbeddingPipeline',
    'FaissVectorStore',
    'RAGSearch',
]
