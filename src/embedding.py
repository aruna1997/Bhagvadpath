"""
Embedding Pipeline Module

This module provides the EmbeddingPipeline class for converting documents into
vector embeddings. It handles document chunking and embedding generation using
sentence transformers, which is essential for semantic search in RAG systems.

The pipeline performs two key operations:
    1. Chunking: Splits long documents into smaller, manageable pieces
    2. Embedding: Converts text chunks into dense vector representations
"""

from typing import List, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
from src.data_loader import load_all_documents


class EmbeddingPipeline:
    """
    A pipeline for processing documents into embeddings for semantic search.
    
    This class encapsulates the functionality needed to:
    1. Split documents into smaller chunks for better embedding quality
    2. Generate vector embeddings for each chunk using a transformer model
    
    Attributes:
        chunk_size (int): Maximum size of each text chunk in characters
        chunk_overlap (int): Number of overlapping characters between consecutive chunks
        model (SentenceTransformer): The embedding model used to generate vectors
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the embedding pipeline with specified parameters.
        
        Args:
            model_name (str, optional): Name of the SentenceTransformer model to use.
                                       Default is "all-MiniLM-L6-v2", a lightweight
                                       and efficient model suitable for semantic search.
            chunk_size (int, optional): Maximum number of characters per chunk.
                                       Default is 1000. Larger chunks preserve more
                                       context but may reduce embedding quality.
            chunk_overlap (int, optional): Number of characters to overlap between
                                          consecutive chunks. Default is 200. This
                                          helps maintain context across chunk boundaries.
        
        Note:
            The model is downloaded automatically on first use if not already cached.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Load the sentence transformer model for generating embeddings
        self.model = SentenceTransformer(model_name)
        print(f"[INFO] Loaded embedding model: {model_name}")

    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        """
        Split documents into smaller chunks for optimal embedding generation.
        
        Long documents are split into smaller pieces to ensure each chunk fits
        within the model's token limit and to improve retrieval precision. The
        RecursiveCharacterTextSplitter tries to keep semantically related text
        together by using hierarchical separators.
        
        Args:
            documents (List[Any]): List of LangChain Document objects to be chunked.
                                  Each document should have a page_content attribute.
        
        Returns:
            List[Any]: List of chunked LangChain Document objects. Each chunk
                      maintains the original document's metadata.
        
        Chunking Strategy:
            - The splitter tries separators in order: "\n\n", "\n", " ", ""
            - This preserves paragraph and sentence structure where possible
            - Overlap ensures context continuity across chunk boundaries
        
        Example:
            >>> pipeline = EmbeddingPipeline()
            >>> chunks = pipeline.chunk_documents(documents)
            >>> print(f"Split into {len(chunks)} chunks")
        """
        # Create a text splitter with hierarchical separators for better semantic preservation
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,          # Maximum characters per chunk
            chunk_overlap=self.chunk_overlap,    # Overlap to maintain context
            length_function=len,                 # Use character count for length
            separators=["\n\n", "\n", " ", ""]  # Try to split at logical boundaries
        )
        
        # Split all documents into chunks
        chunks = splitter.split_documents(documents)
        print(f"[INFO] Split {len(documents)} documents into {len(chunks)} chunks.")
        return chunks

    def embed_chunks(self, chunks: List[Any]) -> np.ndarray:
        """
        Generate vector embeddings for text chunks using the transformer model.
        
        This method extracts the text content from each chunk and converts it
        into a dense vector representation using the SentenceTransformer model.
        These embeddings capture the semantic meaning of the text, enabling
        similarity-based search.
        
        Args:
            chunks (List[Any]): List of LangChain Document objects to embed.
                               Each document's page_content will be embedded.
        
        Returns:
            np.ndarray: A 2D numpy array of shape (n_chunks, embedding_dim)
                       where each row is the embedding vector for a chunk.
                       Typical embedding dimension is 384 for all-MiniLM-L6-v2.
        
        Performance:
            - Progress bar is displayed during embedding generation
            - Embeddings are generated in batches for efficiency
            - GPU acceleration is used automatically if available
        
        Example:
            >>> embeddings = pipeline.embed_chunks(chunks)
            >>> print(f"Embedding shape: {embeddings.shape}")
            # Output: Embedding shape: (100, 384)
        """
        # Extract text content from each chunk
        texts = [chunk.page_content for chunk in chunks]
        
        print(f"[INFO] Generating embeddings for {len(texts)} chunks...")
        
        # Convert texts to dense vector embeddings
        # show_progress_bar=True displays encoding progress
        embeddings = self.model.encode(texts, show_progress_bar=True)
        
        print(f"[INFO] Embeddings shape: {embeddings.shape}")
        return embeddings


# ========================================
# Example usage and testing
# ========================================
if __name__ == "__main__":
    # Load documents from the data directory
    docs = load_all_documents("data")
    
    # Initialize the embedding pipeline with default parameters
    emb_pipe = EmbeddingPipeline()
    
    # Split documents into chunks
    chunks = emb_pipe.chunk_documents(docs)
    
    # Generate embeddings for all chunks
    embeddings = emb_pipe.embed_chunks(chunks)
    
    # Display an example embedding vector
    print("[INFO] Example embedding:", embeddings[0] if len(embeddings) > 0 else None)
