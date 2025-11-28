"""
FAISS Vector Store Module

This module provides a persistent vector store implementation using FAISS (Facebook AI
Similarity Search) for efficient similarity search in high-dimensional vector spaces.
It handles the storage, retrieval, and querying of document embeddings.

Key Features:
    - Efficient similarity search using FAISS index
    - Persistent storage of embeddings and metadata
    - Automatic document chunking and embedding generation
    - Support for building from documents or loading existing stores
"""

import os
import faiss
import numpy as np
import pickle
from typing import List, Any
from sentence_transformers import SentenceTransformer
from src.embedding import EmbeddingPipeline


class FaissVectorStore:
    """
    A vector store implementation using FAISS for efficient similarity search.
    
    This class manages document embeddings and provides functionality for:
    - Building a vector store from raw documents
    - Adding embeddings to the index
    - Performing similarity searches
    - Persisting and loading the vector store
    
    Attributes:
        persist_dir (str): Directory path for storing index and metadata
        index (faiss.Index): FAISS index for vector similarity search
        metadata (List): List of metadata dictionaries corresponding to each vector
        embedding_model (str): Name of the embedding model used
        model (SentenceTransformer): Embedding model for encoding queries
        chunk_size (int): Size of text chunks for document splitting
        chunk_overlap (int): Overlap between consecutive chunks
    """
    
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the FAISS vector store with specified configuration.
        
        Args:
            persist_dir (str, optional): Directory for storing the FAISS index and
                                        metadata. Will be created if it doesn't exist.
                                        Default is "faiss_store".
            embedding_model (str, optional): Name of the SentenceTransformer model
                                            for generating embeddings. Default is
                                            "all-MiniLM-L6-v2".
            chunk_size (int, optional): Maximum number of characters per chunk
                                       when splitting documents. Default is 1000.
            chunk_overlap (int, optional): Number of overlapping characters between
                                          consecutive chunks. Default is 200.
        
        Note:
            - The persist_dir is created automatically if it doesn't exist
            - The embedding model is loaded immediately upon initialization
        """
        self.persist_dir = persist_dir
        # Create the persist directory if it doesn't exist
        os.makedirs(self.persist_dir, exist_ok=True)
        
        # Initialize the FAISS index (will be created when embeddings are added)
        self.index = None
        
        # Initialize empty list to store metadata for each embedding
        self.metadata = []
        
        # Store model configuration
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Load the SentenceTransformer model for query encoding
        self.model = SentenceTransformer(embedding_model)
        print(f"[INFO] Loaded embedding model: {embedding_model}")

    def build_from_documents(self, documents: List[Any]):
        """
        Build the vector store from raw documents.
        
        This method performs the complete pipeline to create a searchable vector store:
        1. Chunks the documents into smaller pieces
        2. Generates embeddings for each chunk
        3. Adds embeddings and metadata to the FAISS index
        4. Saves the index and metadata to disk
        
        Args:
            documents (List[Any]): List of LangChain Document objects to process.
                                  Each document should have a page_content attribute.
        
        Process Flow:
            - Documents are chunked using EmbeddingPipeline
            - Each chunk is converted to a vector embedding
            - Embeddings are indexed in FAISS for fast similarity search
            - Metadata (original text) is stored separately for retrieval
        
        Note:
            - This operation can be time-consuming for large document collections
            - The built index is automatically saved to the persist_dir
        
        Example:
            >>> store = FaissVectorStore()
            >>> docs = load_all_documents("data")
            >>> store.build_from_documents(docs)
        """
        print(f"[INFO] Building vector store from {len(documents)} raw documents...")
        
        # Initialize the embedding pipeline with matching configuration
        emb_pipe = EmbeddingPipeline(
            model_name=self.embedding_model, 
            chunk_size=self.chunk_size, 
            chunk_overlap=self.chunk_overlap
        )
        
        # Step 1: Split documents into chunks
        chunks = emb_pipe.chunk_documents(documents)
        
        # Step 2: Generate embeddings for all chunks
        embeddings = emb_pipe.embed_chunks(chunks)
        
        # Step 3: Extract metadata (text content) from each chunk
        metadatas = [{"text": chunk.page_content} for chunk in chunks]
        
        # Step 4: Add embeddings and metadata to the FAISS index
        self.add_embeddings(np.array(embeddings).astype('float32'), metadatas)
        
        # Step 5: Persist the index and metadata to disk
        self.save()
        print(f"[INFO] Vector store built and saved to {self.persist_dir}")

    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Any] = None):
        """
        Add embedding vectors and their metadata to the FAISS index.
        
        This method adds new vectors to the FAISS index. If the index doesn't
        exist yet, it creates a new one with the appropriate dimensionality.
        
        Args:
            embeddings (np.ndarray): A 2D numpy array of shape (n_vectors, dimension)
                                    containing the embedding vectors to add. Must be
                                    of dtype float32 for FAISS compatibility.
            metadatas (List[Any], optional): List of metadata dictionaries, one for
                                            each embedding. Should contain at least
                                            a "text" key with the original content.
        
        FAISS Index Type:
            - Uses IndexFlatL2: Exact L2 (Euclidean) distance search
            - Suitable for small to medium datasets (up to millions of vectors)
            - For larger datasets, consider using IVF or HNSW indexes
        
        Note:
            - The index is created automatically on first call
            - Embeddings must be float32 for FAISS compatibility
            - Metadata is stored separately from the FAISS index
        """
        # Get the dimensionality of the embeddings
        dim = embeddings.shape[1]
        
        # Create a new FAISS index if one doesn't exist
        if self.index is None:
            # IndexFlatL2 performs exact L2 distance search (no approximation)
            self.index = faiss.IndexFlatL2(dim)
        
        # Add the embedding vectors to the FAISS index
        self.index.add(embeddings)
        
        # Store the associated metadata for later retrieval
        if metadatas:
            self.metadata.extend(metadatas)
        
        print(f"[INFO] Added {embeddings.shape[0]} vectors to Faiss index.")

    def save(self):
        """
        Persist the FAISS index and metadata to disk.
        
        This method saves two files:
        1. faiss.index: The FAISS index containing all embeddings
        2. metadata.pkl: Pickled metadata corresponding to each embedding
        
        The saved files can be loaded later using the load() method to restore
        the complete vector store state.
        
        File Structure:
            persist_dir/
                ├── faiss.index    # FAISS binary index file
                └── metadata.pkl   # Pickled Python list of metadata
        
        Note:
            - Both files must be present for successful loading
            - The metadata order must match the FAISS index order
        """
        # Define file paths for index and metadata
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        
        # Write the FAISS index to disk
        faiss.write_index(self.index, faiss_path)
        
        # Pickle and save the metadata
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)
        
        print(f"[INFO] Saved Faiss index and metadata to {self.persist_dir}")

    def load(self):
        """
        Load a previously saved FAISS index and metadata from disk.
        
        This method restores the vector store state from saved files, allowing
        you to resume searches without rebuilding the entire index.
        
        Loads:
            - FAISS index from faiss.index file
            - Metadata from metadata.pkl file
        
        Raises:
            FileNotFoundError: If either the index or metadata file is missing
            
        Note:
            - Both files must exist in the persist_dir
            - The loaded index is ready for immediate searching
        
        Example:
            >>> store = FaissVectorStore()
            >>> store.load()
            >>> results = store.query("my query")
        """
        # Define file paths for index and metadata
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        
        # Load the FAISS index from disk
        self.index = faiss.read_index(faiss_path)
        
        # Load the metadata from pickle file
        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)
        
        print(f"[INFO] Loaded Faiss index and metadata from {self.persist_dir}")

    def search(self, query_embedding: np.ndarray, top_k: int = 5):
        """
        Perform similarity search using a pre-computed query embedding.
        
        This method searches the FAISS index for the vectors most similar to
        the provided query embedding using L2 (Euclidean) distance.
        
        Args:
            query_embedding (np.ndarray): A 2D numpy array of shape (1, dimension)
                                         containing the query vector. Must have the
                                         same dimensionality as the indexed vectors.
            top_k (int, optional): Number of most similar results to return.
                                  Default is 5.
        
        Returns:
            List[Dict]: A list of dictionaries, one for each result, containing:
                       - 'index': The position of the result in the vector store
                       - 'distance': L2 distance to the query (lower is more similar)
                       - 'metadata': Associated metadata dict with the original text
        
        Distance Interpretation:
            - Lower distances indicate higher similarity
            - Distance 0 means identical vectors
            - For normalized vectors, L2 distance relates to cosine similarity
        
        Note:
            - Results are ordered by distance (most similar first)
            - Query must be a 2D array, even if searching with a single vector
        """
        # Perform FAISS search: returns distances (D) and indices (I)
        D, I = self.index.search(query_embedding, top_k)
        
        # Build result list with index, distance, and metadata
        results = []
        for idx, dist in zip(I[0], D[0]):
            # Retrieve metadata for this result, or None if index is out of bounds
            meta = self.metadata[idx] if idx < len(self.metadata) else None
            results.append({
                "index": idx,           # Position in vector store
                "distance": dist,       # L2 distance (lower = more similar)
                "metadata": meta        # Original text and other info
            })
        
        return results

    def query(self, query_text: str, top_k: int = 5):
        """
        Search the vector store using a text query.
        
        This is a convenience method that combines query encoding and similarity
        search. It converts the text query into an embedding and then searches
        for the most similar documents.
        
        Args:
            query_text (str): The text query to search for
            top_k (int, optional): Number of most similar results to return.
                                  Default is 5.
        
        Returns:
            List[Dict]: A list of search results, ordered by similarity.
                       Each result contains 'index', 'distance', and 'metadata'.
        
        Process:
            1. Encodes the query text using the SentenceTransformer model
            2. Converts the encoding to float32 format for FAISS
            3. Performs similarity search against the indexed vectors
            4. Returns results with associated metadata
        
        Example:
            >>> store = FaissVectorStore()
            >>> results = store.query("What is machine learning?", top_k=3)
            >>> for result in results:
            >>>     print(f"Distance: {result['distance']}")
            >>>     print(f"Text: {result['metadata']['text']}")
        """
        print(f"[INFO] Querying vector store for: '{query_text}'")
        
        # Encode the query text into a vector embedding
        query_emb = self.model.encode([query_text]).astype('float32')
        
        # Perform the similarity search and return results
        return self.search(query_emb, top_k=top_k)


# ========================================
# Example usage and testing
# ========================================
if __name__ == "__main__":
    # Import document loader
    from data_loader import load_all_documents
    
    # Load all documents from the data directory
    docs = load_all_documents("data")
    
    # Initialize the vector store
    store = FaissVectorStore("faiss_store")
    
    # Build the vector store from documents
    store.build_from_documents(docs)
    
    # Load the saved vector store (demonstration of persistence)
    store.load()
    
    # Perform a test query
    results = store.query("What is attention mechanism?", top_k=3)
    print(results)
