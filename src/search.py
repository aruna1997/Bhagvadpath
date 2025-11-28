"""
RAG Search Module

This module implements the Retrieval-Augmented Generation (RAG) search system,
which combines vector similarity search with Large Language Model (LLM) capabilities
to provide intelligent, context-aware responses to user queries.

The RAG pipeline:
    1. Retrieves relevant document chunks from the vector store based on query similarity
    2. Constructs a context-rich prompt using the retrieved documents
    3. Generates a comprehensive answer using an LLM (via Groq API)
"""

import os
from dotenv import load_dotenv
from src.vectorstore import FaissVectorStore
from langchain_groq import ChatGroq

# Load environment variables from .env file
load_dotenv()


class RAGSearch:
    """
    Retrieval-Augmented Generation search system for intelligent document querying.
    
    This class combines vector similarity search with LLM-powered text generation
    to provide accurate, context-aware answers to user queries. It automatically
    builds or loads a vector store and uses the Groq API for LLM inference.
    
    Attributes:
        vectorstore (FaissVectorStore): The FAISS-based vector store for similarity search
        llm (ChatGroq): The Groq LLM client for generating responses
    """
    
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", llm_model: str = "openai/gpt-oss-120b"):
        """
        Initialize the RAG search system with specified models and storage.
        
        This constructor sets up the vector store and LLM. If the vector store
        doesn't exist, it will be built automatically from documents in the
        'data' directory. Otherwise, it loads the existing vector store.
        
        Args:
            persist_dir (str, optional): Directory path for storing/loading the
                                        vector store. Default is "faiss_store".
            embedding_model (str, optional): Name of the SentenceTransformer model
                                            for generating embeddings. Default is
                                            "all-MiniLM-L6-v2".
            llm_model (str, optional): Name of the Groq LLM model to use for
                                      generating responses. Default is
                                      "openai/gpt-oss-120b".
        
        Note:
            - Requires a valid Groq API key (currently hardcoded)
            - Automatically builds vector store if it doesn't exist
            - May take time on first run while building the vector store
        """
        # Initialize the vector store with specified directory and embedding model
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)
        
        # Check if vector store already exists
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")
        
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            # Vector store doesn't exist, build it from documents
            from src.data_loader import load_all_documents
            docs = load_all_documents("data")
            self.vectorstore.build_from_documents(docs)
        else:
            # Vector store exists, load it from disk
            self.vectorstore.load()
        
        # Initialize the Groq LLM client with API key
        # TODO: Move API key to environment variables for security
        groq_api_key = os.getenv("GROQ_API_KEY")
        self.llm = ChatGroq(groq_api_key=groq_api_key, model_name=llm_model)
        print(f"[INFO] Groq LLM initialized: {llm_model}")

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        """
        Search for relevant documents and generate a comprehensive answer using LLM.
        
        This method performs the complete RAG pipeline:
        1. Searches the vector store for the most relevant document chunks
        2. Extracts and combines the text from retrieved chunks
        3. Constructs a prompt with the query and retrieved context
        4. Sends the prompt to the LLM for answer generation
        5. Cleans the response by removing internal reasoning tags
        
        Args:
            query (str): The user's question or search query
            top_k (int, optional): Number of most relevant document chunks to
                                  retrieve. Default is 5. Higher values provide
                                  more context but may introduce noise.
        
        Returns:
            str: The LLM-generated answer based on the retrieved context.
                If no relevant documents are found, returns an error message.
        
        Response Processing:
            - Removes <think> tags and their content (model's internal reasoning)
            - Returns only the final answer text
        
        Example:
            >>> rag = RAGSearch()
            >>> answer = rag.search_and_summarize("What is attention mechanism?")
            >>> print(answer)
        """
        # Step 1: Query the vector store for relevant document chunks
        results = self.vectorstore.query(query, top_k=top_k)
        
        # Step 2: Extract text content from the retrieved chunks
        texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]
        
        # Step 3: Combine all retrieved texts into a single context string
        context = "\n\n".join(texts)
        
        # Handle case where no relevant documents are found
        if not context:
            return "No relevant documents found."
        
        # Step 4: Construct the prompt for the LLM
        prompt = f"""Summarize the following context for the query: '{query}'\n\nContext:\n{context}\n\nSummary:"""
        print(f"[DEBUG] Sending prompt to LLM (length: {len(prompt)} chars)")
        
        # Step 5: Send the prompt to the LLM and get the response
        response = self.llm.invoke(prompt)
        print(f"[DEBUG] LLM Response type: {type(response)}")
        
        # Step 6: Extract the content from the response object
        content = response.content if hasattr(response, 'content') else str(response)
        print(f"[DEBUG] Full LLM Response length: {len(content)} chars")
        
        # Step 7: Clean the response by removing internal reasoning tags
        import re
        # Remove everything from <think> to </think> (model's internal chain-of-thought)
        cleaned_content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
        print(f"[DEBUG] Cleaned content length: {len(cleaned_content)} chars")
        
        return cleaned_content


# ========================================
# Example usage and testing
# ========================================
if __name__ == "__main__":
    # Initialize the RAG search system
    rag_search = RAGSearch()
    
    # Define a test query
    query = "What is attention mechanism?"
    
    # Perform search and get LLM-generated summary
    summary = rag_search.search_and_summarize(query, top_k=3)
    
    # Display the result
    print("Summary:", summary)
