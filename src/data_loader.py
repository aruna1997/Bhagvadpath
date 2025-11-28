"""
Data Loader Module

This module provides functionality to load and parse various document formats
into LangChain-compatible document structures for further processing in the
RAG (Retrieval-Augmented Generation) pipeline.

Supported file formats:
    - PDF (.pdf)
    - Text files (.txt)
    - CSV files (.csv)
    - Excel files (.xlsx)
    - Word documents (.docx)
    - JSON files (.json)
"""

from pathlib import Path
from typing import List, Any
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders.excel import UnstructuredExcelLoader
from langchain_community.document_loaders import JSONLoader


def load_all_documents(data_dir: str) -> List[Any]:
    """
    Load all supported files from a directory and convert them to LangChain documents.
    
    This function recursively searches through the specified directory and all
    subdirectories for supported file types, loads each file using the appropriate
    LangChain document loader, and returns a combined list of all loaded documents.
    
    Args:
        data_dir (str): Path to the directory containing documents to load.
                       Can be relative or absolute path.
    
    Returns:
        List[Any]: A list of LangChain Document objects, each containing:
                  - page_content: The text content of the document
                  - metadata: Additional information about the document
    
    Supported Formats:
        - PDF: Loaded using PyPDFLoader
        - TXT: Loaded using TextLoader
        - CSV: Loaded using CSVLoader
        - Excel (.xlsx): Loaded using UnstructuredExcelLoader
        - Word (.docx): Loaded using Docx2txtLoader
        - JSON: Loaded using JSONLoader
    
    Note:
        - Errors during individual file loading are caught and logged but don't
          stop the overall loading process
        - Debug information is printed for monitoring the loading progress
    
    Example:
        >>> docs = load_all_documents("data")
        >>> print(f"Loaded {len(docs)} documents")
    """
    # Convert the data directory path to an absolute Path object for reliable file operations
    data_path = Path(data_dir).resolve()
    print(f"[DEBUG] Data path: {data_path}")
    
    # Initialize empty list to store all loaded documents
    documents = []

    # ========================================
    # Load PDF files
    # ========================================
    # Recursively find all PDF files in the directory and subdirectories
    pdf_files = list(data_path.glob('**/*.pdf'))
    print(f"[DEBUG] Found {len(pdf_files)} PDF files: {[str(f) for f in pdf_files]}")
    
    # Process each PDF file individually
    for pdf_file in pdf_files:
        print(f"[DEBUG] Loading PDF: {pdf_file}")
        try:
            # PyPDFLoader handles PDF parsing and extracts text from each page
            loader = PyPDFLoader(str(pdf_file))
            loaded = loader.load()
            print(f"[DEBUG] Loaded {len(loaded)} PDF docs from {pdf_file}")
            documents.extend(loaded)
        except Exception as e:
            # Log errors but continue processing other files
            print(f"[ERROR] Failed to load PDF {pdf_file}: {e}")

    # ========================================
    # Load Text files
    # ========================================
    # Recursively find all text files
    txt_files = list(data_path.glob('**/*.txt'))
    print(f"[DEBUG] Found {len(txt_files)} TXT files: {[str(f) for f in txt_files]}")
    
    # Process each text file
    for txt_file in txt_files:
        print(f"[DEBUG] Loading TXT: {txt_file}")
        try:
            # TextLoader reads plain text files and creates a single document
            loader = TextLoader(str(txt_file))
            loaded = loader.load()
            print(f"[DEBUG] Loaded {len(loaded)} TXT docs from {txt_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"[ERROR] Failed to load TXT {txt_file}: {e}")

    # ========================================
    # Load CSV files
    # ========================================
    # Recursively find all CSV files
    csv_files = list(data_path.glob('**/*.csv'))
    print(f"[DEBUG] Found {len(csv_files)} CSV files: {[str(f) for f in csv_files]}")
    
    # Process each CSV file
    for csv_file in csv_files:
        print(f"[DEBUG] Loading CSV: {csv_file}")
        try:
            # CSVLoader parses CSV files and creates a document for each row
            loader = CSVLoader(str(csv_file))
            loaded = loader.load()
            print(f"[DEBUG] Loaded {len(loaded)} CSV docs from {csv_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"[ERROR] Failed to load CSV {csv_file}: {e}")

    # ========================================
    # Load Excel files
    # ========================================
    # Recursively find all Excel files
    xlsx_files = list(data_path.glob('**/*.xlsx'))
    print(f"[DEBUG] Found {len(xlsx_files)} Excel files: {[str(f) for f in xlsx_files]}")
    
    # Process each Excel file
    for xlsx_file in xlsx_files:
        print(f"[DEBUG] Loading Excel: {xlsx_file}")
        try:
            # UnstructuredExcelLoader extracts text content from Excel spreadsheets
            loader = UnstructuredExcelLoader(str(xlsx_file))
            loaded = loader.load()
            print(f"[DEBUG] Loaded {len(loaded)} Excel docs from {xlsx_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"[ERROR] Failed to load Excel {xlsx_file}: {e}")

    # ========================================
    # Load Word documents
    # ========================================
    # Recursively find all Word documents
    docx_files = list(data_path.glob('**/*.docx'))
    print(f"[DEBUG] Found {len(docx_files)} Word files: {[str(f) for f in docx_files]}")
    
    # Process each Word document
    for docx_file in docx_files:
        print(f"[DEBUG] Loading Word: {docx_file}")
        try:
            # Docx2txtLoader extracts text content from Word documents
            loader = Docx2txtLoader(str(docx_file))
            loaded = loader.load()
            print(f"[DEBUG] Loaded {len(loaded)} Word docs from {docx_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"[ERROR] Failed to load Word {docx_file}: {e}")

    # ========================================
    # Load JSON files
    # ========================================
    # Recursively find all JSON files
    json_files = list(data_path.glob('**/*.json'))
    print(f"[DEBUG] Found {len(json_files)} JSON files: {[str(f) for f in json_files]}")
    
    # Process each JSON file
    for json_file in json_files:
        print(f"[DEBUG] Loading JSON: {json_file}")
        try:
            # JSONLoader parses JSON files and extracts text content
            loader = JSONLoader(str(json_file))
            loaded = loader.load()
            print(f"[DEBUG] Loaded {len(loaded)} JSON docs from {json_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"[ERROR] Failed to load JSON {json_file}: {e}")

    # Log the total number of successfully loaded documents
    print(f"[DEBUG] Total loaded documents: {len(documents)}")
    return documents


# ========================================
# Example usage and testing
# ========================================
if __name__ == "__main__":
    # Load all documents from the 'data' directory
    docs = load_all_documents("data")
    
    # Display summary information
    print(f"Loaded {len(docs)} documents.")
    
    # Show an example of the first loaded document
    print("Example document:", docs[0] if docs else None)
