# 🕉️ Bhagvad Path - RAG-Powered Bhagavad Gita Search System

A sophisticated Retrieval-Augmented Generation (RAG) system that enables intelligent search and question-answering for the Bhagavad Gita. Built with modern AI technologies, this application combines semantic search with Large Language Models to provide contextually accurate answers to spiritual queries.

## 📋 Table of Contents

- [Overview](#overview)
- [Technology Stack](#technology-stack)
- [Features](#features)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Development](#development)

## 🎯 Overview

**Bhagvad Path** is an AI-powered semantic search engine specifically designed for the Bhagavad Gita. It leverages cutting-edge natural language processing techniques to:

- **Understand Context**: Uses semantic embeddings to comprehend the meaning behind queries
- **Retrieve Relevant Passages**: Performs vector similarity search to find the most relevant verses
- **Generate Intelligent Summaries**: Employs LLMs to synthesize information and provide comprehensive answers
- **Provide Interactive Interface**: Offers a user-friendly web UI for seamless interaction

## 🛠️ Technology Stack

### Core Technologies

| Category | Technology | Purpose |
|----------|-----------|---------|
| **Frontend** | Gradio 4.x | Web interface for user interaction |
| **Vector Database** | FAISS | High-performance similarity search |
| **Embeddings** | Sentence Transformers | Text-to-vector conversion |
| **LLM Provider** | Groq API | Fast LLM inference |
| **ML Framework** | LangChain | RAG pipeline orchestration |
| **Programming Language** | Python 3.x | Core implementation |

### Key Libraries

- **langchain** & **langchain-core** - RAG framework and components
- **langchain-groq** - Groq LLM integration
- **langchain-community** - Community integrations
- **sentence-transformers** - Embedding model (all-MiniLM-L6-v2)
- **faiss-cpu** - Vector similarity search
- **numpy** - Numerical operations
- **python-dotenv** - Environment variable management

### Supporting Libraries

- **pymupdf** / **pypdf** - PDF processing capabilities
- **chromadb** - Alternative vector store option
- **typesense** - Additional search capabilities
- **langgraph** - Graph-based workflows

## ✨ Features

### 🔍 **Semantic Search**
- Vector-based similarity search using FAISS
- Retrieves contextually relevant passages from the Bhagavad Gita
- Configurable number of results (1-20 documents)

### 🤖 **AI-Powered Summaries**
- LLM-generated comprehensive answers
- Context-aware responses using retrieved documents
- Powered by Groq's high-performance inference

### 🎨 **Interactive Web Interface**
- Clean, intuitive Gradio-based UI
- Real-time search and results display
- Dual-panel view (AI summary + raw documents)
- Adjustable result count via slider

### 💾 **Persistent Vector Store**
- Automatically builds and saves FAISS index
- Fast loading on subsequent runs
- Efficient storage using pickle serialization

### 📄 **Document Processing**
- Intelligent text chunking (1000 chars with 200-char overlap)
- Preserves context across chunk boundaries
- CSV data source support

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         User Interface                       │
│                    (Gradio Web App)                          │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                      RAG Search Layer                        │
│                   (search.py - RAGSearch)                    │
└─────────┬──────────────────────────────────┬────────────────┘
          │                                   │
          ▼                                   ▼
┌──────────────────────┐          ┌─────────────────────────┐
│   Vector Store       │          │   LLM Generation        │
│   (FAISS Index)      │          │   (Groq API)            │
│   - vectorstore.py   │          │   - ChatGroq            │
└──────────┬───────────┘          └─────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────┐
│                    Embedding Pipeline                        │
│            (embedding.py - EmbeddingPipeline)                │
└─────────────────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────┐
│                    Document Loader                           │
│              (data_loader.py - CSV Parser)                   │
└─────────────────────────────────────────────────────────────┘
```

### Processing Flow

1. **Document Ingestion** → CSV data loaded and parsed
2. **Text Chunking** → Documents split into overlapping chunks
3. **Embedding Generation** → Text chunks converted to vectors
4. **Index Building** → Vectors stored in FAISS index
5. **Query Processing** → User query converted to vector
6. **Similarity Search** → K-nearest neighbors retrieved
7. **Context Assembly** → Retrieved chunks combined
8. **LLM Generation** → Summary generated using context
9. **Response Display** → Both raw results and summary shown

## 📦 Prerequisites

- **Python**: 3.8 or higher
- **Groq API Key**: Required for LLM functionality ([Get one here](https://console.groq.com))
- **RAM**: Minimum 4GB recommended (for FAISS indexing)
- **Storage**: ~500MB for dependencies and vector store

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/bhagvadpath.git
cd bhagvadpath
```

### 2. Create Virtual Environment

```bash
# Using venv
python -m venv venv

# Activate on macOS/Linux
source venv/bin/activate

# Activate on Windows
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install all required packages including:
- LangChain ecosystem
- Gradio
- FAISS
- Sentence Transformers
- And all supporting libraries

### 4. Download Embedding Model

The embedding model will be automatically downloaded on first run. However, you can pre-download it:

```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```

## ⚙️ Configuration

### Environment Variables

Create a `.env` file in the project root:

```bash
# Groq API Configuration
GROQ_API_KEY=your_groq_api_key_here

# Optional: Model Configuration
EMBEDDING_MODEL=all-MiniLM-L6-v2
LLM_MODEL=openai/gpt-oss-120b
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
```

**⚠️ Important**: The current implementation has the API key hardcoded in `src/search.py`. For production use, update the code to use environment variables:

```python
# In src/search.py, replace:
groq_api_key = "gsk_..."  # Remove this line

# With:
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise ValueError("GROQ_API_KEY environment variable not set")
```

### Data Source

Place your Bhagavad Gita data in `data/Bhagwad_Gita.csv`. The CSV should contain the text content to be indexed.

## 🎮 Usage

### Starting the Application

```bash
python app.py
```

The application will:
1. Initialize the RAG search system
2. Load or build the FAISS vector store (first run takes longer)
3. Launch the Gradio interface
4. Open automatically in your browser at `http://127.0.0.1:7860`

### Using the Interface

1. **Enter Your Query**: Type your question in the search box
   - Example: "What is Bhagvad marg?"
   - Example: "Explain the concept of dharma"

2. **Adjust Results**: Use the slider to select 1-20 documents

3. **Submit**: Click "Search" or press Enter

4. **View Results**:
   - **Left Panel**: AI-generated summary with context
   - **Right Panel**: Raw retrieved documents with similarity scores

### Programmatic Usage

```python
from src.search import RAGSearch

# Initialize the search system
rag = RAGSearch(
    persist_dir="faiss_store",
    embedding_model="all-MiniLM-L6-v2",
    llm_model="openai/gpt-oss-120b"
)

# Perform search
query = "What is karma yoga?"
summary = rag.search_and_summarize(query, top_k=5)
print(summary)

# Get raw results
from src.vectorstore import FaissVectorStore
store = FaissVectorStore()
store.load()
results = store.query(query, top_k=5)
```

## 📁 Project Structure

```
bhagvadpath/
│
├── app.py                      # Main Gradio application entry point
├── requirements.txt            # Python dependencies
├── .env                        # Environment variables (create this)
├── .gitignore                  # Git ignore file
│
├── data/                       # Source data directory
│   └── Bhagwad_Gita.csv       # Bhagavad Gita text data
│
├── faiss_store/               # Persistent vector store (auto-generated)
│   ├── faiss.index            # FAISS vector index
│   └── metadata.pkl           # Document metadata
│
└── src/                       # Source code modules
    ├── __init__.py            # Package initialization
    ├── data_loader.py         # CSV/document loading utilities
    ├── embedding.py           # Embedding pipeline and text chunking
    ├── vectorstore.py         # FAISS vector store implementation
    └── search.py              # RAG search and LLM integration
```

### Module Descriptions

| Module | Responsibility |
|--------|---------------|
| `app.py` | Gradio web interface, user interaction handling |
| `data_loader.py` | Loading documents from CSV and other formats |
| `embedding.py` | Text chunking and embedding generation pipeline |
| `vectorstore.py` | FAISS index management, persistence, and similarity search |
| `search.py` | RAG orchestration, LLM integration, response generation |

## 🔧 How It Works

### 1. **Indexing Phase** (First Run)

```
CSV Data → Document Loader → Text Chunker → Embedding Model → FAISS Index
```

- Documents are loaded from CSV
- Text is split into 1000-character chunks with 200-character overlap
- Each chunk is converted to a 384-dimensional vector (all-MiniLM-L6-v2)
- Vectors are indexed in FAISS for fast similarity search
- Index and metadata are persisted to disk

### 2. **Query Phase** (Every Search)

```
User Query → Embedding Model → FAISS Search → Top-K Documents → LLM → Summary
```

- User query is converted to a vector
- FAISS finds K most similar document chunks (L2 distance)
- Retrieved chunks are combined as context
- Context + query sent to Groq LLM
- LLM generates comprehensive answer
- Results displayed in UI

### 3. **Vector Similarity**

The system uses **L2 (Euclidean) distance** for similarity:
- Lower distance = Higher similarity
- Distance 0 = Identical vectors
- Typical distances range from 0.5 to 2.0 for relevant results

## 👨‍💻 Development

### Building the Vector Store Manually

```python
from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore

# Load documents
docs = load_all_documents("data")

# Create and build vector store
store = FaissVectorStore(
    persist_dir="faiss_store",
    embedding_model="all-MiniLM-L6-v2",
    chunk_size=1000,
    chunk_overlap=200
)
store.build_from_documents(docs)
```

### Testing Individual Components

```python
# Test vector store
from src.vectorstore import FaissVectorStore
store = FaissVectorStore()
store.load()
results = store.query("dharma", top_k=3)
for r in results:
    print(f"Distance: {r['distance']:.4f}")
    print(f"Text: {r['metadata']['text'][:100]}...")

# Test RAG search
from src.search import RAGSearch
rag = RAGSearch()
summary = rag.search_and_summarize("karma", top_k=5)
print(summary)
```

### Customizing the Embedding Model

To use a different embedding model:

```python
# Options include:
# - all-mpnet-base-v2 (better quality, slower)
# - paraphrase-multilingual-MiniLM-L12-v2 (multilingual)
# - all-distilroberta-v1 (faster, slightly lower quality)

store = FaissVectorStore(
    embedding_model="all-mpnet-base-v2"
)
```

### Customizing the LLM

To use a different Groq model:

```python
rag = RAGSearch(
    llm_model="mixtral-8x7b-32768"  # or other Groq models
)
```

### Debugging

Enable debug output:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

Console logs show:
- Document loading progress
- Embedding generation status
- Search queries and results
- LLM prompt and response details

## 🔒 Security Notes

- **API Key Exposure**: Current implementation has hardcoded API key. Move to environment variables for production.
- **Data Privacy**: All processing happens locally except LLM calls to Groq.
- **Rate Limiting**: Groq API has rate limits; implement retry logic for production use.

## 📝 Future Enhancements

- [ ] Multi-language support
- [ ] Advanced filtering (by chapter, verse)
- [ ] Citation system (show verse numbers)
- [ ] Export functionality (PDF, Markdown)
- [ ] Conversation history
- [ ] User authentication
- [ ] Caching layer for common queries
- [ ] Alternative vector stores (ChromaDB, Pinecone)

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Code refactoring and optimization
- Additional data sources
- Enhanced UI/UX
- Better error handling
- Unit tests and integration tests

## 📄 License

[Specify your license here]

## 🙏 Acknowledgments

- Bhagavad Gita text source
- LangChain framework
- Sentence Transformers by UKPLab
- FAISS by Facebook AI Research
- Groq for LLM inference

---

**Made with ❤️ for seekers of wisdom**
