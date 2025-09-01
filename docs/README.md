# RAG Learning Playground 🧠

An interactive Streamlit application to learn and understand how Retrieval-Augmented Generation (RAG) works with Large Language Models.

## Features

- **Document Processing**: Upload and chunk documents with different strategies
- **Embedding Visualization**: See how different embedding models represent your documents
- **Vector Database Explorer**: Interact with ChromaDB and visualize embeddings in 2D space
- **Retrieval Testing**: Test similarity search with different parameters
- **Complete RAG Pipeline**: Experience the full RAG workflow with both cloud and local LLMs
- **Multiple LLM Providers**: Choose between Groq Cloud (fast) and Ollama (local)
- **Modular Architecture**: Clean separation of concerns for easy extension

## Setup

### Quick Setup (Recommended)
```bash
# Run the automated setup script
python setup.py
```

### Manual Setup

#### 1. Install uv (if not already installed)
```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or with pip
pip install uv
```

#### 2. Create virtual environment and install dependencies
```bash
# Create and activate virtual environment
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
uv pip install -e .
```

#### 3. Configure LLM Providers

**Option A: Groq Cloud (Recommended for speed)**
```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your Groq API key
# GROQ_API_KEY=your_actual_api_key_here
```

**Option B: Local Ollama (Recommended for privacy)**
```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Pull LLM models (example)
ollama pull llama2
# or
ollama pull mistral

# Pull embedding models (required for RAG)
ollama pull nomic-embed-text    # Recommended: fast and high-quality
ollama pull all-minilm          # Lightweight option
ollama pull bge-large           # High accuracy option

# Or use the helper script to download recommended models
uv run python download_models.py
```

#### 4. Run the Application
```bash
# With activated virtual environment
streamlit run app.py

# Or run directly with uv
uv run streamlit run app.py
```

## How to Use

### Step 1: Document Processing
1. Go to the "Document Processing" tab
2. Paste text or upload a text file
3. Choose embedding model and chunking parameters
4. Click "Process & Embed Documents"

### Step 2: Explore Vector Database
1. Visit "Vector Database Explorer" tab
2. Visualize your document embeddings in 2D space
3. Try different dimensionality reduction methods (PCA, t-SNE, UMAP)

### Step 3: Test Retrieval
1. Go to "Retrieval Testing" tab
2. Enter search queries
3. Adjust the number of results (k)
4. See similarity scores and retrieved documents

### Step 4: Complete RAG Pipeline
1. Visit "RAG Pipeline" tab
2. Make sure Ollama is running with a model
3. Ask questions about your documents
4. See the retrieved context and generated answers

## Learning Objectives

- **Understand Embeddings**: See how different models create vector representations
- **Vector Similarity**: Learn how similarity search works in vector databases
- **Chunking Strategies**: Experiment with different document splitting approaches
- **RAG Components**: Experience each step of the RAG pipeline
- **Model Comparison**: Compare different embedding models and LLMs

## Supported Models

### Embedding Models (Local via Ollama)
- **nomic-embed-text** ⭐ (274MB) - Fast, high-quality embeddings
- **all-minilm** ⭐ (45MB) - Lightweight, good performance  
- **bge-large** (670MB) - High accuracy, larger model
- **bge-base** ⭐ (200MB) - Balanced size and performance
- **mxbai-embed-large** (500MB) - Advanced multilingual embeddings

*All embedding models run locally via Ollama - no API keys needed!*

### LLM Models

**Groq Cloud (Fast)**
- meta-llama/llama-4-scout-17b-16e-instruct
- llama-3.3-70b-versatile
- llama-3.1-70b-versatile
- llama-3.1-8b-instant
- mixtral-8x7b-32768
- gemma2-9b-it

**Ollama (Local)**
- llama2
- mistral
- codellama
- Any other Ollama-compatible model

## Project Structure
```
rag-learning-playground/
├── app.py                 # Main Streamlit application
├── config.py             # Configuration settings
├── llm_providers.py       # LLM provider implementations (Groq, Ollama)
├── embedding_manager.py   # Embedding model management
├── document_processor.py  # Document chunking and processing
├── vector_store.py        # ChromaDB vector store operations
├── sample_documents.py    # Sample texts for learning
├── requirements.txt       # Python dependencies
├── setup.py              # Automated setup script
├── run.py                # Convenience runner
├── Makefile              # Common tasks
├── .env.example          # Environment variables template
└── README.md             # Documentation
```

## Tips for Learning

1. **Start Small**: Begin with short documents to understand the concepts
2. **Compare Models**: Try different embedding models on the same text
3. **Experiment with Chunking**: See how chunk size affects retrieval
4. **Test Edge Cases**: Try queries that might not have good matches
5. **Observe Patterns**: Look at the 2D visualizations to understand clustering

## Troubleshooting

- **No Ollama models found**: Make sure Ollama is running (`ollama serve`) and you've pulled at least one model
- **Embedding errors**: Some models require internet connection for first download
- **Memory issues**: Use smaller chunk sizes or fewer documents for large texts

## Next Steps

After understanding the basics, consider:
- Implementing different chunking strategies
- Adding more embedding models
- Experimenting with hybrid search (keyword + semantic)
- Building evaluation metrics for RAG quality