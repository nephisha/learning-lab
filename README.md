# RAG Learning Playground

A comprehensive interactive application for learning and experimenting with Retrieval-Augmented Generation (RAG) systems.

## Project Structure

```
rag-learning-playground/
├── src/rag_playground/          # Main application package
│   ├── app.py                   # Streamlit application
│   ├── core/                    # Core functionality
│   │   ├── config.py           # Configuration management
│   │   ├── vector_store.py     # Vector database operations
│   │   ├── document_processor.py # Document processing
│   │   ├── embedding_manager.py # Embedding management
│   │   └── llm_providers.py    # LLM integrations
│   └── utils/                   # Utility modules
│       ├── embedding_manager_simple.py
│       └── sample_documents.py
├── docker/                      # Docker deployment files
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── .dockerignore
├── docs/                        # Documentation
│   ├── README.md
│   └── DOCKER_DEPLOYMENT.md
├── scripts/                     # Setup and utility scripts
│   ├── setup.py
│   ├── download_models.py
│   └── create_docker_package.sh
├── data/                        # Data storage (created at runtime)
├── models/                      # Model storage (created at runtime)
└── requirements.txt             # Python dependencies
```

## Quick Start

### Docker Deployment (Recommended)
```bash
cd docker
docker-compose up --build
```

### Local Development
```bash
pip install -r requirements.txt
streamlit run src/rag_playground/app.py
```

## Features

- 📄 **Document Processing**: Support for text, markdown, and PDF files
- 🔍 **Vector Search**: ChromaDB-powered semantic search
- 🎨 **Visualization**: Interactive 2D embeddings visualization
- 🤖 **Multiple LLM Support**: OpenAI, Anthropic, and local models
- 🐳 **Docker Ready**: Easy deployment with Docker

## Documentation

See `docs/` folder for detailed documentation:
- [Docker Deployment Guide](docs/DOCKER_DEPLOYMENT.md)

## License

MIT License - see LICENSE file for details.
