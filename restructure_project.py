#!/usr/bin/env python3
"""
Restructure RAG Learning Playground into a cleaner folder structure
"""

import os
import shutil
from pathlib import Path


def create_directory_structure():
    """Create the new directory structure"""
    directories = [
        "src/rag_playground",
        "src/rag_playground/core",
        "src/rag_playground/ui",
        "src/rag_playground/utils",
        "docker",
        "docs",
        "scripts",
        "data",
        "models",
    ]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {directory}")


def move_files():
    """Move files to their new locations"""

    # File mappings: source -> destination
    file_moves = {
        # Core application files
        "app.py": "src/rag_playground/app.py",
        "config.py": "src/rag_playground/core/config.py",
        "vector_store.py": "src/rag_playground/core/vector_store.py",
        "document_processor.py": "src/rag_playground/core/document_processor.py",
        "embedding_manager.py": "src/rag_playground/core/embedding_manager.py",
        "llm_providers.py": "src/rag_playground/core/llm_providers.py",
        # Utility files
        "embedding_manager_simple.py": "src/rag_playground/utils/embedding_manager_simple.py",
        "sample_documents.py": "src/rag_playground/utils/sample_documents.py",
        "download_models.py": "scripts/download_models.py",
        # Docker files
        "Dockerfile": "docker/Dockerfile",
        "docker-compose.yml": "docker/docker-compose.yml",
        ".dockerignore": "docker/.dockerignore",
        # Documentation
        "DOCKER_DEPLOYMENT.md": "docs/DOCKER_DEPLOYMENT.md",
        "README.md": "docs/README.md",
        # Scripts
        "create_docker_package.sh": "scripts/create_docker_package.sh",
        "setup.py": "scripts/setup.py",
        "Makefile": "scripts/Makefile",
        # Keep in root
        "requirements.txt": "requirements.txt",
        ".env": ".env",
        ".env.example": ".env.example",
    }

    for source, destination in file_moves.items():
        if os.path.exists(source):
            # Create destination directory if it doesn't exist
            dest_dir = os.path.dirname(destination)
            if dest_dir:
                Path(dest_dir).mkdir(parents=True, exist_ok=True)

            shutil.move(source, destination)
            print(f"📁 Moved: {source} -> {destination}")
        else:
            print(f"⚠️  File not found: {source}")


def create_init_files():
    """Create __init__.py files for Python packages"""
    init_files = [
        "src/__init__.py",
        "src/rag_playground/__init__.py",
        "src/rag_playground/core/__init__.py",
        "src/rag_playground/ui/__init__.py",
        "src/rag_playground/utils/__init__.py",
    ]

    for init_file in init_files:
        with open(init_file, "w") as f:
            f.write('"""RAG Learning Playground package"""\n')
        print(f"📄 Created: {init_file}")


def update_imports_in_app():
    """Update imports in the main app.py file"""
    app_file = "src/rag_playground/app.py"

    if os.path.exists(app_file):
        with open(app_file, "r") as f:
            content = f.read()

        # Update imports to use the new structure
        import_updates = {
            "from config import": "from .core.config import",
            "from vector_store import": "from .core.vector_store import",
            "from document_processor import": "from .core.document_processor import",
            "from embedding_manager import": "from .core.embedding_manager import",
            "from llm_providers import": "from .core.llm_providers import",
        }

        for old_import, new_import in import_updates.items():
            content = content.replace(old_import, new_import)

        with open(app_file, "w") as f:
            f.write(content)

        print(f"🔄 Updated imports in: {app_file}")


def create_new_dockerfile():
    """Create updated Dockerfile for new structure"""
    dockerfile_content = """# RAG Learning Playground Docker Image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    curl \\
    && rm -rf /var/lib/apt/lists/* \\
    && apt-get clean

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/

# Create directories for data persistence
RUN mkdir -p /app/data

# Create non-root user for security
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \\
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Run the application
CMD ["streamlit", "run", "src/rag_playground/app.py", \\
     "--server.address", "0.0.0.0", \\
     "--server.port", "8501", \\
     "--server.headless", "true", \\
     "--browser.gatherUsageStats", "false"]
"""

    with open("docker/Dockerfile", "w") as f:
        f.write(dockerfile_content)
    print("🐳 Updated Dockerfile for new structure")


def create_new_docker_compose():
    """Create updated docker-compose.yml for new structure"""
    compose_content = """version: '3.8'

services:
  rag-playground:
    build:
      context: ..
      dockerfile: docker/Dockerfile
    container_name: rag-learning-playground
    ports:
      - "8501:8501"
    volumes:
      - rag_data:/app/data
    environment:
      - PYTHONPATH=/app/src
      - STREAMLIT_SERVER_HEADLESS=true
      - STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8501/_stcore/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 10s

volumes:
  rag_data:
"""

    with open("docker/docker-compose.yml", "w") as f:
        f.write(compose_content)
    print("🐳 Updated docker-compose.yml for new structure")


def create_project_readme():
    """Create a new project README"""
    readme_content = """# RAG Learning Playground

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
"""

    with open("README.md", "w") as f:
        f.write(readme_content)
    print("📖 Created new project README.md")


def main():
    """Main restructuring function"""
    print("🏗️  Restructuring RAG Learning Playground...")
    print("=" * 50)

    # Create directory structure
    create_directory_structure()

    # Move files to new locations
    move_files()

    # Create Python package files
    create_init_files()

    # Update imports
    update_imports_in_app()

    # Update Docker files
    create_new_dockerfile()
    create_new_docker_compose()

    # Create new README
    create_project_readme()

    print("\n✅ Project restructuring complete!")
    print("\n📁 New project structure:")
    print("   src/rag_playground/     - Main application")
    print("   docker/                 - Docker deployment")
    print("   docs/                   - Documentation")
    print("   scripts/                - Setup scripts")
    print("   data/                   - Runtime data")
    print("   models/                 - Model storage")

    print("\n🚀 To run the application:")
    print("   Docker: cd docker && docker-compose up --build")
    print("   Local:  streamlit run src/rag_playground/app.py")


if __name__ == "__main__":
    main()
