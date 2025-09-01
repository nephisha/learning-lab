.PHONY: setup install run clean test lint format

# Setup the project
setup:
	@echo "🧠 Setting up RAG Learning Playground..."
	python setup.py

# Install dependencies only
install:
	@echo "📦 Installing dependencies..."
	uv venv
	uv pip install streamlit chromadb sentence-transformers plotly numpy requests PyPDF2 python-dotenv scikit-learn umap-learn

# Run the application
run:
	@echo "🚀 Starting RAG Learning Playground..."
	uv run streamlit run app.py

# Clean up generated files
clean:
	@echo "🧹 Cleaning up..."
	rm -rf .venv
	rm -rf __pycache__
	rm -rf *.egg-info
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -delete

# Run tests (when implemented)
test:
	@echo "🧪 Running tests..."
	uv run pytest

# Lint code
lint:
	@echo "🔍 Linting code..."
	uv run ruff check .

# Format code
format:
	@echo "✨ Formatting code..."
	uv run black .
	uv run ruff check --fix .

# Install Ollama models
ollama-setup:
	@echo "🤖 Setting up Ollama models..."
	ollama pull llama2
	ollama pull mistral

# Show help
help:
	@echo "Available commands:"
	@echo "  setup        - Complete project setup"
	@echo "  install      - Install dependencies only"
	@echo "  run          - Run the application"
	@echo "  clean        - Clean up generated files"
	@echo "  test         - Run tests"
	@echo "  lint         - Lint code"
	@echo "  format       - Format code"
	@echo "  ollama-setup - Install Ollama models"
	@echo "  help         - Show this help"