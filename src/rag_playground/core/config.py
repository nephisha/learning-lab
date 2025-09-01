"""
Configuration settings for RAG Learning Playground
"""

import os
from typing import Dict, List

# Groq API Configuration
GROQ_API_BASE = "https://api.groq.com/openai/v1"


# Load API key from environment or config file
def load_groq_api_key():
    """Load Groq API key from environment or .env file"""
    # First try environment variable
    api_key = os.getenv("GROQ_API_KEY", "")

    # If not found, try loading from .env file
    if not api_key:
        try:
            with open(".env", "r") as f:
                for line in f:
                    if line.startswith("GROQ_API_KEY="):
                        api_key = line.split("=", 1)[1].strip().strip("\"'")
                        break
        except FileNotFoundError:
            pass

    return api_key


GROQ_API_KEY = load_groq_api_key()

# Available Groq models
GROQ_MODELS = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "llama-3.3-70b-versatile",
    "llama-3.1-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
    "gemma-7b-it",
]

# Ollama Embedding models (local)
OLLAMA_EMBEDDING_MODELS = [
    "nomic-embed-text",
    "all-minilm",
    "bge-large",
    "bge-base",
    "mxbai-embed-large",
]

# Sentence Transformers models (as fallback/alternative)
SENTENCE_TRANSFORMER_MODELS = [
    "all-MiniLM-L6-v2",
    "all-mpnet-base-v2",
    "paraphrase-MiniLM-L6-v2",
]

# Model descriptions and sizes
EMBEDDING_MODEL_INFO = {
    "all-MiniLM-L6-v2": {
        "description": "Fast and lightweight (384 dimensions)",
        "size": "90MB",
        "dimensions": 384,
        "recommended": True,
    },
    "all-mpnet-base-v2": {
        "description": "High quality embeddings (768 dimensions)",
        "size": "420MB",
        "dimensions": 768,
        "recommended": True,
    },
    "paraphrase-MiniLM-L6-v2": {
        "description": "Good for paraphrase detection (384 dimensions)",
        "size": "90MB",
        "dimensions": 384,
        "recommended": False,
    },
}

# Additional sentence-transformers models
ADDITIONAL_ST_MODELS = [
    "all-distilroberta-v1",
]

# Default settings
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_RETRIEVAL_K = 3
DEFAULT_OLLAMA_ENDPOINT = "http://localhost:11434"

# Default model selections
DEFAULT_LLM_PROVIDER = "groq"
DEFAULT_LLM_MODEL = "llama-3.1-8b-instant"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# LLM Provider options
LLM_PROVIDERS = {"groq": "Groq Cloud", "ollama": "Ollama Local"}
