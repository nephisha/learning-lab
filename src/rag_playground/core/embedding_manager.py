"""
Embedding management for Ollama local models with sentence-transformers fallback
"""

import streamlit as st
import numpy as np
import requests
import json
from typing import List
from config import (
    OLLAMA_EMBEDDING_MODELS,
    EMBEDDING_MODEL_INFO,
    DEFAULT_OLLAMA_ENDPOINT,
    SENTENCE_TRANSFORMER_MODELS,
)

# Try to import sentence-transformers as fallback
try:
    from sentence_transformers import SentenceTransformer

    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


class EmbeddingManager:
    """Manages Ollama embedding models and operations with sentence-transformers fallback"""

    def __init__(self, ollama_endpoint: str = DEFAULT_OLLAMA_ENDPOINT):
        self.ollama_endpoint = ollama_endpoint
        self.current_model_name = None
        self.use_sentence_transformers = False
        self.sentence_transformer_model = None

    def get_available_models(self) -> List[str]:
        """Get list of available embedding models"""
        models = OLLAMA_EMBEDDING_MODELS.copy()
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            models.extend([f"st:{model}" for model in SENTENCE_TRANSFORMER_MODELS])
        return models

    def get_installed_models(self) -> List[str]:
        """Get list of actually installed Ollama models"""
        try:
            response = requests.get(f"{self.ollama_endpoint}/api/tags")
            if response.status_code == 200:
                models = response.json().get("models", [])
                # Filter for embedding models
                installed_embedding_models = []
                for model in models:
                    model_name = model["name"].split(":")[0]  # Remove tag
                    if model_name in OLLAMA_EMBEDDING_MODELS:
                        installed_embedding_models.append(model_name)
                return installed_embedding_models
            return []
        except Exception:
            return []

    def ensure_model_available(self, model_name: str) -> bool:
        """Ensure model is available, pull if needed"""
        try:
            # Check if model exists
            response = requests.post(
                f"{self.ollama_endpoint}/api/show", json={"name": model_name}
            )

            if response.status_code == 200:
                return True

            # Model doesn't exist, try to pull it
            st.info(f"Downloading embedding model: {model_name}")
            pull_response = requests.post(
                f"{self.ollama_endpoint}/api/pull",
                json={"name": model_name},
                stream=True,
            )

            if pull_response.status_code == 200:
                # Show progress
                progress_bar = st.progress(0)
                status_text = st.empty()

                for line in pull_response.iter_lines():
                    if line:
                        try:
                            data = json.loads(line)
                            if "status" in data:
                                status_text.text(f"Status: {data['status']}")
                            if "completed" in data and "total" in data:
                                progress = data["completed"] / data["total"]
                                progress_bar.progress(progress)
                        except json.JSONDecodeError:
                            continue

                progress_bar.empty()
                status_text.empty()
                st.success(f"Successfully downloaded {model_name}")
                return True

            return False

        except Exception as e:
            st.error(f"Failed to ensure model availability: {e}")
            return False

    def set_model(self, model_name: str, test_model: bool = True):
        """Set the current embedding model"""
        if not self.ensure_model_available(model_name):
            raise Exception(f"Model {model_name} is not available")

        if test_model:
            # Test the model with a simple embedding (longer timeout for first load)
            try:
                test_response = requests.post(
                    f"{self.ollama_endpoint}/api/embeddings",
                    json={"model": model_name, "prompt": "test"},
                    timeout=60,  # Increased timeout for first-time loading
                )
                if test_response.status_code != 200:
                    raise Exception(
                        f"Model {model_name} failed test: {test_response.text}"
                    )
            except requests.exceptions.Timeout:
                raise Exception(
                    f"Model {model_name} is taking longer than 60 seconds to load. This might indicate an issue with Ollama or the model."
                )
            except Exception as e:
                raise Exception(f"Failed to test model {model_name}: {str(e)}")

        self.current_model_name = model_name

    def encode_documents(self, documents: List[str]) -> np.ndarray:
        """Encode documents into embeddings using Ollama"""
        if not self.current_model_name:
            raise ValueError("No embedding model set")

        try:
            embeddings = []

            # Show progress for any document set > 1
            progress_bar = st.progress(0)
            status_text = st.empty()

            status_text.text(f"Loading {self.current_model_name} model...")

            for i, doc in enumerate(documents):
                progress = (i + 1) / len(documents)
                progress_bar.progress(progress)
                status_text.text(
                    f"Encoding document {i + 1}/{len(documents)} (Model: {self.current_model_name})"
                )

                try:
                    response = requests.post(
                        f"{self.ollama_endpoint}/api/embeddings",
                        json={"model": self.current_model_name, "prompt": doc},
                        timeout=60,  # Increased timeout for model loading
                    )

                    if response.status_code == 200:
                        embedding = response.json()["embedding"]
                        embeddings.append(embedding)
                    else:
                        raise Exception(
                            f"Failed to get embedding for document {i}: {response.text}"
                        )
                except requests.exceptions.Timeout:
                    raise Exception(
                        f"Timeout while encoding document {i + 1}. The model might be loading for the first time."
                    )
                except requests.exceptions.RequestException as e:
                    raise Exception(
                        f"Network error while encoding document {i + 1}: {str(e)}"
                    )

            progress_bar.empty()
            status_text.empty()

            return np.array(embeddings)

        except Exception as e:
            raise Exception(f"Failed to encode documents: {str(e)}")

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query into embedding using Ollama"""
        if not self.current_model_name:
            raise ValueError("No embedding model set")

        try:
            response = requests.post(
                f"{self.ollama_endpoint}/api/embeddings",
                json={"model": self.current_model_name, "prompt": query},
            )

            if response.status_code == 200:
                embedding = response.json()["embedding"]
                return np.array(embedding)
            else:
                raise Exception(f"Failed to get embedding: {response.text}")

        except Exception as e:
            raise Exception(f"Failed to encode query: {str(e)}")

    def get_model_info(self) -> dict:
        """Get information about the current model"""
        if not self.current_model_name:
            return {"name": None, "dimensions": None}

        try:
            # Get embedding dimension by encoding a test string
            test_embedding = self.encode_query("test")
            return {
                "name": self.current_model_name,
                "dimensions": len(test_embedding),
                "provider": "Ollama (Local)",
            }
        except Exception:
            return {
                "name": self.current_model_name,
                "dimensions": "Unknown",
                "provider": "Ollama (Local)",
            }
