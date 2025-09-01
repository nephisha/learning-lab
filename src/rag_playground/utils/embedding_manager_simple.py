"""
Simple embedding manager with sentence-transformers fallback
"""

import streamlit as st
import numpy as np
import requests
from typing import List
from sentence_transformers import SentenceTransformer


class SimpleEmbeddingManager:
    """Simple embedding manager that uses sentence-transformers as primary option"""

    def __init__(self):
        self.current_model = None
        self.current_model_name = None

    def get_available_models(self) -> List[str]:
        """Get list of available embedding models"""
        return [
            "all-MiniLM-L6-v2",
            "all-mpnet-base-v2",
            "paraphrase-MiniLM-L6-v2",
        ]

    def set_model(self, model_name: str):
        """Set the current embedding model"""
        try:
            with st.spinner(f"Loading {model_name}..."):
                self.current_model = SentenceTransformer(model_name)
                self.current_model_name = model_name
        except Exception as e:
            raise Exception(f"Failed to load model {model_name}: {str(e)}")

    def encode_documents(self, documents: List[str]) -> np.ndarray:
        """Encode documents into embeddings"""
        if not self.current_model:
            raise ValueError("No embedding model set")

        try:
            progress_bar = st.progress(0)
            status_text = st.empty()

            status_text.text(f"Encoding with {self.current_model_name}...")
            embeddings = self.current_model.encode(documents, show_progress_bar=False)

            progress_bar.progress(1.0)
            status_text.text("Encoding complete!")

            progress_bar.empty()
            status_text.empty()

            return np.array(embeddings)
        except Exception as e:
            raise Exception(f"Failed to encode documents: {str(e)}")

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query into embedding"""
        if not self.current_model:
            raise ValueError("No embedding model set")

        try:
            embedding = self.current_model.encode([query])
            return np.array(embedding[0])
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
                "provider": "Sentence Transformers",
            }
        except Exception:
            return {
                "name": self.current_model_name,
                "dimensions": "Unknown",
                "provider": "Sentence Transformers",
            }
