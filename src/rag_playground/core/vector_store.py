"""
Vector store management using ChromaDB
"""

import chromadb
import streamlit as st
import time
from typing import List, Dict, Any, Optional
import numpy as np


class VectorStore:
    """Manages ChromaDB vector store operations"""

    def __init__(self):
        try:
            # Use ephemeral client for simplicity and reliability
            self.client = chromadb.EphemeralClient()
            self.collection = None
            self.collection_name = None
        except Exception:
            # Fallback to regular client
            self.client = chromadb.Client()
            self.collection = None
            self.collection_name = None

    def create_collection(
        self, name: str = None, metadata: Dict[str, Any] = None
    ) -> str:
        """Create a new collection"""
        if name is None:
            name = f"rag_learning_{int(time.time())}"

        try:
            # Clean up any existing collection first
            self._cleanup_existing_collection(name)

            # Create new collection
            self.collection = self.client.create_collection(
                name=name, metadata=metadata or {}
            )
            self.collection_name = name
            return name

        except Exception as e:
            raise Exception(f"Failed to create collection: {str(e)}")

    def _cleanup_existing_collection(self, name: str):
        """Helper method to clean up existing collection"""
        try:
            # Try to get the collection first
            existing_collection = self.client.get_collection(name=name)
            if existing_collection:
                self.client.delete_collection(name=name)
        except Exception:
            # Collection doesn't exist or other error, which is fine
            pass

    def add_documents(
        self,
        documents: List[str],
        embeddings: np.ndarray,
        metadata: List[Dict[str, Any]] = None,
    ) -> None:
        """Add documents to the collection"""
        if not self.collection:
            raise ValueError("No collection created")

        try:
            ids = [f"doc_{i}" for i in range(len(documents))]

            # Ensure we have proper metadata for each document
            if metadata is None:
                metadata = [
                    {"chunk_id": i, "source": "user_input"}
                    for i in range(len(documents))
                ]
            else:
                # Ensure each metadata dict has at least one key
                for i, meta in enumerate(metadata):
                    if not meta or len(meta) == 0:
                        metadata[i] = {"chunk_id": i, "source": "user_input"}

            self.collection.add(
                documents=documents,
                embeddings=embeddings.tolist(),
                ids=ids,
                metadatas=metadata,
            )
        except Exception as e:
            raise Exception(f"Failed to add documents: {str(e)}")

    def query(
        self,
        query_text: str = None,
        query_embedding: np.ndarray = None,
        n_results: int = 5,
    ) -> Dict[str, Any]:
        """Query the collection"""
        if not self.collection:
            raise ValueError("No collection available")

        try:
            if query_text:
                results = self.collection.query(
                    query_texts=[query_text], n_results=n_results
                )
            elif query_embedding is not None:
                results = self.collection.query(
                    query_embeddings=[query_embedding.tolist()], n_results=n_results
                )
            else:
                raise ValueError(
                    "Either query_text or query_embedding must be provided"
                )

            return results
        except Exception as e:
            raise Exception(f"Failed to query collection: {str(e)}")

    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the current collection"""
        if not self.collection:
            return {"exists": False}

        try:
            collection_data = self.collection.get()
            return {
                "exists": True,
                "name": self.collection_name,
                "count": len(collection_data.get("documents", [])),
                "metadata": self.collection.metadata,
            }
        except Exception as e:
            return {"exists": False, "error": str(e)}

    def get_all_documents(self) -> Dict[str, Any]:
        """Get all documents from the collection"""
        if not self.collection:
            return {"documents": [], "embeddings": [], "ids": []}

        try:
            return self.collection.get()
        except Exception as e:
            raise Exception(f"Failed to get documents: {str(e)}")

    def delete_collection(self) -> None:
        """Delete the current collection"""
        if self.collection and self.collection_name:
            try:
                self.client.delete_collection(name=self.collection_name)
                self.collection = None
                self.collection_name = None
            except Exception as e:
                raise Exception(f"Failed to delete collection: {str(e)}")

    def list_collections(self) -> List[str]:
        """List all collections"""
        try:
            collections = self.client.list_collections()
            return [col.name for col in collections]
        except Exception as e:
            st.error(f"Failed to list collections: {str(e)}")
            return []
