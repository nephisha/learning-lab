"""
Document processing utilities
"""

from typing import List, Tuple
import streamlit as st
import PyPDF2
import io


class DocumentProcessor:
    """Handles document chunking and processing"""

    @staticmethod
    def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
        """Split text into chunks with overlap"""
        if not text.strip():
            return []

        chunks = []
        step = max(1, chunk_size - chunk_overlap)  # Ensure step is at least 1

        for i in range(0, len(text), step):
            chunk = text[i : i + chunk_size]
            if chunk.strip():
                chunks.append(chunk.strip())

        return chunks

    @staticmethod
    def process_uploaded_file(uploaded_file) -> str:
        """Process uploaded file and extract text"""
        try:
            if uploaded_file.type == "text/plain":
                return str(uploaded_file.read(), "utf-8")
            elif uploaded_file.type == "text/markdown":
                return str(uploaded_file.read(), "utf-8")
            elif uploaded_file.type == "application/pdf":
                return DocumentProcessor._extract_pdf_text(uploaded_file)
            else:
                st.error(f"Unsupported file type: {uploaded_file.type}")
                return ""
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")
            return ""

    @staticmethod
    def _extract_pdf_text(uploaded_file) -> str:
        """Extract text from PDF file"""
        try:
            # Create a PDF reader object
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(uploaded_file.read()))

            # Extract text from all pages
            text = ""
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                text += page.extract_text() + "\n"

            return text.strip()
        except Exception as e:
            st.error(f"Error extracting text from PDF: {str(e)}")
            return ""

    @staticmethod
    def get_text_stats(text: str) -> dict:
        """Get statistics about the text"""
        return {
            "characters": len(text),
            "words": len(text.split()),
            "lines": len(text.split("\n")),
        }

    @staticmethod
    def get_chunk_stats(chunks: List[str]) -> dict:
        """Get statistics about chunks"""
        if not chunks:
            return {"count": 0, "avg_length": 0, "min_length": 0, "max_length": 0}

        lengths = [len(chunk) for chunk in chunks]
        return {
            "count": len(chunks),
            "avg_length": sum(lengths) / len(lengths),
            "min_length": min(lengths),
            "max_length": max(lengths),
        }
