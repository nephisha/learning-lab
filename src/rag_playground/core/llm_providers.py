"""
LLM Provider implementations for different services
"""

import requests
import streamlit as st
from typing import List, Dict, Optional
from config import GROQ_API_BASE, GROQ_MODELS, DEFAULT_OLLAMA_ENDPOINT


class LLMProvider:
    """Base class for LLM providers"""

    def __init__(self, name: str):
        self.name = name

    def get_available_models(self) -> List[str]:
        """Get list of available models"""
        raise NotImplementedError

    def generate_response(self, prompt: str, model: str, **kwargs) -> str:
        """Generate response from the model"""
        raise NotImplementedError


class GroqProvider(LLMProvider):
    """Groq Cloud API provider"""

    def __init__(self, api_key: str):
        super().__init__("Groq Cloud")
        self.api_key = api_key
        self.base_url = GROQ_API_BASE

    def get_available_models(self) -> List[str]:
        """Get available Groq models"""
        if not self.api_key:
            return []
        return GROQ_MODELS

    def generate_response(self, prompt: str, model: str, **kwargs) -> str:
        """Generate response using Groq API"""
        if not self.api_key:
            raise ValueError("Groq API key not provided")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        data = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 1000),
        }

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=data,
                timeout=30,
            )

            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"]
            else:
                error_msg = f"Groq API error: {response.status_code}"
                if response.text:
                    error_msg += f" - {response.text}"
                raise Exception(error_msg)

        except requests.RequestException as e:
            raise Exception(f"Network error calling Groq API: {str(e)}")


class OllamaProvider(LLMProvider):
    """Local Ollama provider"""

    def __init__(self, endpoint: str = DEFAULT_OLLAMA_ENDPOINT):
        super().__init__("Ollama Local")
        self.endpoint = endpoint

    def get_available_models(self) -> List[str]:
        """Get available Ollama models"""
        try:
            response = requests.get(f"{self.endpoint}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                return [model["name"] for model in models]
        except requests.RequestException:
            pass
        return []

    def generate_response(self, prompt: str, model: str, **kwargs) -> str:
        """Generate response using Ollama API"""
        data = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", 0.7),
                "num_predict": kwargs.get("max_tokens", 1000),
                "num_ctx": 4096,  # Context window
                "num_thread": 8,  # Use more CPU threads
                "repeat_penalty": 1.1,  # Reduce repetition
                "top_k": 40,
                "top_p": 0.9,
            },
        }

        try:
            response = requests.post(
                f"{self.endpoint}/api/generate", json=data, timeout=180
            )

            if response.status_code == 200:
                result = response.json()
                return result["response"]
            else:
                error_msg = f"Ollama API error: {response.status_code}"
                if response.text:
                    error_msg += f" - {response.text}"
                raise Exception(error_msg)

        except requests.RequestException as e:
            raise Exception(f"Network error calling Ollama API: {str(e)}")


def get_llm_provider(provider_type: str, **kwargs) -> Optional[LLMProvider]:
    """Factory function to get LLM provider"""
    if provider_type == "groq":
        api_key = kwargs.get("api_key")
        if not api_key:
            return None
        return GroqProvider(api_key)
    elif provider_type == "ollama":
        endpoint = kwargs.get("endpoint", DEFAULT_OLLAMA_ENDPOINT)
        return OllamaProvider(endpoint)
    else:
        return None
