"""
Embeddings module for generating vector representations using Ollama.
"""

import time
from typing import List
import ollama
from config.settings import settings


class OllamaEmbeddings:
    """Wrapper for Ollama embeddings API with retry logic."""

    def __init__(self, model: str = None, base_url: str = None):
        """
        Initialize Ollama embeddings.

        Args:
            model: Embedding model name (default from settings)
            base_url: Ollama API base URL (default from settings)
        """
        self.model = model or settings.EMBEDDING_MODEL
        self.base_url = base_url or settings.OLLAMA_BASE_URL
        self.client = ollama.Client(host=self.base_url)

    def check_model_availability(self) -> bool:
        """
        Check if the embedding model is available.

        Returns:
            True if model is available, False otherwise
        """
        try:
            available_models = self.client.list()
            model_names = [model['name'] for model in available_models.get('models', [])]
            return any(self.model in name for name in model_names)
        except Exception as e:
            print(f"Error checking model availability: {e}")
            return False

    def generate_embedding(self, text: str, max_retries: int = 3) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Input text to embed
            max_retries: Maximum number of retry attempts

        Returns:
            Embedding vector as list of floats

        Raises:
            Exception: If embedding generation fails after retries
        """
        for attempt in range(max_retries):
            try:
                response = self.client.embeddings(
                    model=self.model,
                    prompt=text
                )
                return response['embedding']
            except Exception as e:
                if attempt == max_retries - 1:
                    raise Exception(f"Failed to generate embedding after {max_retries} attempts: {e}")
                # Exponential backoff
                time.sleep(2 ** attempt)

    def generate_embeddings(self, texts: List[str], batch_size: int = 10) -> List[List[float]]:
        """
        Generate embeddings for multiple texts with batching.

        Args:
            texts: List of input texts to embed
            batch_size: Number of texts to process at once

        Returns:
            List of embedding vectors
        """
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            for text in batch:
                embedding = self.generate_embedding(text)
                embeddings.append(embedding)
        return embeddings

    def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a query.

        Args:
            query: Query text to embed

        Returns:
            Embedding vector
        """
        return self.generate_embedding(query)

    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple documents.

        Args:
            documents: List of document texts to embed

        Returns:
            List of embedding vectors
        """
        return self.generate_embeddings(documents)
