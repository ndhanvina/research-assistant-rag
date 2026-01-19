"""
LLM interface module for Ollama integration.
"""

import time
from typing import Optional, Iterator
import ollama
from config.settings import settings


class OllamaLLM:
    """Wrapper for Ollama LLM API with retry logic."""

    def __init__(
        self,
        model: str = None,
        temperature: float = None,
        base_url: str = None
    ):
        """
        Initialize Ollama LLM.

        Args:
            model: LLM model name (default from settings)
            temperature: Sampling temperature (default from settings)
            base_url: Ollama API base URL (default from settings)
        """
        self.model = model or settings.LLM_MODEL
        self.temperature = temperature or settings.TEMPERATURE
        self.base_url = base_url or settings.OLLAMA_BASE_URL
        self.client = ollama.Client(host=self.base_url)

    def check_model_availability(self) -> bool:
        """
        Check if the LLM model is available.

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

    def check_connection(self) -> bool:
        """
        Check if Ollama server is reachable.

        Returns:
            True if connection successful, False otherwise
        """
        try:
            self.client.list()
            return True
        except Exception:
            return False

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_retries: int = 3
    ) -> str:
        """
        Generate text completion from prompt.

        Args:
            prompt: Input prompt for generation
            system_prompt: Optional system prompt for instructions
            max_retries: Maximum number of retry attempts

        Returns:
            Generated text response

        Raises:
            Exception: If generation fails after retries
        """
        messages = []

        if system_prompt:
            messages.append({
                'role': 'system',
                'content': system_prompt
            })

        messages.append({
            'role': 'user',
            'content': prompt
        })

        for attempt in range(max_retries):
            try:
                response = self.client.chat(
                    model=self.model,
                    messages=messages,
                    options={
                        'temperature': self.temperature
                    }
                )
                return response['message']['content']
            except Exception as e:
                if attempt == max_retries - 1:
                    raise Exception(f"Failed to generate response after {max_retries} attempts: {e}")
                # Exponential backoff
                time.sleep(2 ** attempt)

    def stream_generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None
    ) -> Iterator[str]:
        """
        Generate text completion with streaming.

        Args:
            prompt: Input prompt for generation
            system_prompt: Optional system prompt for instructions

        Yields:
            Text chunks as they are generated
        """
        messages = []

        if system_prompt:
            messages.append({
                'role': 'system',
                'content': system_prompt
            })

        messages.append({
            'role': 'user',
            'content': prompt
        })

        try:
            stream = self.client.chat(
                model=self.model,
                messages=messages,
                stream=True,
                options={
                    'temperature': self.temperature
                }
            )

            for chunk in stream:
                if 'message' in chunk and 'content' in chunk['message']:
                    yield chunk['message']['content']

        except Exception as e:
            raise Exception(f"Failed to generate streaming response: {e}")

    def generate_with_context(
        self,
        query: str,
        context: str,
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Generate response with provided context.

        Args:
            query: User query
            context: Context information
            system_prompt: Optional system prompt

        Returns:
            Generated response
        """
        prompt = f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
        return self.generate(prompt, system_prompt)
