import logging

import litellm
from litellm.exceptions import (
    APIError,
    AuthenticationError,
    RateLimitError,
)

from ai_news_reminder.ai.base import AIProvider, AIProviderError

logger = logging.getLogger(__name__)


class LiteLLMProvider(AIProvider):
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.3,
        max_retries: int = 3,
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.temperature = temperature
        self.max_retries = max_retries

    def complete(self, prompt: str, system: str | None = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_retries": self.max_retries,
        }
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["api_base"] = self.base_url

        try:
            response = litellm.completion(**kwargs)
            return response.choices[0].message.content
        except APIError as e:
            raise AIProviderError(f"API error from {self.model}: {e}") from e
        except AuthenticationError as e:
            raise AIProviderError(f"Authentication failed for {self.model}: {e}") from e
        except RateLimitError as e:
            raise AIProviderError(f"Rate limited by {self.model}: {e}") from e
        except Exception as e:
            raise AIProviderError(f"Provider error ({self.model}): {e}") from e

    def estimate_tokens(self, text: str) -> int:
        try:
            return litellm.token_counter(model=self.model, text=text)
        except Exception:
            return len(text) // 4

    def get_model_context_window(self) -> int:
        try:
            info = litellm.get_model_info(model=self.model)
            return info.get("max_input_tokens", 8192) or 8192
        except Exception:
            return 8192
