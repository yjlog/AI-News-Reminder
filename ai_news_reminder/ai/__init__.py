from ai_news_reminder.ai.base import AIProvider, AIProviderError
from ai_news_reminder.ai.provider import LiteLLMProvider
from ai_news_reminder.config import AIConfig


def create_provider(ai_config: AIConfig) -> AIProvider:
    return LiteLLMProvider(
        model=ai_config.model,
        api_key=ai_config.api_key,
        base_url=ai_config.base_url,
        temperature=ai_config.temperature,
        max_retries=ai_config.max_retries,
    )


__all__ = ["AIProvider", "AIProviderError", "LiteLLMProvider", "create_provider"]
