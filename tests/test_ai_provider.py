from unittest.mock import MagicMock, patch

import pytest

from ai_news_reminder.ai.base import AIProvider, AIProviderError
from ai_news_reminder.ai.provider import LiteLLMProvider


class TestAIProviderError:
    def test_is_exception(self):
        with pytest.raises(Exception):
            raise AIProviderError("test")


class TestLiteLLMProvider:
    def _make_provider(self, **kwargs):
        return LiteLLMProvider(**kwargs)

    def test_default_params(self):
        p = self._make_provider()
        assert p.model == "gpt-4o-mini"
        assert p.temperature == 0.3
        assert p.max_retries == 3
        assert p.api_key is None

    def test_custom_params(self):
        p = self._make_provider(
            model="anthropic/claude-3-haiku",
            api_key="test-key",
            base_url="http://localhost:11434",
            temperature=0.5,
            max_retries=5,
        )
        assert p.model == "anthropic/claude-3-haiku"
        assert p.api_key == "test-key"
        assert p.base_url == "http://localhost:11434"
        assert p.temperature == 0.5
        assert p.max_retries == 5

    @patch("ai_news_reminder.ai.provider.litellm")
    def test_complete_returns_content(self, mock_litellm):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Hello, world!"
        mock_litellm.completion.return_value = mock_response

        p = self._make_provider()
        result = p.complete("Say hello")
        assert result == "Hello, world!"
        mock_litellm.completion.assert_called_once()

    @patch("ai_news_reminder.ai.provider.litellm")
    def test_complete_includes_system_message(self, mock_litellm):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "OK"
        mock_litellm.completion.return_value = mock_response

        p = self._make_provider()
        p.complete("Summarize this", system="You are a helpful assistant")

        call_kwargs = mock_litellm.completion.call_args
        messages = call_kwargs.kwargs["messages"]
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    @patch("ai_news_reminder.ai.provider.litellm")
    def test_complete_passes_api_key(self, mock_litellm):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "OK"
        mock_litellm.completion.return_value = mock_response

        p = self._make_provider(api_key="sk-test")
        p.complete("test")

        call_kwargs = mock_litellm.completion.call_args
        assert call_kwargs.kwargs["api_key"] == "sk-test"

    @patch("ai_news_reminder.ai.provider.litellm")
    def test_complete_raises_ai_provider_error_on_api_error(self, mock_litellm):
        from litellm.exceptions import APIError

        mock_litellm.completion.side_effect = APIError(
            message="API Error", llm_provider="openai", model="gpt-4o-mini", status_code=500
        )

        p = self._make_provider()
        with pytest.raises(AIProviderError, match="API error"):
            p.complete("test")

    @patch("ai_news_reminder.ai.provider.litellm")
    def test_complete_raises_ai_provider_error_on_auth_error(self, mock_litellm):
        from litellm.exceptions import AuthenticationError

        mock_litellm.completion.side_effect = AuthenticationError(
            message="Auth Error", llm_provider="openai", model="gpt-4o-mini"
        )

        p = self._make_provider()
        with pytest.raises(AIProviderError, match="Authentication"):
            p.complete("test")

    @patch("ai_news_reminder.ai.provider.litellm")
    def test_estimate_tokens_uses_litellm(self, mock_litellm):
        mock_litellm.token_counter.return_value = 42

        p = self._make_provider()
        result = p.estimate_tokens("Some text here")
        assert result == 42
        mock_litellm.token_counter.assert_called_once_with(
            model="gpt-4o-mini", text="Some text here"
        )

    @patch("ai_news_reminder.ai.provider.litellm")
    def test_estimate_tokens_fallback_on_error(self, mock_litellm):
        mock_litellm.token_counter.side_effect = Exception("tiktoken not available")

        p = self._make_provider()
        result = p.estimate_tokens("Hello world")
        assert result == 2  # len("Hello world") // 4

    @patch("ai_news_reminder.ai.provider.litellm")
    def test_get_model_context_window(self, mock_litellm):
        mock_litellm.get_model_info.return_value = {"max_input_tokens": 128000}

        p = self._make_provider()
        result = p.get_model_context_window()
        assert result == 128000

    @patch("ai_news_reminder.ai.provider.litellm")
    def test_get_model_context_window_fallback(self, mock_litellm):
        mock_litellm.get_model_info.side_effect = Exception("Unknown model")

        p = self._make_provider()
        result = p.get_model_context_window()
        assert result == 8192

    def test_max_input_tokens_is_60_percent(self):
        p = self._make_provider()
        with patch.object(p, "get_model_context_window", return_value=100000):
            assert p.max_input_tokens() == 60000

    @patch("ai_news_reminder.ai.provider.litellm")
    def test_complete_no_api_key_when_none(self, mock_litellm):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "OK"
        mock_litellm.completion.return_value = mock_response

        p = self._make_provider(api_key=None)
        p.complete("test")

        call_kwargs = mock_litellm.completion.call_args
        assert "api_key" not in call_kwargs.kwargs


class TestCreateProvider:
    def test_creates_litellm_provider(self):
        from ai_news_reminder.ai import create_provider
        from ai_news_reminder.config import AIConfig

        cfg = AIConfig(model="gpt-4o-mini", temperature=0.5)
        provider = create_provider(cfg)
        assert isinstance(provider, LiteLLMProvider)
        assert provider.model == "gpt-4o-mini"
        assert provider.temperature == 0.5
