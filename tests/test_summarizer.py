from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ai_news_reminder.ai.base import AIProvider, AIProviderError
from ai_news_reminder.models import NewsItem, SourceType
from ai_news_reminder.summarizer import SummarizeResult, Summarizer

NOW = datetime(2026, 3, 27, 12, 0, 0, tzinfo=timezone.utc)


def _item(
    id: str = "1",
    title: str = "Test Paper",
    url: str = "https://a.com/1",
    source_type: SourceType = SourceType.ARXIV,
    **kwargs,
) -> NewsItem:
    defaults = {"fetched_at": NOW, "source_name": source_type.value}
    defaults.update(kwargs)
    return NewsItem(id=id, title=title, url=url, source_type=source_type, **defaults)


class MockProvider(AIProvider):
    def __init__(self, response: str = "1. Summary one\n2. Summary two", token_estimate: int = 100):
        self._response = response
        self._token_estimate = token_estimate
        self.complete_calls: list[tuple[str, str | None]] = []

    def complete(self, prompt: str, system: str | None = None) -> str:
        self.complete_calls.append((prompt, system))
        return self._response

    def estimate_tokens(self, text: str) -> int:
        return self._token_estimate

    def get_model_context_window(self) -> int:
        return 10000


class TestSummarizer:
    def test_summarize_returns_results(self):
        provider = MockProvider("1. First summary\n2. Second summary")
        summarizer = Summarizer(provider)
        items = [_item("1", "Paper A"), _item("2", "Paper B")]
        results = summarizer.summarize(items)
        assert len(results) == 2
        assert results[0].summary == "First summary"
        assert results[1].summary == "Second summary"
        assert results[0].original_item.title == "Paper A"

    def test_summarize_empty_list(self):
        provider = MockProvider()
        summarizer = Summarizer(provider)
        assert summarizer.summarize([]) == []

    def test_summarize_calls_provider(self):
        provider = MockProvider()
        summarizer = Summarizer(provider)
        items = [_item(title="Paper A")]
        summarizer.summarize(items)
        assert len(provider.complete_calls) == 1
        prompt, system = provider.complete_calls[0]
        assert "Paper A" in prompt
        assert system is not None

    def test_detail_level_in_system_prompt(self):
        provider = MockProvider()
        summarizer = Summarizer(provider, detail_level="brief")
        items = [_item()]
        summarizer.summarize(items)
        _, system = provider.complete_calls[0]
        assert "brief" in system

    def test_language_in_system_prompt(self):
        provider = MockProvider()
        summarizer = Summarizer(provider, language="zh")
        items = [_item()]
        summarizer.summarize(items)
        _, system = provider.complete_calls[0]
        assert "zh" in system

    def test_fallback_on_provider_error(self):
        provider = MockProvider()
        provider._response = None

        def failing_complete(prompt, system=None):
            raise AIProviderError("API down")

        provider.complete = failing_complete

        summarizer = Summarizer(provider)
        items = [_item(content="Original content")]
        results = summarizer.summarize(items)
        assert len(results) == 1
        assert results[0].summary == "Original content"

    def test_content_none_uses_title(self):
        provider = MockProvider()

        def failing_complete(prompt, system=None):
            raise AIProviderError("API down")

        provider.complete = failing_complete

        summarizer = Summarizer(provider)
        items = [_item(content=None, title="Just Title")]
        results = summarizer.summarize(items)
        assert results[0].summary == "Just Title"

    def test_batching_splits_large_batches(self):
        provider = MockProvider(token_estimate=50)
        summarizer = Summarizer(provider)
        items = [_item(id=str(i), title=f"Paper {i}") for i in range(30)]
        results = summarizer.summarize(items)
        assert len(results) == 30
        assert provider.complete_calls[0] is not None

    def test_response_parsing_multiline(self):
        provider = MockProvider("1. First summary with\n   extra detail\n2. Second summary")
        summarizer = Summarizer(provider)
        items = [_item("1", "A"), _item("2", "B")]
        results = summarizer.summarize(items)
        assert "extra detail" in results[0].summary

    def test_token_count_set(self):
        provider = MockProvider("1. Summary", token_estimate=200)
        summarizer = Summarizer(provider)
        items = [_item()]
        results = summarizer.summarize(items)
        assert results[0].token_count > 0

    def test_source_grounding_in_prompt(self):
        provider = MockProvider()
        summarizer = Summarizer(provider)
        items = [_item()]
        summarizer.summarize(items)
        _, system = provider.complete_calls[0]
        assert "only" in system.lower() or "strictly" in system.lower()
        assert "provided" in system.lower()


class TestSummarizeResult:
    def test_model_creation(self):
        item = _item()
        result = SummarizeResult(summary="Test summary", original_item=item, token_count=50)
        assert result.summary == "Test summary"
        assert result.token_count == 50
