import json
from datetime import datetime, timezone

import pytest

from ai_news_reminder.ai.base import AIProvider, AIProviderError
from ai_news_reminder.filter import ContentFilter, FilteredResult
from ai_news_reminder.models import NewsItem, SourceType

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
    def __init__(self, response: str = "[]", token_estimate: int = 100):
        self._response = response
        self._token_estimate = token_estimate

    def complete(self, prompt: str, system: str | None = None) -> str:
        return self._response

    def estimate_tokens(self, text: str) -> int:
        return self._token_estimate

    def get_model_context_window(self) -> int:
        return 10000


def _score_json(items: list[dict]) -> str:
    return json.dumps(
        [
            {"index": i, "score": d["score"], "reason": d.get("reason", "")}
            for i, d in enumerate(items)
        ]
    )


class TestContentFilter:
    def test_filter_returns_scored_results(self):
        items = [_item("1", "Paper A"), _item("2", "Paper B")]
        response = _score_json([{"score": 8}, {"score": 3}])
        provider = MockProvider(response)
        f = ContentFilter(provider)
        results = f.filter_items(items)
        assert len(results) == 1
        assert results[0].item.title == "Paper A"
        assert results[0].score == 8.0

    def test_filter_sorts_by_score(self):
        items = [_item("1", "Low"), _item("2", "Mid"), _item("3", "High")]
        response = _score_json([{"score": 2}, {"score": 5}, {"score": 9}])
        provider = MockProvider(response)
        f = ContentFilter(provider, min_score=0)
        results = f.filter_items(items)
        assert results[0].item.title == "High"
        assert results[2].item.title == "Low"

    def test_filter_respects_min_score(self):
        items = [_item("1", "Low"), _item("2", "High")]
        response = _score_json([{"score": 3}, {"score": 8}])
        provider = MockProvider(response)
        f = ContentFilter(provider, min_score=5)
        results = f.filter_items(items)
        assert len(results) == 1
        assert results[0].item.title == "High"

    def test_filter_caps_at_max_items(self):
        items = [_item(str(i), f"Item {i}") for i in range(10)]
        response = _score_json([{"score": 10 - i} for i in range(10)])
        provider = MockProvider(response)
        f = ContentFilter(provider, max_items=3, min_score=0)
        results = f.filter_items(items)
        assert len(results) == 3

    def test_filter_empty_list(self):
        provider = MockProvider()
        f = ContentFilter(provider)
        assert f.filter_items([]) == []

    def test_graceful_degradation_on_ai_error(self):
        provider = MockProvider()
        provider.complete = lambda prompt, system=None: (_ for _ in ()).throw(
            AIProviderError("API down")
        )
        items = [_item("1", "A"), _item("2", "B")]
        f = ContentFilter(provider)
        results = f.filter_items(items)
        assert len(results) == 2
        assert all(r.score == 10.0 for r in results)

    def test_parse_error_keeps_all_items(self):
        provider = MockProvider("not valid json")
        items = [_item("1", "A")]
        f = ContentFilter(provider)
        results = f.filter_items(items)
        assert len(results) == 1
        assert results[0].score == 10.0

    def test_unscored_items_get_default(self):
        items = [_item("1", "A"), _item("2", "B")]
        response = '[{"index": 0, "score": 8, "reason": "Good"}]'
        provider = MockProvider(response)
        f = ContentFilter(provider, min_score=0)
        results = f.filter_items(items)
        assert len(results) == 2
        assert results[1].score == 5.0

    def test_batching_with_many_items(self):
        items = [_item(str(i), f"Paper {i}") for i in range(30)]
        response = _score_json([{"score": 7} for _ in range(30)])
        provider = MockProvider(response, token_estimate=50)
        f = ContentFilter(provider, min_score=0)
        results = f.filter_items(items)
        assert len(results) == 30
