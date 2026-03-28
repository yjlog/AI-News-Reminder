from datetime import datetime

import pytest
from pydantic import ValidationError

from ai_news_reminder.models import (
    ArxivConfig,
    FetchMetadata,
    GithubConfig,
    HuggingfaceConfig,
    NewsItem,
    RssConfig,
    SourceResult,
    SourceType,
)


NOW = datetime(2026, 3, 27, 12, 0, 0)


def make_item(**overrides) -> NewsItem:
    defaults = dict(
        id="test-1",
        title="Test Paper",
        url="https://example.com/paper",
        source_type=SourceType.ARXIV,
        source_name="arXiv",
        fetched_at=NOW,
    )
    defaults.update(overrides)
    return NewsItem(**defaults)


class TestNewsItem:
    def test_required_fields_validate(self):
        item = make_item()
        assert item.id == "test-1"
        assert item.title == "Test Paper"
        assert item.url == "https://example.com/paper"
        assert item.source_type == SourceType.ARXIV
        assert item.source_name == "arXiv"
        assert item.fetched_at == NOW

    def test_optional_fields_default_none(self):
        item = make_item()
        assert item.author is None
        assert item.published_at is None
        assert item.content is None
        assert item.metadata == {}

    def test_optional_fields_accept_values(self):
        item = make_item(
            author="Alice",
            published_at=datetime(2026, 3, 25),
            content="Abstract text",
            metadata={"stars": 100},
        )
        assert item.author == "Alice"
        assert item.content == "Abstract text"
        assert item.metadata == {"stars": 100}

    def test_rejects_invalid_url_no_scheme(self):
        with pytest.raises(ValidationError):
            make_item(url="example.com/paper")

    def test_rejects_empty_title(self):
        with pytest.raises(ValidationError):
            make_item(title="")

    def test_rejects_whitespace_title(self):
        with pytest.raises(ValidationError):
            make_item(title="   ")


class TestSourceType:
    def test_enum_values(self):
        assert SourceType.ARXIV.value == "arxiv"
        assert SourceType.GITHUB.value == "github"
        assert SourceType.HUGGINGFACE.value == "huggingface"
        assert SourceType.RSS.value == "rss"


class TestSourceResult:
    def test_success_status(self):
        item = make_item()
        result = SourceResult(
            source_name="arXiv",
            source_type=SourceType.ARXIV,
            status="success",
            items=[item],
        )
        assert result.status == "success"
        assert len(result.items) == 1

    def test_partial_status(self):
        result = SourceResult(
            source_name="GitHub",
            source_type=SourceType.GITHUB,
            status="partial",
            errors=["Rate limit approaching"],
        )
        assert result.status == "partial"
        assert len(result.errors) == 1

    def test_failed_status(self):
        result = SourceResult(
            source_name="GitHub",
            source_type=SourceType.GITHUB,
            status="failed",
            errors=["HTTP 403"],
        )
        assert result.status == "failed"
        assert result.items == []


class TestConfigs:
    def test_arxiv_config_defaults(self):
        cfg = ArxivConfig()
        assert cfg.enabled is True
        assert "cs.AI" in cfg.categories

    def test_github_config_defaults(self):
        cfg = GithubConfig()
        assert cfg.min_stars == 50
        assert "python" in cfg.languages

    def test_huggingface_config_defaults(self):
        cfg = HuggingfaceConfig()
        assert cfg.enabled is True

    def test_rss_config_defaults(self):
        cfg = RssConfig()
        assert cfg.enabled is True


class TestFetchMetadata:
    def test_defaults(self):
        meta = FetchMetadata()
        assert meta.total_items == 0
        assert meta.fetch_time == 0.0
        assert meta.source_results == []

    def test_with_data(self):
        item = make_item()
        sr = SourceResult(
            source_name="arXiv",
            source_type=SourceType.ARXIV,
            status="success",
            items=[item],
        )
        meta = FetchMetadata(
            total_items=1,
            total_sources=1,
            successful_sources=1,
            fetch_time=2.5,
            source_results=[sr],
        )
        assert meta.total_items == 1
        assert meta.source_results[0].items[0].title == "Test Paper"
