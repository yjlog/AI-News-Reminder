from datetime import datetime, timezone

from ai_news_reminder.models import NewsItem, SourceType
from ai_news_reminder.pipeline import deduplicate_items, filter_by_date

NOW = datetime(2026, 3, 27, 12, 0, 0, tzinfo=timezone.utc)


def _item(id: str, title: str, url: str, source_type: SourceType, **kwargs) -> NewsItem:
    defaults = {"fetched_at": NOW, "source_name": source_type.value}
    defaults.update(kwargs)
    return NewsItem(id=id, title=title, url=url, source_type=source_type, **defaults)


class TestDeduplication:
    def test_url_dedup_removes_duplicates(self):
        items = [
            _item("1", "Paper A", "https://arxiv.org/abs/1234", SourceType.ARXIV),
            _item("2", "Paper B", "https://arxiv.org/abs/1234", SourceType.RSS),
        ]
        result = deduplicate_items(items)
        assert len(result) == 1

    def test_url_dedup_normalizes_trailing_slash(self):
        items = [
            _item("1", "Paper A", "https://arxiv.org/abs/1234", SourceType.ARXIV),
            _item("2", "Paper B", "https://arxiv.org/abs/1234/", SourceType.RSS),
        ]
        result = deduplicate_items(items)
        assert len(result) == 1

    def test_arxiv_id_dedup(self):
        items = [
            _item("1", "Paper A", "https://arxiv.org/abs/1234", SourceType.ARXIV,
                  metadata={"arxiv_id": "1234.56789"}),
            _item("2", "Paper A on HF", "https://huggingface.co/paper/1234", SourceType.HUGGINGFACE,
                  metadata={"arxiv_id": "1234.56789"}),
        ]
        result = deduplicate_items(items)
        assert len(result) == 1
        assert result[0].source_type == SourceType.ARXIV

    def test_fuzzy_title_dedup(self):
        items = [
            _item("1", "GPT-5 Released by OpenAI", "https://a.com/1", SourceType.RSS),
            _item("2", "GPT-5 Released by OpenAI (Updated)", "https://b.com/2", SourceType.GITHUB),
        ]
        result = deduplicate_items(items)
        assert len(result) == 1

    def test_fuzzy_title_keeps_different_titles(self):
        items = [
            _item("1", "GPT-5 Released", "https://a.com/1", SourceType.RSS),
            _item("2", "New Dataset for NLP Training", "https://b.com/2", SourceType.GITHUB),
        ]
        result = deduplicate_items(items)
        assert len(result) == 2

    def test_source_priority_arxiv_kept(self):
        items = [
            _item("1", "Same Paper", "https://github.com/paper", SourceType.GITHUB,
                  metadata={"arxiv_id": "1234.56789"}),
            _item("2", "Same Paper arXiv", "https://arxiv.org/abs/1234", SourceType.ARXIV,
                  metadata={"arxiv_id": "1234.56789"}),
        ]
        result = deduplicate_items(items)
        assert len(result) == 1
        assert result[0].source_type == SourceType.ARXIV

    def test_empty_input(self):
        assert deduplicate_items([]) == []

    def test_single_item(self):
        items = [_item("1", "Only Item", "https://a.com", SourceType.ARXIV)]
        result = deduplicate_items(items)
        assert len(result) == 1


class TestDateFilter:
    def test_filters_old_items(self):
        items = [
            _item("1", "New", "https://a.com/1", SourceType.ARXIV,
                  published_at=NOW),
            _item("2", "Old", "https://a.com/2", SourceType.ARXIV,
                  published_at=datetime(2026, 1, 1, tzinfo=timezone.utc)),
        ]
        result = filter_by_date(items, 5)
        assert len(result) == 1
        assert result[0].title == "New"

    def test_keeps_items_with_no_date(self):
        items = [
            _item("1", "No Date", "https://a.com/1", SourceType.ARXIV),
        ]
        result = filter_by_date(items, 5)
        assert len(result) == 1

    def test_zero_days_returns_all(self):
        items = [
            _item("1", "Old", "https://a.com/1", SourceType.ARXIV,
                  published_at=datetime(2020, 1, 1, tzinfo=timezone.utc)),
        ]
        result = filter_by_date(items, 0)
        assert len(result) == 1
