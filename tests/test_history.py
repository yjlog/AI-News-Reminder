import json
from datetime import datetime, timezone
from pathlib import Path

from ai_news_reminder.history import (
    DEFAULT_HISTORY_PATH,
    filter_new_items,
    get_last_run_time,
    load_seen_ids,
    mark_items_seen,
    save_seen_ids,
    update_last_run,
)
from ai_news_reminder.models import NewsItem, SourceType

NOW = datetime(2026, 3, 27, 12, 0, 0, tzinfo=timezone.utc)


def _item(id: str = "1", title: str = "Test") -> NewsItem:
    return NewsItem(
        id=id,
        title=title,
        url=f"https://example.com/{id}",
        source_type=SourceType.RSS,
        source_name="Test",
        fetched_at=NOW,
    )


class TestLoadSeenIds:
    def test_empty_when_no_file(self, tmp_path):
        path = tmp_path / "history.json"
        assert load_seen_ids(path) == set()

    def test_loads_existing_ids(self, tmp_path):
        path = tmp_path / "history.json"
        path.write_text(json.dumps({"seen_ids": ["a", "b"]}), encoding="utf-8")
        assert load_seen_ids(path) == {"a", "b"}

    def test_handles_corrupt_file(self, tmp_path):
        path = tmp_path / "history.json"
        path.write_text("not json", encoding="utf-8")
        assert load_seen_ids(path) == set()

    def test_handles_missing_seen_ids_key(self, tmp_path):
        path = tmp_path / "history.json"
        path.write_text(json.dumps({"other": []}), encoding="utf-8")
        assert load_seen_ids(path) == set()


class TestSaveSeenIds:
    def test_saves_ids(self, tmp_path):
        path = tmp_path / "history.json"
        save_seen_ids({"a", "b"}, path)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert set(data["seen_ids"]) == {"a", "b"}

    def test_trims_to_max(self, tmp_path):
        path = tmp_path / "history.json"
        ids = {f"item-{i}" for i in range(6000)}
        save_seen_ids(ids, path)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert len(data["seen_ids"]) == 5000


class TestFilterNewItems:
    def test_filters_seen_items(self, tmp_path):
        path = tmp_path / "history.json"
        save_seen_ids({"1"}, path)
        items = [_item("1"), _item("2"), _item("3")]
        result = filter_new_items(items, path)
        assert [i.id for i in result] == ["2", "3"]

    def test_returns_all_when_empty_history(self, tmp_path):
        path = tmp_path / "history.json"
        items = [_item("1"), _item("2")]
        result = filter_new_items(items, path)
        assert len(result) == 2

    def test_empty_input(self, tmp_path):
        path = tmp_path / "history.json"
        result = filter_new_items([], path)
        assert result == []


class TestMarkItemsSeen:
    def test_adds_to_history(self, tmp_path):
        path = tmp_path / "history.json"
        mark_items_seen([_item("1"), _item("2")], path)
        assert load_seen_ids(path) == {"1", "2"}

    def test_accumulates(self, tmp_path):
        path = tmp_path / "history.json"
        mark_items_seen([_item("1")], path)
        mark_items_seen([_item("2")], path)
        assert load_seen_ids(path) == {"1", "2"}


class TestGetLastRunTime:
    def test_none_when_no_file(self, tmp_path):
        path = tmp_path / "history.json"
        assert get_last_run_time(path) is None

    def test_returns_datetime(self, tmp_path):
        path = tmp_path / "history.json"
        ts = "2026-03-27T12:00:00+00:00"
        path.write_text(json.dumps({"seen_ids": [], "last_run": ts}), encoding="utf-8")
        result = get_last_run_time(path)
        assert result is not None
        assert result.year == 2026


class TestUpdateLastRun:
    def test_updates_timestamp(self, tmp_path):
        path = tmp_path / "history.json"
        update_last_run(path)
        result = get_last_run_time(path)
        assert result is not None
        assert result.tzinfo is not None

    def test_preserves_seen_ids(self, tmp_path):
        path = tmp_path / "history.json"
        save_seen_ids({"a"}, path)
        update_last_run(path)
        assert load_seen_ids(path) == {"a"}
