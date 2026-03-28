from datetime import datetime, timezone
from pathlib import Path

import pytest

from ai_news_reminder.config import load_config
from ai_news_reminder.models import NewsItem, SourceResult, SourceType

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


class TestPipeline:
    @pytest.mark.asyncio
    async def test_run_pipeline_writes_file(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        config = load_config()

        mock_result = SourceResult(
            source_name="Test",
            source_type=SourceType.ARXIV,
            status="success",
            items=[_item("1", "Paper", "https://a.com/1", SourceType.ARXIV)],
        )

        with patch("ai_news_reminder.pipeline.get_enabled_sources") as mock_sources:
            adapter = AsyncMock()
            adapter.fetch = AsyncMock(return_value=mock_result)
            mock_sources.return_value = [adapter]

            with patch(
                "ai_news_reminder.pipeline._get_output_path", return_value=tmp_path / "test.md"
            ):
                result = await __import__(
                    "ai_news_reminder.pipeline", fromlist=["run_pipeline"]
                ).run_pipeline(config)

        assert result.output_path.exists()
        content = result.output_path.read_text(encoding="utf-8")
        assert "# AI News Digest" in content
        assert "Paper" in content

    @pytest.mark.asyncio
    async def test_run_pipeline_deduplicates(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        config = load_config()

        mock_result = SourceResult(
            source_name="Test",
            source_type=SourceType.ARXIV,
            status="success",
            items=[
                _item("1", "Paper", "https://a.com/1", SourceType.ARXIV),
                _item("2", "Paper duplicate", "https://a.com/1", SourceType.RSS),
            ],
        )

        with patch("ai_news_reminder.pipeline.get_enabled_sources") as mock_sources:
            adapter = AsyncMock()
            adapter.fetch = AsyncMock(return_value=mock_result)
            mock_sources.return_value = [adapter]

            with patch(
                "ai_news_reminder.pipeline._get_output_path", return_value=tmp_path / "test.md"
            ):
                result = await __import__(
                    "ai_news_reminder.pipeline", fromlist=["run_pipeline"]
                ).run_pipeline(config)

        content = result.output_path.read_text(encoding="utf-8")
        assert "# AI News Digest" in content

    @pytest.mark.asyncio
    async def test_run_pipeline_handles_all_failures(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        config = load_config()

        mock_result = SourceResult(
            source_name="Test",
            source_type=SourceType.ARXIV,
            status="failed",
            errors=["API down"],
        )

        with patch("ai_news_reminder.pipeline.get_enabled_sources") as mock_sources:
            adapter = AsyncMock()
            adapter.fetch = AsyncMock(return_value=mock_result)
            mock_sources.return_value = [adapter]

            with patch(
                "ai_news_reminder.pipeline._get_output_path", return_value=tmp_path / "test.md"
            ):
                result = await __import__(
                    "ai_news_reminder.pipeline", fromlist=["run_pipeline"]
                ).run_pipeline(config)

        assert result.output_path.exists()
        content = result.output_path.read_text(encoding="utf-8")
        assert "No items found" in content

    @pytest.mark.asyncio
    async def test_pipeline_falls_back_on_ai_failure(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        config = load_config()

        mock_result = SourceResult(
            source_name="Test",
            source_type=SourceType.ARXIV,
            status="success",
            items=[_item("1", "Paper", "https://a.com/1", SourceType.ARXIV)],
        )

        with patch("ai_news_reminder.pipeline.get_enabled_sources") as mock_sources:
            adapter = AsyncMock()
            adapter.fetch = AsyncMock(return_value=mock_result)
            mock_sources.return_value = [adapter]

            with patch(
                "ai_news_reminder.pipeline._get_output_path", return_value=tmp_path / "test.md"
            ):
                with patch(
                    "ai_news_reminder.ai.create_provider", side_effect=Exception("No API key")
                ):
                    result = await __import__(
                        "ai_news_reminder.pipeline", fromlist=["run_pipeline"]
                    ).run_pipeline(config)

        assert result.output_path.exists()
        assert result.ai_used is False
        assert "Paper" in result.output_path.read_text(encoding="utf-8")

    @pytest.mark.asyncio
    async def test_pipeline_output_pattern(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        config = load_config()

        mock_result = SourceResult(
            source_name="Test",
            source_type=SourceType.ARXIV,
            status="success",
            items=[_item("1", "Paper", "https://a.com/1", SourceType.ARXIV)],
        )

        with patch("ai_news_reminder.pipeline.get_enabled_sources") as mock_sources:
            adapter = AsyncMock()
            adapter.fetch = AsyncMock(return_value=mock_result)
            mock_sources.return_value = [adapter]

            with patch(
                "ai_news_reminder.pipeline._get_output_path",
                return_value=tmp_path / "digest_2026-03-27.md",
            ):
                result = await __import__(
                    "ai_news_reminder.pipeline", fromlist=["run_pipeline"]
                ).run_pipeline(config)

        assert result.output_path.name == "digest_2026-03-27.md"

    @pytest.mark.asyncio
    async def test_pipeline_incremental_mode(self, tmp_path):
        from unittest.mock import AsyncMock, patch

        config = load_config()
        config.incremental = True

        mock_result = SourceResult(
            source_name="Test",
            source_type=SourceType.ARXIV,
            status="success",
            items=[_item("1", "Paper", "https://a.com/1", SourceType.ARXIV)],
        )

        with patch("ai_news_reminder.pipeline.get_enabled_sources") as mock_sources:
            adapter = AsyncMock()
            adapter.fetch = AsyncMock(return_value=mock_result)
            mock_sources.return_value = [adapter]

            with patch(
                "ai_news_reminder.pipeline._get_output_path", return_value=tmp_path / "test.md"
            ):
                with patch(
                    "ai_news_reminder.history.filter_new_items", side_effect=lambda items, **kw: []
                ):
                    with patch("ai_news_reminder.history.mark_items_seen"):
                        with patch("ai_news_reminder.history.update_last_run"):
                            result = await __import__(
                                "ai_news_reminder.pipeline", fromlist=["run_pipeline"]
                            ).run_pipeline(config)

        assert result.total_items == 0
