from pathlib import Path

import httpx
import pytest
import respx

from ai_news_reminder.config import AppConfig, load_config
from ai_news_reminder.models import SourceType
from ai_news_reminder.sources.arxiv import ArxivSource

FIXTURES = Path(__file__).parent.parent / "fixtures"


@pytest.fixture
def arxiv_xml():
    return (FIXTURES / "arxiv_feed.xml").read_text(encoding="utf-8")


@pytest.fixture
def default_config():
    config = load_config()
    config.sources.arxiv.categories = ["cs.AI"]
    return config


class TestArxivSource:
    def test_name(self):
        assert ArxivSource().name == "arXiv"

    def test_source_type(self):
        assert ArxivSource().source_type == SourceType.ARXIV

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_returns_items(self, arxiv_xml, default_config):
        route = respx.get("http://export.arxiv.org/api/query").mock(
            return_value=httpx.Response(200, text=arxiv_xml)
        )
        source = ArxivSource()
        result = await source.fetch(default_config)
        assert result.status == "success"
        assert len(result.items) == 2
        assert route.call_count >= 1

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_items_have_metadata(self, arxiv_xml, default_config):
        respx.get("http://export.arxiv.org/api/query").mock(
            return_value=httpx.Response(200, text=arxiv_xml)
        )
        source = ArxivSource()
        result = await source.fetch(default_config)
        item = result.items[0]
        assert item.title == "Attention Is All You Need For AI Safety: A Comprehensive Survey"
        assert item.url == "http://arxiv.org/abs/2603.12345v1"
        assert item.author == "Alice Smith, Bob Johnson"
        assert item.content is not None
        assert "arxiv_id" in item.metadata

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_respects_categories(self, arxiv_xml, default_config):
        respx.get("http://export.arxiv.org/api/query").mock(
            return_value=httpx.Response(200, text=arxiv_xml)
        )
        config = load_config()
        config.sources.arxiv.categories = ["cs.AI"]
        source = ArxivSource()
        result = await source.fetch(config)
        assert result.status == "success"

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_handles_http_error(self, default_config):
        respx.get("http://export.arxiv.org/api/query").mock(
            return_value=httpx.Response(503, text="Service Unavailable")
        )
        source = ArxivSource()
        result = await source.fetch(default_config)
        assert result.status == "failed"
        assert len(result.items) == 0
        assert len(result.errors) > 0
