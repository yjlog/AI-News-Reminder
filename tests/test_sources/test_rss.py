from pathlib import Path

import httpx
import pytest
import respx

from ai_news_reminder.config import load_config
from ai_news_reminder.models import SourceType
from ai_news_reminder.sources.huggingface import RssSource

FIXTURES = Path(__file__).parent.parent / "fixtures"


@pytest.fixture
def rss_xml():
    return (FIXTURES / "rss_feed.xml").read_text(encoding="utf-8")


@pytest.fixture
def cloudflare_html():
    return (FIXTURES / "rss_feed_cloudflare.html").read_text(encoding="utf-8")


@pytest.fixture
def default_config():
    return load_config()


class TestRssSource:
    def test_name(self):
        assert RssSource().name == "AI Blogs"

    def test_source_type(self):
        assert RssSource().source_type == SourceType.RSS

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_returns_items(self, rss_xml, default_config):
        respx.get("https://openai.com/blog/rss.xml").mock(
            return_value=httpx.Response(200, text=rss_xml)
        )
        respx.get("https://www.anthropic.com/news/rss.xml").mock(
            return_value=httpx.Response(
                200, text="<?xml version='1.0'?><rss><channel></channel></rss>"
            )
        )
        respx.get("https://deepmind.google/blog/rss/").mock(
            return_value=httpx.Response(
                200, text="<?xml version='1.0'?><rss><channel></channel></rss>"
            )
        )
        source = RssSource()
        result = await source.fetch(default_config)
        assert result.status == "success"
        assert len(result.items) == 2

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_extracts_metadata(self, rss_xml, default_config):
        respx.get("https://openai.com/blog/rss.xml").mock(
            return_value=httpx.Response(200, text=rss_xml)
        )
        respx.get("https://www.anthropic.com/news/rss.xml").mock(
            return_value=httpx.Response(
                200, text="<?xml version='1.0'?><rss><channel></channel></rss>"
            )
        )
        respx.get("https://deepmind.google/blog/rss/").mock(
            return_value=httpx.Response(
                200, text="<?xml version='1.0'?><rss><channel></channel></rss>"
            )
        )
        source = RssSource()
        result = await source.fetch(default_config)
        item = result.items[0]
        assert item.title == "GPT-5: A New Era of Reasoning"
        assert item.url == "https://openai.com/blog/gpt-5-reasoning"
        assert item.author == "OpenAI Team"
        assert item.source_name == "OpenAI Blog"
        assert item.metadata["blog_name"] == "OpenAI Blog"

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_detects_cloudflare(self, cloudflare_html, default_config):
        respx.get("https://openai.com/blog/rss.xml").mock(
            return_value=httpx.Response(200, text=cloudflare_html)
        )
        respx.get("https://www.anthropic.com/news/rss.xml").mock(
            return_value=httpx.Response(200, text=cloudflare_html)
        )
        respx.get("https://deepmind.google/blog/rss/").mock(
            return_value=httpx.Response(200, text=cloudflare_html)
        )
        source = RssSource()
        result = await source.fetch(default_config)
        assert result.status == "failed"
        assert len(result.items) == 0
        assert any("cloudflare" in e.lower() for e in result.errors)

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_handles_feed_error(self, default_config):
        respx.get("https://openai.com/blog/rss.xml").mock(return_value=httpx.Response(404))
        respx.get("https://www.anthropic.com/news/rss.xml").mock(return_value=httpx.Response(404))
        respx.get("https://deepmind.google/blog/rss/").mock(return_value=httpx.Response(404))
        source = RssSource()
        result = await source.fetch(default_config)
        assert result.status == "failed"
        assert len(result.errors) == 3

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_includes_custom_feeds(self, rss_xml, tmp_path):
        toml_file = tmp_path / "config.toml"
        toml_file.write_text(
            '[sources.rss.custom_feeds]\n"Custom Blog" = "https://example.com/feed.xml"\n',
            encoding="utf-8",
        )
        cfg = load_config(config_path=toml_file)

        respx.get("https://openai.com/blog/rss.xml").mock(
            return_value=httpx.Response(200, text=rss_xml)
        )
        respx.get("https://www.anthropic.com/news/rss.xml").mock(
            return_value=httpx.Response(
                200, text="<?xml version='1.0'?><rss><channel></channel></rss>"
            )
        )
        respx.get("https://deepmind.google/blog/rss/").mock(
            return_value=httpx.Response(
                200, text="<?xml version='1.0'?><rss><channel></channel></rss>"
            )
        )
        respx.get("https://example.com/feed.xml").mock(
            return_value=httpx.Response(200, text=rss_xml)
        )

        source = RssSource()
        result = await source.fetch(cfg)
        assert len(result.items) == 4
        custom_items = [i for i in result.items if i.source_name == "Custom Blog"]
        assert len(custom_items) == 2
