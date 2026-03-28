import json
from pathlib import Path

import httpx
import pytest
import respx

from ai_news_reminder.config import load_config
from ai_news_reminder.models import SourceType
from ai_news_reminder.sources.github import GithubSource

FIXTURES = Path(__file__).parent.parent / "fixtures"


@pytest.fixture
def github_json():
    return json.loads((FIXTURES / "github_search.json").read_text(encoding="utf-8"))


@pytest.fixture
def default_config():
    return load_config()


class TestGithubSource:
    def test_name(self):
        assert GithubSource().name == "GitHub"

    def test_source_type(self):
        assert GithubSource().source_type == SourceType.GITHUB

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_returns_items(self, github_json, default_config):
        respx.get("https://api.github.com/search/repositories").mock(
            return_value=httpx.Response(200, json=github_json)
        )
        source = GithubSource()
        result = await source.fetch(default_config)
        assert result.status == "success"
        assert len(result.items) == 2

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_items_have_repo_metadata(self, github_json, default_config):
        respx.get("https://api.github.com/search/repositories").mock(
            return_value=httpx.Response(200, json=github_json)
        )
        source = GithubSource()
        result = await source.fetch(default_config)
        item = result.items[0]
        assert item.title == "openai/whisper-v3"
        assert item.url == "https://github.com/openai/whisper-v3"
        assert item.metadata["stars"] == 67890
        assert item.metadata["language"] == "Python"

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_uses_auth_with_token(self, github_json, default_config, monkeypatch):
        respx.get("https://api.github.com/search/repositories").mock(
            return_value=httpx.Response(200, json=github_json)
        )
        monkeypatch.setenv("GITHUB_TOKEN", "test_token_123")
        source = GithubSource()
        result = await source.fetch(default_config)
        assert result.status == "success"

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_works_without_token(self, github_json, default_config, monkeypatch):
        respx.get("https://api.github.com/search/repositories").mock(
            return_value=httpx.Response(200, json=github_json)
        )
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        source = GithubSource()
        result = await source.fetch(default_config)
        assert result.status == "success"

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_checks_incomplete_results(self, default_config):
        data = {"total_count": 1, "incomplete_results": True, "items": [
            {"id": 1, "full_name": "test/repo", "html_url": "https://github.com/test/repo",
             "pushed_at": "2026-03-25T10:00:00Z", "stargazers_count": 100}
        ]}
        respx.get("https://api.github.com/search/repositories").mock(
            return_value=httpx.Response(200, json=data)
        )
        source = GithubSource()
        result = await source.fetch(default_config)
        assert len(result.items) == 1
        assert any("incomplete" in e.lower() for e in result.errors)

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_handles_rate_limit(self, default_config):
        respx.get("https://api.github.com/search/repositories").mock(
            return_value=httpx.Response(403, json={"message": "rate limit exceeded"})
        )
        source = GithubSource()
        result = await source.fetch(default_config)
        assert result.status == "failed"
        assert any("rate" in e.lower() for e in result.errors)
