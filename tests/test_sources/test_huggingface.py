import json
from pathlib import Path

import httpx
import pytest
import respx

from ai_news_reminder.config import load_config
from ai_news_reminder.models import SourceType
from ai_news_reminder.sources.huggingface import HuggingfaceSource

FIXTURES = Path(__file__).parent.parent / "fixtures"


@pytest.fixture
def hf_models_json():
    return json.loads((FIXTURES / "huggingface_models.json").read_text(encoding="utf-8"))


@pytest.fixture
def default_config():
    return load_config()


class TestHuggingfaceSource:
    def test_name(self):
        assert HuggingfaceSource().name == "HuggingFace"

    def test_source_type(self):
        assert HuggingfaceSource().source_type == SourceType.HUGGINGFACE

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_returns_items(self, hf_models_json, default_config):
        respx.get("https://huggingface.co/api/models").mock(
            return_value=httpx.Response(200, json=hf_models_json)
        )
        respx.get("https://huggingface.co/api/datasets").mock(
            return_value=httpx.Response(200, json=[])
        )
        source = HuggingfaceSource()
        result = await source.fetch(default_config)
        assert result.status == "success"
        assert len(result.items) == 2

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_items_have_model_metadata(self, hf_models_json, default_config):
        respx.get("https://huggingface.co/api/models").mock(
            return_value=httpx.Response(200, json=hf_models_json)
        )
        respx.get("https://huggingface.co/api/datasets").mock(
            return_value=httpx.Response(200, json=[])
        )
        source = HuggingfaceSource()
        result = await source.fetch(default_config)
        item = result.items[0]
        assert item.title == "meta-llama/Meta-Llama-3.1-8B"
        assert item.url == "https://huggingface.co/meta-llama/Meta-Llama-3.1-8B"
        assert item.metadata["likes"] == 2345
        assert item.metadata["pipeline_tag"] == "text-generation"

    @respx.mock
    @pytest.mark.asyncio
    async def test_fetch_handles_http_error(self, default_config):
        respx.get("https://huggingface.co/api/models").mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )
        respx.get("https://huggingface.co/api/datasets").mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )
        source = HuggingfaceSource()
        result = await source.fetch(default_config)
        assert result.status == "failed"
        assert len(result.errors) > 0
