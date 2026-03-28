import asyncio
import logging
import os
from datetime import datetime, timezone

import httpx

from ai_news_reminder.config import AppConfig
from ai_news_reminder.models import NewsItem, SourceResult, SourceType
from ai_news_reminder.sources import register_source
from ai_news_reminder.sources.base import SourceAdapter

logger = logging.getLogger(__name__)

HF_MODELS_URL = "https://huggingface.co/api/models"
HF_DATASETS_URL = "https://huggingface.co/api/datasets"

BLOG_FEEDS = {
    "OpenAI Blog": "https://openai.com/blog/rss.xml",
    "Anthropic News": "https://www.anthropic.com/news/rss.xml",
    "Google DeepMind": "https://deepmind.google/blog/rss/",
}

CLOUDFLARE_MARKERS = [
    "just a moment",
    "checking your browser",
    "cloudflare",
    "please wait",
]


@register_source(SourceType.HUGGINGFACE)
class HuggingfaceSource(SourceAdapter):
    @property
    def name(self) -> str:
        return "HuggingFace"

    @property
    def source_type(self) -> SourceType:
        return SourceType.HUGGINGFACE

    async def fetch(self, config: AppConfig) -> SourceResult:
        import json

        start_time = asyncio.get_event_loop().time()
        all_items: list[NewsItem] = []
        errors: list[str] = []

        headers = {"Accept": "application/json"}
        token = os.getenv("HUGGINGFACE_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"

        for label, url in [("models", HF_MODELS_URL), ("datasets", HF_DATASETS_URL)]:
            fetch_url = f"{url}?sort=trending&limit=30"
            try:
                async with httpx.AsyncClient(timeout=30) as client:
                    resp = await client.get(fetch_url, headers=headers)
                    resp.raise_for_status()
                    data = resp.json()

                    for item in data:
                        parsed = self._parse_model(item, label)
                        if parsed:
                            all_items.append(parsed)

            except Exception as e:
                errors.append(f"{label}: {e}")

        fetch_time = asyncio.get_event_loop().time() - start_time
        status = "success" if not errors else "partial" if all_items else "failed"

        return SourceResult(
            source_name=self.name,
            source_type=self.source_type,
            status=status,
            items=all_items,
            errors=errors,
            fetch_time=fetch_time,
        )

    def _parse_model(self, item: dict, kind: str) -> NewsItem | None:
        try:
            model_id = item.get("modelId") or item.get("id", "")
            if not model_id:
                return None

            card = item.get("cardData") or {}
            desc = card.get("description", "") or ""
            if len(desc) > 500:
                desc = desc[:500] + "..."

            modified = item.get("lastModified")
            published = None
            if modified:
                try:
                    published = datetime.fromisoformat(modified.replace("Z", "+00:00"))
                except (ValueError, TypeError):
                    pass

            return NewsItem(
                id=str(item.get("_id", model_id)),
                title=model_id,
                url=f"https://huggingface.co/{model_id}",
                source_type=SourceType.HUGGINGFACE,
                source_name="HuggingFace",
                content=desc if desc else None,
                published_at=published,
                metadata={
                    "likes": item.get("likes", 0),
                    "downloads": item.get("downloads", 0),
                    "pipeline_tag": item.get("pipeline_tag"),
                    "tags": item.get("tags", []),
                    "kind": kind,
                },
                fetched_at=datetime.now(timezone.utc),
            )
        except Exception:
            return None


@register_source(SourceType.RSS)
class RssSource(SourceAdapter):
    @property
    def name(self) -> str:
        return "AI Blogs"

    @property
    def source_type(self) -> SourceType:
        return SourceType.RSS

    async def fetch(self, config: AppConfig) -> SourceResult:
        import feedparser

        start_time = asyncio.get_event_loop().time()
        all_items: list[NewsItem] = []
        errors: list[str] = []
        any_success = False

        all_feeds = dict(BLOG_FEEDS)
        custom_feeds = getattr(config.sources, "rss", None)
        if custom_feeds and hasattr(custom_feeds, "custom_feeds"):
            all_feeds.update(custom_feeds.custom_feeds)

        for blog_name, feed_url in all_feeds.items():
            try:
                async with httpx.AsyncClient(timeout=15) as client:
                    resp = await client.get(feed_url)
                    resp.raise_for_status()
                    text = resp.text

                if self._is_cloudflare_challenge(text):
                    errors.append(f"{blog_name}: Cloudflare challenge detected, skipped")
                    continue

                feed = feedparser.parse(text)

                for entry in feed.entries:
                    item = self._parse_entry(entry, blog_name, feed_url)
                    if item:
                        all_items.append(item)

                any_success = True

            except Exception as e:
                errors.append(f"{blog_name}: {e}")

        fetch_time = asyncio.get_event_loop().time() - start_time
        status = "success" if not errors else "partial" if any_success else "failed"

        return SourceResult(
            source_name=self.name,
            source_type=self.source_type,
            status=status,
            items=all_items,
            errors=errors,
            fetch_time=fetch_time,
        )

    def _is_cloudflare_challenge(self, text: str) -> bool:
        lower = text.lower()
        return any(marker in lower for marker in CLOUDFLARE_MARKERS)

    def _parse_entry(self, entry: dict, blog_name: str, feed_url: str) -> NewsItem | None:
        from email.utils import parsedate_to_datetime

        try:
            title = entry.get("title", "").strip()
            if not title:
                return None

            link = entry.get("link", "")
            if not link.startswith("http"):
                return None

            published = None
            published_raw = entry.get("published") or entry.get("updated")
            if published_raw:
                try:
                    published = parsedate_to_datetime(published_raw)
                except (ValueError, TypeError):
                    pass

            author = entry.get("author") or entry.get("dc_creator", {}).get("$")
            summary = entry.get("summary") or entry.get("description", "")

            return NewsItem(
                id=link,
                title=title,
                url=link,
                source_type=SourceType.RSS,
                source_name=blog_name,
                author=author if author else None,
                published_at=published,
                content=summary[:500] if summary else None,
                metadata={"blog_name": blog_name, "feed_url": feed_url},
                fetched_at=datetime.now(timezone.utc),
            )
        except Exception:
            return None
