import asyncio
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import feedparser
import httpx

from ai_news_reminder.config import AppConfig
from ai_news_reminder.models import NewsItem, SourceResult, SourceType
from ai_news_reminder.sources import register_source
from ai_news_reminder.sources.base import SourceAdapter

logger = logging.getLogger(__name__)

ARXIV_API_BASE = "http://export.arxiv.org/api/query"


@register_source(SourceType.ARXIV)
class ArxivSource(SourceAdapter):
    @property
    def name(self) -> str:
        return "arXiv"

    @property
    def source_type(self) -> SourceType:
        return SourceType.ARXIV

    async def fetch(self, config: AppConfig) -> SourceResult:
        start_time = asyncio.get_event_loop().time()
        categories = config.sources.arxiv.categories
        since = datetime.now(timezone.utc) - timedelta(days=config.days)
        since_str = since.strftime("%Y%m%d")

        all_items: list[NewsItem] = []
        errors: list[str] = []
        any_success = False

        for i, category in enumerate(categories):
            if i > 0:
                await asyncio.sleep(3)

            url = (
                f"{ARXIV_API_BASE}?"
                f"search_query=cat:{category}+AND+submittedDate:[{since_str}+TO+99991231]"
                f"&sortBy=submittedDate&sortOrder=descending&max_results=100"
            )

            try:
                async with httpx.AsyncClient(timeout=30) as client:
                    resp = await client.get(url)
                    resp.raise_for_status()

                feed = feedparser.parse(resp.text)
                for entry in feed.entries:
                    item = self._parse_entry(entry)
                    if item:
                        all_items.append(item)
                any_success = True

            except Exception as e:
                errors.append(f"{category}: {e}")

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

    def _parse_entry(self, entry) -> NewsItem | None:
        try:
            entry_id = entry.get("id", "")
            arxiv_id_match = re.search(r"(\d{4}\.\d{4,5})", entry_id)
            arxiv_id = arxiv_id_match.group(1) if arxiv_id_match else entry_id

            link = entry.get("link", "")
            if not link.startswith("http"):
                link = f"https://arxiv.org/abs/{arxiv_id}"

            title = entry.get("title", "").replace("\n", " ").strip()
            if not title:
                return None

            authors = [
                a.get("name", "")
                for a in entry.get("authors", [])
                if a.get("name")
            ]

            published = None
            if entry.get("published"):
                try:
                    published = parsedate_to_datetime(entry["published"])
                except (ValueError, TypeError):
                    pass

            categories = [
                t.get("term", "")
                for t in entry.get("tags", [])
                if t.get("term")
            ]
            primary = entry.get("arxiv_primary_category", {})
            if primary.get("term"):
                cat = primary["term"]
                if cat not in categories:
                    categories.insert(0, cat)

            content = entry.get("summary", "").replace("\n", " ").strip()

            return NewsItem(
                id=arxiv_id,
                title=title,
                url=link,
                source_type=SourceType.ARXIV,
                source_name="arXiv",
                author=", ".join(authors) if authors else None,
                published_at=published,
                content=content,
                metadata={"arxiv_id": arxiv_id, "categories": categories, "authors": authors},
                fetched_at=datetime.now(timezone.utc),
            )
        except Exception:
            return None
