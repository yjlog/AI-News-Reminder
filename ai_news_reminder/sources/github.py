import asyncio
import logging
import os
from datetime import datetime, timedelta, timezone

import httpx

from ai_news_reminder.config import AppConfig
from ai_news_reminder.models import NewsItem, SourceResult, SourceType
from ai_news_reminder.sources import register_source
from ai_news_reminder.sources.base import SourceAdapter

logger = logging.getLogger(__name__)

GITHUB_SEARCH_URL = "https://api.github.com/search/repositories"


@register_source(SourceType.GITHUB)
class GithubSource(SourceAdapter):
    @property
    def name(self) -> str:
        return "GitHub"

    @property
    def source_type(self) -> SourceType:
        return SourceType.GITHUB

    async def fetch(self, config: AppConfig) -> SourceResult:
        start_time = asyncio.get_event_loop().time()
        since = (datetime.now(timezone.utc) - timedelta(days=config.days)).strftime("%Y-%m-%d")
        min_stars = config.sources.github.min_stars
        languages = config.sources.github.languages

        all_items: list[NewsItem] = []
        errors: list[str] = []

        for lang in languages:
            query = (
                f"topic:machine-learning topic:deep-learning topic:ai "
                f"pushed:>{since} stars:>{min_stars} language:{lang}"
            )
            url = (
                f"{GITHUB_SEARCH_URL}"
                f"?q={query}&sort=stars&order=desc&per_page=30"
            )

            headers = {
                "Accept": "application/vnd.github.v3+json",
            }
            token = os.getenv("GITHUB_TOKEN")
            if token:
                headers["Authorization"] = f"Bearer {token}"

            try:
                async with httpx.AsyncClient(timeout=30) as client:
                    resp = await client.get(url, headers=headers)

                    remaining = resp.headers.get("x-ratelimit-remaining")
                    if remaining is not None and int(remaining) < 5:
                        logger.warning("GitHub rate limit nearly exhausted: %s remaining", remaining)

                    resp.raise_for_status()
                    data = resp.json()

                    if data.get("incomplete_results"):
                        errors.append("Search results may be incomplete (GitHub truncated)")

                    for item in data.get("items", []):
                        parsed = self._parse_repo(item)
                        if parsed:
                            all_items.append(parsed)

            except httpx.HTTPStatusError as e:
                if e.response.status_code == 403:
                    errors.append(f"Rate limited ({lang}). Set GITHUB_TOKEN for higher limits.")
                else:
                    errors.append(f"{lang}: HTTP {e.response.status_code}")
            except Exception as e:
                errors.append(f"{lang}: {e}")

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

    def _parse_repo(self, item: dict) -> NewsItem | None:
        try:
            title = item.get("full_name", "")
            if not title:
                return None

            pushed = item.get("pushed_at")
            published = None
            if pushed:
                try:
                    published = datetime.fromisoformat(pushed.replace("Z", "+00:00"))
                except (ValueError, TypeError):
                    pass

            return NewsItem(
                id=str(item.get("id", "")),
                title=title,
                url=item.get("html_url", ""),
                source_type=SourceType.GITHUB,
                source_name="GitHub",
                author=item.get("owner", {}).get("login") if item.get("owner") else None,
                published_at=published,
                content=item.get("description"),
                metadata={
                    "stars": item.get("stargazers_count", 0),
                    "language": item.get("language"),
                    "topics": item.get("topics", []),
                    "forks": item.get("forks_count", 0),
                },
                fetched_at=datetime.now(timezone.utc),
            )
        except Exception:
            return None
