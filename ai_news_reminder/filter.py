import json
import logging
from pathlib import Path

from pydantic import BaseModel, Field

from ai_news_reminder.ai.base import AIProvider
from ai_news_reminder.models import NewsItem

logger = logging.getLogger(__name__)

FILTER_TEMPLATE = Path(__file__).resolve().parent.parent / "config" / "prompts" / "filter.txt"


class FilteredResult(BaseModel):
    item: NewsItem
    score: float = Field(ge=0.0, le=10.0)
    reason: str = ""


class ContentFilter:
    def __init__(self, provider: AIProvider, min_score: float = 6.0, max_items: int = 50):
        self.provider = provider
        self.min_score = min_score
        self.max_items = max_items

    def filter_items(self, items: list[NewsItem]) -> list[FilteredResult]:
        if not items:
            return []

        try:
            batches = self._batch_items(items)
            all_results: list[FilteredResult] = []
            ai_failed = False

            for batch in batches:
                prompt = self._build_prompt(batch)
                try:
                    response = self.provider.complete(prompt, system=self._get_system_prompt())
                    results = self._parse_scores(response, batch)
                    all_results.extend(results)
                except Exception as e:
                    logger.warning("Filtering failed for batch, keeping all items: %s", e)
                    ai_failed = True
                    all_results.extend(
                        FilteredResult(item=item, score=10.0, reason="Filter unavailable")
                        for item in batch
                    )

            all_results.sort(key=lambda x: x.score, reverse=True)
            if ai_failed:
                return all_results[: self.max_items]
            filtered = [r for r in all_results if r.score >= self.min_score]
            return filtered[: self.max_items]

        except Exception as e:
            logger.warning("Content filtering failed entirely, returning all items: %s", e)
            return [
                FilteredResult(item=item, score=0.0, reason="Filter unavailable") for item in items
            ]

    def _batch_items(self, items: list[NewsItem]) -> list[list[NewsItem]]:
        max_tokens = int(self.provider.max_input_tokens() * 0.8)
        batches: list[list[NewsItem]] = []
        current_batch: list[NewsItem] = []
        current_tokens = 0

        for item in items:
            item_text = self._format_item(item)
            item_tokens = self.provider.estimate_tokens(item_text)

            if current_batch and current_tokens + item_tokens > max_tokens:
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0

            current_batch.append(item)
            current_tokens += item_tokens

        if current_batch:
            batches.append(current_batch)

        return batches

    def _format_item(self, item: NewsItem) -> str:
        parts = [f"[{item.title}]({item.url})"]
        if item.author:
            parts.append(f"By: {item.author}")
        if item.content:
            parts.append(f"Content: {item.content[:300]}")
        meta = item.metadata
        if meta.get("stars"):
            parts.append(f"Stars: {meta['stars']:,}")
        if meta.get("likes"):
            parts.append(f"Likes: {meta['likes']}")
        if meta.get("downloads"):
            parts.append(f"Downloads: {meta['downloads']:,}")
        if meta.get("categories"):
            parts.append(f"Categories: {', '.join(meta['categories'])}")
        if meta.get("tags"):
            parts.append(f"Tags: {', '.join(meta['tags'][:5])}")
        return " | ".join(parts)

    def _get_system_prompt(self) -> str:
        try:
            return FILTER_TEMPLATE.read_text(encoding="utf-8")
        except FileNotFoundError:
            return "Score each news item 1-10 for influence and importance. Return JSON array."

    def _build_prompt(self, batch: list[NewsItem]) -> str:
        lines = []
        for i, item in enumerate(batch):
            lines.append(f"Item {i}: {self._format_item(item)}")
        return "\n".join(lines)

    def _parse_scores(self, response: str, batch: list[NewsItem]) -> list[FilteredResult]:
        try:
            text = response.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1] if "\n" in text else text[3:]
                if text.endswith("```"):
                    text = text[:-3]
            data = json.loads(text)
        except (json.JSONDecodeError, IndexError):
            logger.warning("Failed to parse filter response as JSON, keeping all items")
            return [FilteredResult(item=item, score=10.0, reason="Parse error") for item in batch]

        results: list[FilteredResult] = []
        for entry in data:
            idx = entry.get("index", 0)
            score = float(entry.get("score", 0))
            reason = entry.get("reason", "")
            if 0 <= idx < len(batch):
                results.append(FilteredResult(item=batch[idx], score=score, reason=reason))

        for i, item in enumerate(batch):
            if not any(r.item.id == item.id for r in results):
                results.append(FilteredResult(item=item, score=5.0, reason="Unscored"))

        return results
