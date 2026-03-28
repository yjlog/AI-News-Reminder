import logging
import re
from pathlib import Path

from pydantic import BaseModel

from ai_news_reminder.ai.base import AIProvider
from ai_news_reminder.models import NewsItem

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = Path(__file__).resolve().parent.parent / "config" / "prompts" / "summarize.txt"


class SummarizeResult(BaseModel):
    summary: str
    original_item: NewsItem
    token_count: int


class Summarizer:
    def __init__(self, provider: AIProvider, detail_level: str = "medium", language: str = "en"):
        self.provider = provider
        self.detail_level = detail_level
        self.language = language

    def summarize(self, items: list[NewsItem]) -> list[SummarizeResult]:
        if not items:
            return []

        batches = self._batch_items(items)
        results: list[SummarizeResult] = []

        for batch in batches:
            prompt = self._build_prompt(batch)
            token_count = self.provider.estimate_tokens(prompt)

            try:
                response = self.provider.complete(prompt, system=self._get_system_prompt())
                batch_results = self._parse_response(response, batch, token_count)
                results.extend(batch_results)
            except Exception as e:
                logger.warning("Summarization failed for batch: %s. Using raw content.", e)
                for item in batch:
                    results.append(
                        SummarizeResult(
                            summary=item.content or item.title,
                            original_item=item,
                            token_count=0,
                        )
                    )

        return results

    def _batch_items(self, items: list[NewsItem]) -> list[list[NewsItem]]:
        max_tokens = int(self.provider.max_input_tokens() * 0.8)
        batches: list[list[NewsItem]] = []
        current_batch: list[NewsItem] = []
        current_tokens = self.provider.estimate_tokens(self._get_system_prompt())

        for item in items:
            item_text = self._format_item(item)
            item_tokens = self.provider.estimate_tokens(item_text)

            if current_batch and current_tokens + item_tokens > max_tokens:
                batches.append(current_batch)
                current_batch = []
                current_tokens = self.provider.estimate_tokens(self._get_system_prompt())

            current_batch.append(item)
            current_tokens += item_tokens

        if current_batch:
            batches.append(current_batch)

        return batches

    def _format_item(self, item: NewsItem) -> str:
        parts = [f"[{item.title}]({item.url})"]
        if item.author:
            parts.append(f"By: {item.author}")
        if item.published_at:
            parts.append(f"Date: {item.published_at.strftime('%Y-%m-%d')}")
        if item.content:
            parts.append(f"Content: {item.content[:500]}")
        meta = item.metadata
        if meta.get("stars"):
            parts.append(f"Stars: {meta['stars']:,}")
        if meta.get("likes"):
            parts.append(f"Likes: {meta['likes']}")
        if meta.get("categories"):
            parts.append(f"Categories: {', '.join(meta['categories'])}")
        if meta.get("tags"):
            parts.append(f"Tags: {', '.join(meta['tags'][:5])}")
        if meta.get("kind"):
            parts.append(f"Type: {meta['kind']}")
        return " | ".join(parts)

    def _get_system_prompt(self) -> str:
        try:
            template = PROMPT_TEMPLATE.read_text(encoding="utf-8")
        except FileNotFoundError:
            template = "Summarize the following news items based only on the provided content."
        return template.replace("{detail_level}", self.detail_level).replace(
            "{language}", self.language
        )

    def _build_prompt(self, batch: list[NewsItem]) -> str:
        lines = []
        for i, item in enumerate(batch, 1):
            lines.append(f"{i}. {self._format_item(item)}")
        return "\n".join(lines)

    def _parse_response(
        self, response: str, batch: list[NewsItem], token_count: int
    ) -> list[SummarizeResult]:
        lines = response.strip().split("\n")
        summaries: list[str] = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            match = re.match(r"^\d+[\.\)]\s*(.*)", line)
            if match:
                summaries.append(match.group(1).strip())
            elif summaries:
                summaries[-1] += " " + line
            else:
                summaries.append(line)

        results: list[SummarizeResult] = []
        for i, item in enumerate(batch):
            summary = summaries[i] if i < len(summaries) else (item.content or item.title)
            results.append(
                SummarizeResult(
                    summary=summary,
                    original_item=item,
                    token_count=token_count // max(len(batch), 1),
                )
            )

        return results
