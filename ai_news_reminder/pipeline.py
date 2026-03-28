from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path

from ai_news_reminder.config import AppConfig
from ai_news_reminder.models import NewsItem, SourceResult, SourceType
from ai_news_reminder.sources import get_enabled_sources

SOURCE_PRIORITY: dict[SourceType, int] = {
    SourceType.ARXIV: 4,
    SourceType.HUGGINGFACE: 3,
    SourceType.RSS: 2,
    SourceType.GITHUB: 1,
}

FUZZY_THRESHOLD = 0.7


@dataclass
class PipelineResult:
    output_path: Path
    total_items: int = 0
    filtered_count: int = 0
    summarized_count: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    estimated_cost: float = 0.0
    ai_used: bool = False


def deduplicate_items(items: list[NewsItem]) -> list[NewsItem]:
    if not items:
        return []

    seen_urls: dict[str, NewsItem] = {}
    for item in items:
        normalized_url = item.url.rstrip("/")
        if "#" in normalized_url:
            normalized_url = normalized_url.split("#")[0]
        if normalized_url not in seen_urls:
            seen_urls[normalized_url] = item

    url_deduped = list(seen_urls.values())

    seen_arxiv: dict[str, NewsItem] = {}
    for item in url_deduped:
        arxiv_id = item.metadata.get("arxiv_id")
        if arxiv_id and arxiv_id in seen_arxiv:
            existing = seen_arxiv[arxiv_id]
            if SOURCE_PRIORITY.get(item.source_type, 0) > SOURCE_PRIORITY.get(
                existing.source_type, 0
            ):
                seen_arxiv[arxiv_id] = item
        elif arxiv_id:
            seen_arxiv[arxiv_id] = item

    arxiv_ids_set: set[str] = set()
    arxiv_deduped: list[NewsItem] = []
    for item in url_deduped:
        arxiv_id = item.metadata.get("arxiv_id")
        if arxiv_id:
            if arxiv_id in arxiv_ids_set:
                continue
            arxiv_ids_set.add(arxiv_id)
            arxiv_deduped.append(seen_arxiv[arxiv_id])
        else:
            arxiv_deduped.append(item)

    kept: list[NewsItem] = []
    removed_indices: set[int] = set()

    for i, item_a in enumerate(arxiv_deduped):
        if i in removed_indices:
            continue
        for j in range(i + 1, len(arxiv_deduped)):
            if j in removed_indices:
                continue
            item_b = arxiv_deduped[j]
            ratio = SequenceMatcher(None, item_a.title.lower(), item_b.title.lower()).ratio()
            if ratio >= FUZZY_THRESHOLD:
                priority_a = SOURCE_PRIORITY.get(item_a.source_type, 0)
                priority_b = SOURCE_PRIORITY.get(item_b.source_type, 0)
                if priority_b > priority_a:
                    removed_indices.add(i)
                    break
                else:
                    removed_indices.add(j)

    for i, item in enumerate(arxiv_deduped):
        if i not in removed_indices:
            kept.append(item)

    return kept


def filter_by_date(items: list[NewsItem], days: int) -> list[NewsItem]:
    if days <= 0:
        return items
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    filtered: list[NewsItem] = []
    for item in items:
        if item.published_at is None:
            filtered.append(item)
        elif item.published_at >= cutoff:
            filtered.append(item)
    return filtered


async def run_pipeline(config: AppConfig) -> PipelineResult:
    from ai_news_reminder.generator import generate_markdown

    adapters = get_enabled_sources(config)
    if not adapters:
        return _write_empty(config)

    import asyncio

    tasks = [adapter.fetch(config) for adapter in adapters]
    results = await asyncio.gather(*tasks)

    all_items: list[NewsItem] = []
    for r in results:
        all_items.extend(r.items)

    all_items = filter_by_date(all_items, config.days)

    if config.incremental:
        from ai_news_reminder.history import filter_new_items

        original_count = len(all_items)
        all_items = filter_new_items(all_items)
        skipped = original_count - len(all_items)
        if skipped > 0:
            import logging

            logging.getLogger(__name__).info(
                "Incremental mode: skipped %d previously seen items", skipped
            )

    all_items = deduplicate_items(all_items)
    all_items.sort(
        key=lambda x: x.published_at or datetime.min.replace(tzinfo=timezone.utc), reverse=True
    )

    summaries: dict[str, str] | None = None
    total_input_tokens = 0
    total_output_tokens = 0
    ai_used = False

    try:
        from ai_news_reminder.ai import create_provider
        from ai_news_reminder.filter import ContentFilter
        from ai_news_reminder.summarizer import Summarizer

        provider = create_provider(config.ai)
        summarizer = Summarizer(
            provider, detail_level=config.ai.detail_level, language=config.ai.language
        )
        content_filter = ContentFilter(provider)

        filtered = content_filter.filter_items(all_items)
        filtered_items = [f.item for f in filtered]

        sum_results = summarizer.summarize(filtered_items)

        summaries = {sr.original_item.id: sr.summary for sr in sum_results}
        total_input_tokens = sum(sr.token_count for sr in sum_results)
        total_output_tokens = sum(provider.estimate_tokens(sr.summary) for sr in sum_results)
        ai_used = True

    except Exception as e:
        import logging

        logging.getLogger(__name__).warning("AI pipeline failed, using raw output: %s", e)

    markdown = generate_markdown(all_items, config.days, list(results), summaries)

    output_path = _get_output_path(config)
    output_path.write_text(markdown, encoding="utf-8")

    if config.incremental and all_items:
        from ai_news_reminder.history import mark_items_seen, update_last_run

        mark_items_seen(all_items)
        update_last_run()

    return PipelineResult(
        output_path=output_path,
        total_items=len(all_items),
        filtered_count=len(all_items) - (len(summaries) if summaries else 0),
        summarized_count=len(summaries) if summaries else 0,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        ai_used=ai_used,
    )


def _write_empty(config: AppConfig) -> PipelineResult:
    from ai_news_reminder.generator import generate_markdown

    markdown = generate_markdown([], config.days, [])
    output_path = _get_output_path(config)
    output_path.write_text(markdown, encoding="utf-8")
    return PipelineResult(output_path=output_path)


def _get_output_path(config: AppConfig) -> Path:
    if config.output:
        return config.output
    today = datetime.now().strftime("%Y-%m-%d")
    filename = config.output_pattern.replace("{date}", today).replace("{days}", str(config.days))
    return Path(filename)
