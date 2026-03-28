from ai_news_reminder.config import AppConfig
from ai_news_reminder.models import SourceType
from ai_news_reminder.sources.base import SourceAdapter

_SOURCE_REGISTRY: dict[SourceType, type[SourceAdapter]] = {}


def register_source(source_type: SourceType):
    def decorator(cls: type[SourceAdapter]) -> type[SourceAdapter]:
        _SOURCE_REGISTRY[source_type] = cls
        return cls
    return decorator


def get_enabled_sources(config: AppConfig) -> list[SourceAdapter]:
    from ai_news_reminder.sources import arxiv, github, huggingface, rss  # noqa: F401

    adapters = []
    source_config_map = {
        SourceType.ARXIV: config.sources.arxiv,
        SourceType.GITHUB: config.sources.github,
        SourceType.HUGGINGFACE: config.sources.huggingface,
        SourceType.RSS: config.sources.rss,
    }

    for source_type, adapter_cls in _SOURCE_REGISTRY.items():
        source_config = source_config_map.get(source_type)
        if source_config and getattr(source_config, "enabled", True):
            adapters.append(adapter_cls())

    return adapters
