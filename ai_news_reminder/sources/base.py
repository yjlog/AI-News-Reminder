from abc import ABC, abstractmethod

from ai_news_reminder.config import AppConfig
from ai_news_reminder.models import SourceResult, SourceType


class SourceAdapter(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def source_type(self) -> SourceType:
        ...

    @abstractmethod
    async def fetch(self, config: AppConfig) -> SourceResult:
        ...
