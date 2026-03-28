from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, field_validator


class SourceType(str, Enum):
    ARXIV = "arxiv"
    GITHUB = "github"
    HUGGINGFACE = "huggingface"
    RSS = "rss"


class NewsItem(BaseModel):
    id: str
    title: str
    url: str
    source_type: SourceType
    source_name: str
    author: str | None = None
    published_at: datetime | None = None
    content: str | None = None
    metadata: dict[str, Any] = {}
    fetched_at: datetime

    @field_validator("title")
    @classmethod
    def title_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("title must not be empty")
        return v

    @field_validator("url")
    @classmethod
    def url_has_scheme(cls, v: str) -> str:
        if not v.startswith(("http://", "https://")):
            raise ValueError("url must start with http:// or https://")
        return v


class SourceResult(BaseModel):
    source_name: str
    source_type: SourceType
    status: Literal["success", "partial", "failed"]
    items: list[NewsItem] = []
    errors: list[str] = []
    fetch_time: float = 0.0


class FetchMetadata(BaseModel):
    total_items: int = 0
    total_sources: int = 0
    successful_sources: int = 0
    failed_sources: int = 0
    fetch_time: float = 0.0
    source_results: list[SourceResult] = []


class ArxivConfig(BaseModel):
    enabled: bool = True
    categories: list[str] = ["cs.AI", "cs.CL", "cs.LG", "cs.CV"]


class GithubConfig(BaseModel):
    enabled: bool = True
    min_stars: int = 50
    languages: list[str] = ["python"]


class HuggingfaceConfig(BaseModel):
    enabled: bool = True


class RssConfig(BaseModel):
    enabled: bool = True
    custom_feeds: dict[str, str] = {}
