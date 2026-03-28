import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from ai_news_reminder.models import ArxivConfig, GithubConfig, HuggingfaceConfig, RssConfig

_TOML_CANDIDATES = ["config.toml", "ai_news_config.toml"]
_toml_overrides: dict[str, Any] = {}


class SourceConfigs(BaseModel):
    arxiv: ArxivConfig = Field(default_factory=ArxivConfig)
    github: GithubConfig = Field(default_factory=GithubConfig)
    huggingface: HuggingfaceConfig = Field(default_factory=HuggingfaceConfig)
    rss: RssConfig = Field(default_factory=RssConfig)


class AIConfig(BaseModel):
    provider: str = Field(default="openai")
    model: str = Field(default="gpt-4o-mini")
    api_key: str | None = Field(default=None)
    base_url: str | None = Field(default=None)
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_retries: int = Field(default=3, ge=1, le=10)
    detail_level: Literal["brief", "medium", "deep"] = Field(default="medium")
    language: str = Field(default="en")


def _load_toml_data(path: Path | None = None) -> dict[str, Any]:
    candidates = [path] if path is not None else [Path(n) for n in _TOML_CANDIDATES]
    for p in candidates:
        try:
            with open(p, "rb") as f:
                return tomllib.load(f)
        except (FileNotFoundError, PermissionError):
            continue
    return {}


class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AI_NEWS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
    )

    days: int = Field(default=5, ge=1, le=90)
    output: Path | None = Field(default=None)
    output_pattern: str = Field(default="ai_news_{date}.md")
    dry_run: bool = Field(default=False)
    incremental: bool = Field(default=False)
    sources: SourceConfigs = Field(default_factory=SourceConfigs)
    ai: AIConfig = Field(default_factory=AIConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        from pydantic_settings.sources import InitSettingsSource

        toml_source = InitSettingsSource(
            settings_cls,
            init_kwargs=_toml_overrides.copy(),
        )
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            toml_source,
        )


def load_config(
    config_path: Path | None = None,
    days: int | None = None,
    output: Path | None = None,
    dry_run: bool | None = None,
    incremental: bool | None = None,
    detail_level: Literal["brief", "medium", "deep"] | None = None,
    language: str | None = None,
) -> AppConfig:
    global _toml_overrides
    _toml_overrides = _load_toml_data(config_path)
    try:
        overrides: dict[str, Any] = {}
        if days is not None:
            overrides["days"] = days
        if output is not None:
            overrides["output"] = output
        if dry_run is not None:
            overrides["dry_run"] = dry_run
        if incremental is not None:
            overrides["incremental"] = incremental
        ai_overrides: dict[str, Any] = {}
        if detail_level is not None:
            ai_overrides["detail_level"] = detail_level
        if language is not None:
            ai_overrides["language"] = language
        if ai_overrides:
            overrides["ai"] = AIConfig(**ai_overrides)
        return AppConfig(**overrides)
    finally:
        _toml_overrides = {}
