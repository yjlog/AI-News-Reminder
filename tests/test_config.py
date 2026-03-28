from pathlib import Path

import pytest
from pydantic import ValidationError

from ai_news_reminder.config import AppConfig, load_config


class TestAppConfig:
    def test_default_config(self):
        cfg = load_config()
        assert cfg.days == 5
        assert cfg.output is None
        assert cfg.dry_run is False
        assert cfg.sources.arxiv.enabled is True
        assert cfg.sources.github.min_stars == 50

    def test_load_from_toml(self, tmp_path):
        toml_file = tmp_path / "config.toml"
        toml_file.write_text(
            "days = 3\n[sources.github]\nmin_stars = 100\n",
            encoding="utf-8",
        )
        cfg = load_config(config_path=toml_file)
        assert cfg.days == 3
        assert cfg.sources.github.min_stars == 100

    def test_env_overrides_toml(self, tmp_path, monkeypatch):
        toml_file = tmp_path / "config.toml"
        toml_file.write_text("days = 3\n", encoding="utf-8")
        monkeypatch.setenv("AI_NEWS_DAYS", "7")
        cfg = load_config(config_path=toml_file)
        assert cfg.days == 7

    def test_invalid_days_zero(self):
        with pytest.raises(ValidationError):
            AppConfig(days=0)

    def test_invalid_days_negative(self):
        with pytest.raises(ValidationError):
            AppConfig(days=-1)

    def test_invalid_days_too_large(self):
        with pytest.raises(ValidationError):
            AppConfig(days=999)

    def test_missing_toml_uses_defaults(self, tmp_path):
        cfg = load_config(config_path=tmp_path / "nonexistent.toml")
        assert cfg.days == 5
        assert cfg.sources.arxiv.enabled is True

    def test_load_config_with_overrides(self):
        cfg = load_config(days=10, dry_run=True)
        assert cfg.days == 10
        assert cfg.dry_run is True

    def test_load_config_with_incremental(self):
        cfg = load_config(incremental=True)
        assert cfg.incremental is True

    def test_output_pattern_default(self):
        cfg = load_config()
        assert cfg.output_pattern == "ai_news_{date}.md"

    def test_output_pattern_from_toml(self, tmp_path):
        toml_file = tmp_path / "config.toml"
        toml_file.write_text('output_pattern = "digest_{date}_{days}d.md"\n', encoding="utf-8")
        cfg = load_config(config_path=toml_file)
        assert cfg.output_pattern == "digest_{date}_{days}d.md"

    def test_custom_feeds_default(self):
        cfg = load_config()
        assert cfg.sources.rss.custom_feeds == {}

    def test_custom_feeds_from_toml(self, tmp_path):
        toml_file = tmp_path / "config.toml"
        toml_file.write_text(
            '[sources.rss.custom_feeds]\n"My Blog" = "https://example.com/feed.xml"\n',
            encoding="utf-8",
        )
        cfg = load_config(config_path=toml_file)
        assert cfg.sources.rss.custom_feeds == {"My Blog": "https://example.com/feed.xml"}
