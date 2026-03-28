import json
from datetime import datetime, timezone
from pathlib import Path

from ai_news_reminder.models import NewsItem

DEFAULT_HISTORY_PATH = Path.home() / ".ai_news_history.json"
MAX_HISTORY_ITEMS = 5000


def load_seen_ids(history_path: Path = DEFAULT_HISTORY_PATH) -> set[str]:
    if not history_path.exists():
        return set()
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
        return set(data.get("seen_ids", []))
    except (json.JSONDecodeError, KeyError):
        return set()


def save_seen_ids(
    seen_ids: set[str],
    history_path: Path = DEFAULT_HISTORY_PATH,
) -> None:
    trimmed = list(seen_ids)[-MAX_HISTORY_ITEMS:]
    history_path.write_text(
        json.dumps({"seen_ids": trimmed}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def filter_new_items(
    items: list[NewsItem],
    history_path: Path = DEFAULT_HISTORY_PATH,
) -> list[NewsItem]:
    seen = load_seen_ids(history_path)
    return [item for item in items if item.id not in seen]


def mark_items_seen(
    items: list[NewsItem],
    history_path: Path = DEFAULT_HISTORY_PATH,
) -> None:
    seen = load_seen_ids(history_path)
    seen.update(item.id for item in items)
    save_seen_ids(seen, history_path)


def get_last_run_time(history_path: Path = DEFAULT_HISTORY_PATH) -> datetime | None:
    if not history_path.exists():
        return None
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
        ts = data.get("last_run")
        if ts:
            return datetime.fromisoformat(ts)
    except (json.JSONDecodeError, KeyError, ValueError):
        pass
    return None


def update_last_run(history_path: Path = DEFAULT_HISTORY_PATH) -> None:
    seen = load_seen_ids(history_path)
    data = {
        "seen_ids": list(seen)[-MAX_HISTORY_ITEMS:],
        "last_run": datetime.now(timezone.utc).isoformat(),
    }
    history_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
