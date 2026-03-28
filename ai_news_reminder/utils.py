from pathlib import Path

ENCODING = "utf-8"


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def format_date(date) -> str:
    from datetime import datetime

    if isinstance(date, datetime):
        return date.strftime("%Y-%m-%d")
    if isinstance(date, str):
        return date
    return str(date)
