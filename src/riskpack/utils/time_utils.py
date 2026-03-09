from __future__ import annotations

from datetime import date, datetime, timedelta


def parse_as_of(value: str | None) -> date:
    if value:
        return datetime.strptime(value, "%Y-%m-%d").date()
    return date.today()


def date_range(as_of: date, history_days: int) -> tuple[date, date]:
    start = as_of - timedelta(days=history_days)
    return start, as_of
