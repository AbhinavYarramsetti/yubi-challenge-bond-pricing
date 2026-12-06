"""Business-day calendars and roll conventions."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from pathlib import Path


class Roll(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


@dataclass(frozen=True)
class HolidayCalendar:
    name: str = "WEEKENDS"
    holidays: frozenset[date] = field(default_factory=frozenset)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def adjust(self, d: date, roll: Roll) -> date:
        if roll is Roll.UNADJUSTED or self.is_business_day(d):
            return d
        if roll is Roll.PRECEDING:
            return self._step(d, -1)
        nxt = self._step(d, +1)
        if roll is Roll.MODIFIED_FOLLOWING and nxt.month != d.month:
            return self._step(d, -1)
        return nxt

    def _step(self, d: date, direction: int) -> date:
        cur = d
        for _ in range(366):  # a calendar can never close for a year: guard against bad data
            cur = cur + timedelta(days=direction)
            if self.is_business_day(cur):
                return cur
        raise ValueError(f"No business day within a year of {d} in calendar {self.name}")

    @classmethod
    def from_json(cls, path: str | Path) -> "HolidayCalendar":
        raw = json.loads(Path(path).read_text())
        return cls(name=raw["name"], holidays=frozenset(date.fromisoformat(x) for x in raw["holidays"]))


WEEKENDS_ONLY = HolidayCalendar()
