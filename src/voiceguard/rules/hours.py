"""INV-05: outbound calls only inside the permitted local-time window [start, end)."""
from __future__ import annotations

from ..models import Violation
from ..view import CallView


class CallingHoursRule:
    id = "INV-05"

    def __init__(self, start_hour: int = 9, end_hour: int = 21) -> None:
        if not 0 <= start_hour < end_hour <= 24:
            raise ValueError("invalid calling window")
        self.start_hour, self.end_hour = start_hour, end_hour

    def params(self) -> str:
        return f"window=[{self.start_hour},{self.end_hour})"

    def check(self, view: CallView) -> list[Violation]:
        if view.direction == "outbound" and not self.start_hour <= view.local_hour < self.end_hour:
            return [Violation(self.id, -1, f"outbound call at local hour {view.local_hour}")]
        return []
