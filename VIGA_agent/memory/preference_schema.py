from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


PreferenceCategory = Literal["style", "density", "preserve", "edit", "function", "object", "forbid"]


@dataclass(slots=True)
class PreferenceEntry:
    preference_id: str
    category: PreferenceCategory
    key: str
    value: str
    source: str
    confidence: float = 0.7
    first_seen_turn: int = 0
    last_seen_turn: int = 0
    mention_count: int = 1
    last_verified_at: int = 0
    room_types: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PreferenceMemorySnapshot:
    user_id: str
    entries: list[PreferenceEntry] = field(default_factory=list)
    last_updated_turn: int = 0
    diagnostics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "entries": [entry.to_dict() for entry in self.entries],
            "last_updated_turn": self.last_updated_turn,
            "diagnostics": list(self.diagnostics),
        }
