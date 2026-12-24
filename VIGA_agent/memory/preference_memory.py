from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Iterable

from ..object_types import infer_canonical_type
from ..schemas import DesignBrief, Requirement
from .preference_schema import PreferenceEntry, PreferenceMemorySnapshot


_STYLE_PATTERNS = {
    "warm modern": "warm_modern",
    "warm and modern": "warm_modern",
    "modern": "modern",
    "minimalist": "minimal",
    "minimal": "minimal",
    "cozy": "cozy",
    "industrial": "industrial",
    "scandinavian": "scandinavian",
    "natural": "natural",
    "温暖现代": "warm_modern",
    "温暖": "warm",
    "现代": "modern",
    "极简": "minimal",
    "简约": "minimal",
    "舒适": "cozy",
    "北欧": "scandinavian",
    "工业风": "industrial",
    "自然": "natural",
}
_DENSITY_PATTERNS = {
    "not too crowded": "open",
    "spacious": "open",
    "airy": "open",
    "open layout": "open",
    "open layouts": "open",
    "留白": "open",
    "通透": "open",
    "开阔": "open",
    "不要太挤": "open",
    "不拥挤": "open",
    "layered": "full",
    "full": "full",
    "richly decorated": "full",
    "丰富": "full",
    "满一点": "full",
}
_PRESERVE_PATTERNS = {
    "avoid moving": ("layout_stability", "high"),
    "do not move": ("layout_stability", "high"),
    "don't move": ("layout_stability", "high"),
    "keep the main furniture where it is": ("layout_stability", "high"),
    "keep the layout": ("layout_stability", "high"),
    "preserve": ("layout_stability", "medium"),
    "retain": ("layout_stability", "medium"),
    "保留": ("layout_stability", "medium"),
    "保持": ("layout_stability", "medium"),
    "不要移动": ("layout_stability", "high"),
    "别动": ("layout_stability", "high"),
    "尽量少动": ("layout_stability", "high"),
}
_EDIT_PATTERNS = {
    "add more storage": "storage_upgrade",
    "extra storage": "storage_upgrade",
    "storage upgrade": "storage_upgrade",
    "refresh": "refresh",
    "update the room": "refresh",
    "replace": "replace",
    "swap": "replace",
    "redecorate": "refresh",
    "增加收纳": "storage_upgrade",
    "储物增强": "storage_upgrade",
    "刷新": "refresh",
    "更新一下": "refresh",
    "替换": "replace",
}
_FUNCTION_PATTERNS = {
    "reading corner": "reading_corner",
    "reading nook": "reading_corner",
    "workspace": "workspace",
    "workstation": "workspace",
    "storage boost": "storage_enhancement",
    "收纳增强": "storage_enhancement",
    "阅读角": "reading_corner",
    "工作区": "workspace",
}
_OBJECT_PATTERNS = {
    "plant": "plant",
    "plants": "plant",
    "potted plant": "plant",
    "mirror": "mirror",
    "mirrors": "mirror",
    "bookshelf": "bookshelf",
    "storage": "storage",
    "shoe rack": "rack",
    "绿植": "plant",
    "植物": "plant",
    "镜子": "mirror",
    "书架": "bookshelf",
    "收纳": "storage",
    "储物": "storage",
}
_FORBID_OBJECT_PATTERNS = {
    "tv": "tv",
    "television": "tv",
    "sofa": "sofa",
    "extra sofa": "sofa",
    "电视": "tv",
    "沙发": "sofa",
}
_NEGATION_HINTS = ("do not", "don't", "without", "no ", "不要", "别", "禁止", "不能有")
_MAX_EVIDENCE_ITEMS = 3


def initialize_preference_memory(user_id: str) -> PreferenceMemorySnapshot:
    return PreferenceMemorySnapshot(user_id=user_id)


def update_preference_memory(
    memory: PreferenceMemorySnapshot,
    *,
    design_brief: DesignBrief | None = None,
    user_messages: Iterable[str] | None = None,
    room_type: str = "",
    turn_index: int = 0,
) -> PreferenceMemorySnapshot:
    candidate_entries: list[PreferenceEntry] = []
    diagnostics: list[str] = []
    resolved_room_type = str(room_type or getattr(design_brief, "room_type", "") or "").strip()

    if design_brief is not None:
        design_brief_entries = extract_preference_entries_from_design_brief(
            design_brief,
            turn_index=turn_index,
        )
        candidate_entries.extend(design_brief_entries)
        diagnostics.append(f"design brief yielded {len(design_brief_entries)} preference entries")

    if user_messages:
        message_entries = extract_preference_entries_from_messages(
            user_messages,
            room_type=resolved_room_type,
            turn_index=turn_index,
        )
        candidate_entries.extend(message_entries)
        diagnostics.append(f"user messages yielded {len(message_entries)} preference entries")

    merged_entries = list(memory.entries)
    for entry in candidate_entries:
        _merge_preference_entry(merged_entries, entry)

    merged_entries.sort(
        key=lambda item: (
            item.category,
            -item.confidence,
            -item.mention_count,
            item.key,
            item.value,
        )
    )
    return PreferenceMemorySnapshot(
        user_id=memory.user_id,
        entries=merged_entries,
        last_updated_turn=max(memory.last_updated_turn, turn_index),
        diagnostics=[*memory.diagnostics, *diagnostics],
    )


def extract_preference_entries_from_design_brief(
    design_brief: DesignBrief,
    *,
    turn_index: int = 0,
) -> list[PreferenceEntry]:
    entries: list[PreferenceEntry] = []
    room_type = getattr(design_brief, "room_type", "")

    entries.extend(
        extract_preference_entries_from_messages(
            [design_brief.original_request],
            room_type=room_type,
            turn_index=turn_index,
            source="design_brief_original_request",
        )
    )

    for requirement in design_brief.requirements:
        entries.extend(
            _extract_requirement_preferences(
                requirement,
                room_type=room_type,
                turn_index=turn_index,
            )
        )
    return _dedupe_entries(entries)


def extract_preference_entries_from_messages(
    messages: Iterable[str],
    *,
    room_type: str = "",
    turn_index: int = 0,
    source: str = "user_message",
) -> list[PreferenceEntry]:
    entries: list[PreferenceEntry] = []
    for raw_text in messages:
        text = str(raw_text or "").strip()
        if not text:
            continue
        entries.extend(_extract_style_preferences(text, room_type=room_type, source=source, turn_index=turn_index))
        entries.extend(_extract_density_preferences(text, room_type=room_type, source=source, turn_index=turn_index))
        entries.extend(_extract_preserve_preferences(text, room_type=room_type, source=source, turn_index=turn_index))
        entries.extend(_extract_edit_preferences(text, room_type=room_type, source=source, turn_index=turn_index))
        entries.extend(_extract_function_preferences(text, room_type=room_type, source=source, turn_index=turn_index))
        entries.extend(_extract_object_preferences(text, room_type=room_type, source=source, turn_index=turn_index))
        entries.extend(_extract_forbid_preferences(text, room_type=room_type, source=source, turn_index=turn_index))
    return _dedupe_entries(entries)


def summarize_preference_memory(memory: PreferenceMemorySnapshot) -> dict[str, object]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for entry in memory.entries:
        grouped[entry.category].append(
            {
                "key": entry.key,
                "value": entry.value,
                "confidence": round(entry.confidence, 3),
                "mention_count": entry.mention_count,
                "sources": entry.source,
            }
        )
    ordered_categories = dict(sorted(grouped.items(), key=lambda item: item[0]))
    return {
        "user_id": memory.user_id,
        "num_entries": len(memory.entries),
        "last_updated_turn": memory.last_updated_turn,
        "categories": ordered_categories,
        "diagnostics": list(memory.diagnostics),
    }


def _extract_requirement_preferences(
    requirement: Requirement,
    *,
    room_type: str,
    turn_index: int,
) -> list[PreferenceEntry]:
    source = f"design_brief_{requirement.type}"
    text = requirement.text
    entries: list[PreferenceEntry] = []

    if requirement.type == "style":
        entries.extend(_extract_style_preferences(text, room_type=room_type, source=source, turn_index=turn_index))
        entries.extend(_extract_density_preferences(text, room_type=room_type, source=source, turn_index=turn_index))
        return entries

    if requirement.type == "preserve":
        entries.extend(_extract_preserve_preferences(text, room_type=room_type, source=source, turn_index=turn_index))
        return entries

    if requirement.type == "forbid":
        entries.extend(_extract_forbid_preferences(text, room_type=room_type, source=source, turn_index=turn_index))
        return entries

    # Hard requirements only contribute to stable functional/object preferences.
    if requirement.type == "hard":
        entries.extend(_extract_function_preferences(text, room_type=room_type, source=source, turn_index=turn_index))
        entries.extend(
            _extract_object_preferences(
                text,
                room_type=room_type,
                source=source,
                turn_index=turn_index,
                confidence=0.65,
            )
        )
    return entries


def _extract_style_preferences(text: str, *, room_type: str, source: str, turn_index: int) -> list[PreferenceEntry]:
    return _make_phrase_entries(
        text=text,
        category="style",
        phrase_map=_STYLE_PATTERNS,
        value="preferred",
        confidence=0.9,
        room_type=room_type,
        source=source,
        turn_index=turn_index,
    )


def _extract_density_preferences(text: str, *, room_type: str, source: str, turn_index: int) -> list[PreferenceEntry]:
    return _make_phrase_entries(
        text=text,
        category="density",
        phrase_map=_DENSITY_PATTERNS,
        value="preferred",
        confidence=0.85,
        room_type=room_type,
        source=source,
        turn_index=turn_index,
    )


def _extract_preserve_preferences(text: str, *, room_type: str, source: str, turn_index: int) -> list[PreferenceEntry]:
    lowered = text.lower()
    entries: list[PreferenceEntry] = []
    for phrase, (key, value) in _PRESERVE_PATTERNS.items():
        if phrase in lowered or phrase in text:
            entries.append(
                _build_entry(
                    category="preserve",
                    key=key,
                    value=value,
                    source=source,
                    confidence=0.95 if value == "high" else 0.85,
                    room_type=room_type,
                    evidence=text,
                    turn_index=turn_index,
                )
            )
    return _dedupe_entries(entries)


def _extract_edit_preferences(text: str, *, room_type: str, source: str, turn_index: int) -> list[PreferenceEntry]:
    return _make_phrase_entries(
        text=text,
        category="edit",
        phrase_map=_EDIT_PATTERNS,
        value="preferred",
        confidence=0.75,
        room_type=room_type,
        source=source,
        turn_index=turn_index,
    )


def _extract_function_preferences(text: str, *, room_type: str, source: str, turn_index: int) -> list[PreferenceEntry]:
    return _make_phrase_entries(
        text=text,
        category="function",
        phrase_map=_FUNCTION_PATTERNS,
        value="preferred",
        confidence=0.7,
        room_type=room_type,
        source=source,
        turn_index=turn_index,
    )


def _extract_object_preferences(
    text: str,
    *,
    room_type: str,
    source: str,
    turn_index: int,
    confidence: float = 0.7,
) -> list[PreferenceEntry]:
    return _make_phrase_entries(
        text=text,
        category="object",
        phrase_map=_OBJECT_PATTERNS,
        value="preferred",
        confidence=confidence,
        room_type=room_type,
        source=source,
        turn_index=turn_index,
    )


def _extract_forbid_preferences(text: str, *, room_type: str, source: str, turn_index: int) -> list[PreferenceEntry]:
    lowered = text.lower()
    if not any(hint in lowered or hint in text for hint in _NEGATION_HINTS):
        return []
    entries: list[PreferenceEntry] = []
    matched_keys: set[str] = set()
    for phrase, normalized_key in _FORBID_OBJECT_PATTERNS.items():
        if phrase in lowered or phrase in text:
            matched_keys.add(normalized_key)
            entries.append(
                _build_entry(
                    category="forbid",
                    key=normalized_key,
                    value="avoid",
                    source=source,
                    confidence=0.95,
                    room_type=room_type,
                    evidence=text,
                    turn_index=turn_index,
                )
            )
    if matched_keys:
        return _dedupe_entries(entries)
    inferred = infer_canonical_type(text)
    if inferred:
        entries.append(
            _build_entry(
                category="forbid",
                key=inferred,
                value="avoid",
                source=source,
                confidence=0.8,
                room_type=room_type,
                evidence=text,
                turn_index=turn_index,
            )
        )
    return _dedupe_entries(entries)


def _make_phrase_entries(
    *,
    text: str,
    category: str,
    phrase_map: dict[str, str],
    value: str,
    confidence: float,
    room_type: str,
    source: str,
    turn_index: int,
) -> list[PreferenceEntry]:
    lowered = text.lower()
    entries: list[PreferenceEntry] = []
    matched_keys: set[str] = set()
    for phrase, normalized_key in sorted(phrase_map.items(), key=lambda item: len(item[0]), reverse=True):
        if normalized_key in matched_keys:
            continue
        if phrase in lowered or phrase in text:
            matched_keys.add(normalized_key)
            entries.append(
                _build_entry(
                    category=category,
                    key=normalized_key,
                    value=value,
                    source=source,
                    confidence=confidence,
                    room_type=room_type,
                    evidence=text,
                    turn_index=turn_index,
                )
            )
    return entries


def _build_entry(
    *,
    category: str,
    key: str,
    value: str,
    source: str,
    confidence: float,
    room_type: str,
    evidence: str,
    turn_index: int,
) -> PreferenceEntry:
    identifier = _build_preference_id(category=category, key=key, value=value)
    room_types = [room_type] if room_type else []
    return PreferenceEntry(
        preference_id=identifier,
        category=category,
        key=key,
        value=value,
        source=source,
        confidence=confidence,
        first_seen_turn=turn_index,
        last_seen_turn=turn_index,
        mention_count=1,
        last_verified_at=turn_index,
        room_types=room_types,
        evidence=[evidence],
    )


def _build_preference_id(*, category: str, key: str, value: str) -> str:
    digest = hashlib.sha1(f"{category}|{key}|{value}".encode("utf-8")).hexdigest()[:10]
    return f"pref_{digest}"


def _merge_preference_entry(entries: list[PreferenceEntry], incoming: PreferenceEntry) -> None:
    for existing in entries:
        if (existing.category, existing.key, existing.value) != (
            incoming.category,
            incoming.key,
            incoming.value,
        ):
            continue
        existing.mention_count += incoming.mention_count
        existing.confidence = min(1.0, max(existing.confidence, incoming.confidence) + 0.03)
        existing.last_seen_turn = max(existing.last_seen_turn, incoming.last_seen_turn)
        existing.last_verified_at = max(existing.last_verified_at, incoming.last_verified_at)
        if incoming.source not in existing.source.split(", "):
            existing.source = f"{existing.source}, {incoming.source}"
        existing.room_types = sorted({*existing.room_types, *incoming.room_types})
        for evidence in incoming.evidence:
            if evidence not in existing.evidence and len(existing.evidence) < _MAX_EVIDENCE_ITEMS:
                existing.evidence.append(evidence)
        return
    entries.append(incoming)


def _dedupe_entries(entries: list[PreferenceEntry]) -> list[PreferenceEntry]:
    deduped: list[PreferenceEntry] = []
    for entry in entries:
        _merge_preference_entry(deduped, entry)
    return deduped
