"""Standalone object-type inference and case-aware label matching.

Zero imports from ``VIGA_agent/``. Matches candidate instances across exact
aliases, semantic descriptions, and canonical categories without premature
early-return pruning.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence

from .geometry import (
    SceneObjectView,
    build_footprint,
    extract_yaw,
    normalize_vector,
    object_has_geometry,
    rotation_matrix_from_rot,
)
from .schema import YConvention, iter_scene_objects, normalize_scene

_TYPE_SOURCE_SPLITTERS = (
    " framed like ",
    " with ",
    " in ",
    " for ",
    " holding ",
    " containing ",
    " filled with ",
)

_SEMANTIC_TYPE_PHRASE_MAP = {
    "media console": "media_console",
    "tv stand": "tv_stand",
    "console table": "console_table",
    "writing desk": "writing_desk",
    "desk lamp": "desk_lamp",
    "table lamp": "table_lamp",
    "floor lamp": "floor_lamp",
    "wall lamp": "wall_lamp",
    "bedside table": "nightstand",
    "nightstand": "nightstand",
    "side table": "side_table",
    "end table": "side_table",
    "coffee table": "coffee_table",
    "dining table": "dining_table",
    "wall mirror": "wall_mirror",
    "standing mirror": "standing_mirror",
    "accent chair": "accent_chair",
    "armchair": "accent_chair",
    "reading chair": "accent_chair",
    "lounge chair": "lounge_chair",
    "office chair": "office_chair",
    "desk chair": "office_chair",
    "dining chair": "dining_chair",
    "side chair": "dining_chair",
    "charging pad": "charging_pad",
    "streaming device": "streaming_device",
    "shoe rack": "shoe_rack",
    "storage bench": "storage_bench",
    "wardrobe cabinet": "wardrobe_cabinet",
    "bar cart": "bar_cart",
    "storage cabinet": "storage_cabinet",
}

_CANONICAL_TYPE_PHRASE_MAP = {
    "media console": "console",
    "writing desk": "desk",
    "desk lamp": "lamp",
    "table lamp": "lamp",
    "floor lamp": "lamp",
    "wall lamp": "lamp",
    "bedside table": "nightstand",
    "nightstand": "nightstand",
    "tv stand": "tv_stand",
    "television stand": "tv_stand",
    "accent chair": "chair",
    "armchair": "chair",
    "reading chair": "chair",
    "lounge chair": "chair",
    "office chair": "chair",
    "desk chair": "chair",
    "dining chair": "chair",
    "side chair": "chair",
    "coffee table": "table",
    "dining table": "table",
    "side table": "table",
    "end table": "table",
    "console table": "table",
    "wall mirror": "mirror",
    "standing mirror": "mirror",
    "bar cart": "cart",
    "serving tray": "tray",
    "charging pad": "charging_pad",
    "streaming device": "streaming_device",
    "shoe rack": "rack",
    "storage bench": "bench",
    "wardrobe cabinet": "wardrobe",
}

_CANONICAL_TYPE_BLACKLIST = {
    "black",
    "cylindrical",
    "drawer",
    "drawers",
    "fabric",
    "gray",
    "grey",
    "handle",
    "handles",
    "lacquer",
    "leg",
    "legs",
    "light",
    "matte",
    "metal",
    "oak",
    "shade",
    "shades",
    "single",
    "slim",
    "white",
    "wood",
    "wooden",
}

_STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "on",
    "room",
    "to",
    "in",
    "left",
    "right",
}

_TOKEN_ALIASES = {
    "bookshelves": "bookshelf",
    "shelves": "shelf",
    "chairs": "chair",
    "tables": "table",
    "desks": "desk",
    "lamps": "lamp",
    "sofas": "sofa",
    "couches": "couch",
    "benches": "bench",
    "nightstands": "nightstand",
    "cabinets": "cabinet",
    "plants": "plant",
    "vases": "vase",
    "baskets": "basket",
    "mirrors": "mirror",
    "rugs": "rug",
    "carpets": "carpet",
    "beds": "bed",
    "stools": "stool",
    "drawers": "drawer",
    "wardrobes": "wardrobe",
    "dressers": "dresser",
    "armchairs": "armchair",
    "televisions": "tv",
    "television": "tv",
}

_REFERENCE_CLAUSE_PATTERNS = (
    r"\s+on\s+(?:the\s+)?left\s+side\s+of\s+.+$",
    r"\s+on\s+(?:the\s+)?right\s+side\s+of\s+.+$",
    r"\s+to\s+the\s+left\s+of\s+.+$",
    r"\s+to\s+the\s+right\s+of\s+.+$",
    r"\s+left\s+of\s+.+$",
    r"\s+right\s+of\s+.+$",
    r"\s+in\s+front\s+of\s+.+$",
    r"\s+behind\s+.+$",
    r"\s+near\s+.+$",
    r"\s+next\s+to\s+.+$",
    r"\s+beside\s+.+$",
    r"\s+against\s+(?:the\s+)?wall.*$",
)


def _normalize_label(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _normalize_symbol(text: str) -> str:
    return re.sub(r"\s+", "_", str(text or "").strip().lower()).strip("_")


def strip_reference_clauses(text: str) -> str:
    normalized = _normalize_label(text)
    for pattern in _REFERENCE_CLAUSE_PATTERNS:
        normalized = re.sub(pattern, "", normalized)
    return normalized.strip()


def normalize_object_type_source(label: str) -> str:
    normalized = _normalize_label(label).rstrip(".")
    for splitter in _TYPE_SOURCE_SPLITTERS:
        if splitter in normalized:
            normalized = normalized.split(splitter, 1)[0].strip()
    return normalized


def infer_semantic_type(label: str, *, canonical_hint: str = "") -> str:
    normalized = normalize_object_type_source(label)
    if canonical_hint:
        normalized_hint = _normalize_symbol(canonical_hint)
        if normalized_hint in _SEMANTIC_TYPE_PHRASE_MAP.values():
            return normalized_hint
    for phrase, semantic_type in sorted(
        _SEMANTIC_TYPE_PHRASE_MAP.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        if phrase in normalized:
            return semantic_type
    return ""


def infer_canonical_type(label: str) -> str:
    normalized = normalize_object_type_source(label)
    for phrase, canonical_type in sorted(
        _CANONICAL_TYPE_PHRASE_MAP.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        if phrase in normalized:
            return canonical_type
    tokens = [
        _TOKEN_ALIASES.get(token, token)
        for token in re.findall(r"[a-z0-9]+", normalized)
        if token not in {"a", "an", "the", "left", "right", "side", "of"}
        and token not in _CANONICAL_TYPE_BLACKLIST
    ]
    if not tokens:
        return ""
    token = tokens[-1]
    if token.endswith("s") and len(token) > 3 and token not in {"glass", "grass"}:
        token = _TOKEN_ALIASES.get(token, token[:-1])
    return token


def normalize_tokens(text: str) -> frozenset[str]:
    cleaned = strip_reference_clauses(text)
    tokens: set[str] = set()
    for token in re.findall(r"[a-z0-9]+", cleaned.lower()):
        normalized = _TOKEN_ALIASES.get(token, token)
        if normalized.endswith("s") and len(normalized) > 3 and normalized not in {"glass", "grass"}:
            normalized = _TOKEN_ALIASES.get(normalized, normalized[:-1])
        if normalized in _STOPWORDS:
            continue
        tokens.add(normalized)
    return frozenset(tokens)


def last_non_stopword_token(text: str) -> str:
    cleaned = strip_reference_clauses(text)
    candidates = [
        _TOKEN_ALIASES.get(token, token)
        for token in re.findall(r"[a-z0-9]+", cleaned.lower())
        if token not in _STOPWORDS
    ]
    if not candidates:
        return ""
    token = candidates[-1]
    if token.endswith("s") and len(token) > 3 and token not in {"glass", "grass"}:
        token = _TOKEN_ALIASES.get(token, token[:-1])
    return token


def match_objects_strict(label: str, objects: Sequence[SceneObjectView]) -> list[SceneObjectView]:
    label_tokens = normalize_tokens(label)
    if not label_tokens:
        return []
    head_token = last_non_stopword_token(label)
    scored: list[tuple[float, SceneObjectView]] = []
    for item in objects:
        if head_token and head_token not in item.tokens:
            continue
        overlap = label_tokens & item.tokens
        if not overlap:
            continue
        score = len(overlap) / max(len(label_tokens), 1)
        if score > 0.5:
            scored.append((score, item))
    scored.sort(key=lambda pair: (-pair[0], pair[1].uid))
    return [item for _score, item in scored]


def collect_scene_object_views(
    scene: dict[str, Any],
    *,
    y_convention: YConvention = "bottom",
    already_normalized: bool = False,
) -> list[SceneObjectView]:
    """Convert raw or normalized scene JSON into ``SceneObjectView`` instances."""
    prepared = scene if already_normalized else normalize_scene(scene, y_convention=y_convention)
    views: list[SceneObjectView] = []
    for obj in iter_scene_objects(prepared, include_room_shell=False):
        uid = str(obj.get("uid") or obj.get("id") or "").strip()
        desc = str(
            obj.get("desc")
            or obj.get("object_description")
            or obj.get("category")
            or obj.get("name")
            or obj.get("label")
            or ""
        ).strip()
        category = str(obj.get("category") or "").strip()
        if not uid or not desc:
            continue

        has_geom = object_has_geometry(obj)
        pos = normalize_vector(obj.get("pos"), length=3)
        size = [abs(v) for v in normalize_vector(obj.get("size"), length=3)]
        raw_rot = obj.get("rot")
        yaw = extract_yaw(raw_rot)
        rot_matrix = rotation_matrix_from_rot(raw_rot)
        footprint = build_footprint(pos[0], pos[2], size[0], size[2], yaw)
        xs = [pt[0] for pt in footprint]
        zs = [pt[1] for pt in footprint]

        semantic_type = infer_semantic_type(desc)
        if not semantic_type and category:
            semantic_type = infer_semantic_type(category)
        canonical_type = infer_canonical_type(desc)
        if not canonical_type and category:
            canonical_type = infer_canonical_type(category)

        token_source = desc if not category else f"{desc} {category}"
        raw_rot_list = (
            [float(v) for v in raw_rot]
            if isinstance(raw_rot, (list, tuple))
            and all(isinstance(v, (int, float)) for v in raw_rot)
            else []
        )

        views.append(
            SceneObjectView(
                uid=uid,
                desc=desc,
                category=category,
                semantic_type=semantic_type,
                canonical_type=canonical_type,
                center_x=float(pos[0]),
                center_y=float(pos[1] + size[1] * 0.5),
                center_z=float(pos[2]),
                size_x=float(size[0]),
                size_y=float(size[1]),
                size_z=float(size[2]),
                bottom_y=float(pos[1]),
                top_y=float(pos[1] + size[1]),
                yaw=yaw,
                rot_matrix=rot_matrix,
                raw_rot=raw_rot_list,
                footprint=footprint,
                aabb_min_x=min(xs),
                aabb_max_x=max(xs),
                aabb_min_z=min(zs),
                aabb_max_z=max(zs),
                tokens=normalize_tokens(token_source),
                has_geometry=has_geom,
            )
        )
    return views


@dataclass(frozen=True, slots=True)
class TaxonomyEntry:
    label: str
    semantic_type: str
    canonical_type: str
    aliases: tuple[str, ...]


@lru_cache(maxsize=1)
def load_taxonomy() -> dict[str, TaxonomyEntry]:
    path = Path(__file__).resolve().parent / "data" / "taxonomy.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries: dict[str, TaxonomyEntry] = {}
    for label, raw_entry in payload.get("entries", {}).items():
        normalized_label = _normalize_label(label)
        aliases = tuple(
            sorted(
                {
                    normalized_label,
                    *(
                        _normalize_label(alias)
                        for alias in raw_entry.get("aliases", [])
                        if _normalize_label(alias)
                    ),
                }
            )
        )
        entries[normalized_label] = TaxonomyEntry(
            label=normalized_label,
            semantic_type=_normalize_label(raw_entry.get("semantic_type", "")).replace(" ", "_"),
            canonical_type=_normalize_label(raw_entry.get("canonical_type", "")),
            aliases=aliases,
        )
    return entries


def strip_incremental_prefix(label: str) -> str:
    parts = str(label or "").strip().split(maxsplit=1)
    if len(parts) == 2 and parts[0].lower() in {"extra", "additional"}:
        return parts[1].strip()
    return str(label or "").strip()


LabelMatcherFn = Callable[[str, Sequence[SceneObjectView]], list[SceneObjectView]]


def build_case_label_matcher(case_spec: dict[str, Any]) -> LabelMatcherFn:
    labels: list[str] = []
    for check in case_spec.get("goal_checks", []):
        if not isinstance(check, dict):
            continue
        for key in (
            "keyword",
            "subject_keyword",
            "object_keyword",
            "support_keyword",
            "reference_keyword",
        ):
            value = check.get(key)
            if isinstance(value, str) and value.strip():
                labels.append(strip_incremental_prefix(value))
        for value in check.get("member_keywords", []):
            if isinstance(value, str) and value.strip():
                labels.append(value)
    for check in case_spec.get("preserve_checks", []):
        if not isinstance(check, dict):
            continue
        for key in ("keyword", "desc"):
            value = check.get(key)
            if isinstance(value, str) and value.strip():
                labels.append(value)
    matcher = CaseAwareLabelMatcher(labels=labels)
    return matcher.match


class CaseAwareLabelMatcher:
    """Per-instance semantic/canonical label matcher without early-return hiding.

    Every candidate object is evaluated independently so an exact-alias object
    (e.g. ``"chair"``) NEVER suppresses additional valid instances with richer
    descriptions (e.g. ``"wooden dining chair"``) in the same scene.
    """

    def __init__(self, *, labels: Sequence[str] = ()):
        self.taxonomy = load_taxonomy()
        self.case_specific_semantics_by_canonical: dict[str, set[str]] = defaultdict(set)
        for label in labels:
            entry = self._entry_for_label(label)
            if entry.semantic_type and entry.canonical_type:
                self.case_specific_semantics_by_canonical[entry.canonical_type].add(entry.semantic_type)

    def match(self, label: str, objects: Sequence[SceneObjectView]) -> list[SceneObjectView]:
        normalized_label = _normalize_label(label)
        if not normalized_label or not objects:
            return []

        entry = self._entry_for_label(normalized_label)
        label_tokens = normalize_tokens(normalized_label)
        head_token = last_non_stopword_token(normalized_label)

        # Collect per-instance matches with rank (lower rank = higher specificity).
        ranked: dict[str, tuple[int, SceneObjectView]] = {}

        def record(obj: SceneObjectView, rank: int) -> None:
            existing = ranked.get(obj.uid)
            if existing is None or rank < existing[0]:
                ranked[obj.uid] = (rank, obj)

        # Tier 0: Exact alias match (never early-returns!).
        for obj in objects:
            if _normalize_label(obj.desc) in entry.aliases:
                record(obj, 0)

        # Case 1: Label carries a specific semantic type (e.g., "dining chair", "coffee table").
        if entry.semantic_type:
            for obj in objects:
                if self._object_semantic_type(obj) == entry.semantic_type:
                    record(obj, 1)
                elif label_tokens and label_tokens <= obj.tokens:
                    record(obj, 2)
            return self._sorted_results(ranked)

        # Case 2: Generic / non-semantic-type label.
        # Tier 1: Full token-subset match with matching head noun (e.g. "woven storage basket"
        # for "storage basket", or "wooden dining chair" for "chair").
        excluded_semantics = set(
            self.case_specific_semantics_by_canonical.get(entry.canonical_type, set())
        ) if entry.canonical_type else set()

        for obj in objects:
            if label_tokens and label_tokens <= obj.tokens and (not head_token or head_token in obj.tokens):
                # Prevent head-noun modifier false positives such as "desk" matching "desk lamp"
                # or "table" matching "table lamp" when canonical types disagree.
                obj_canonical = self._object_canonical_type(obj)
                if entry.canonical_type and obj_canonical and obj_canonical != entry.canonical_type:
                    continue
                # If label is a generic single-token canonical class (like "chair") and
                # this case explicitly separates another semantic subtype (like "accent_chair"),
                # defer to the exclusion filter below.
                if len(label_tokens) <= 1 and excluded_semantics and self._object_semantic_type(obj) in excluded_semantics:
                    continue
                record(obj, 1)

        # Tier 2: Canonical-type match.
        # - For single-token generic labels (e.g. "chair", "table", "lamp"), ALWAYS merge
        #   canonical matches (so "chair" matches both "chair" and "armchair" / "wooden dining chair").
        # - For multi-token compound labels (e.g. "storage basket"), use canonical match as a
        #   fallback only if exact alias / full token-subset found nothing.
        if entry.canonical_type and (len(label_tokens) <= 1 or not ranked):
            canonical_candidates = [
                obj for obj in objects if self._object_canonical_type(obj) == entry.canonical_type
            ]
            if canonical_candidates:
                if excluded_semantics:
                    non_excluded = [
                        obj
                        for obj in canonical_candidates
                        if self._object_semantic_type(obj) not in excluded_semantics
                    ]
                    if non_excluded or ranked:
                        canonical_candidates = non_excluded
                for obj in canonical_candidates:
                    record(obj, 2)

        # Tier 3: Strict partial token-overlap fallback when nothing matched yet.
        if not ranked:
            for obj in match_objects_strict(normalized_label, objects):
                record(obj, 3)

        return self._sorted_results(ranked)

    @staticmethod
    def _sorted_results(ranked: dict[str, tuple[int, SceneObjectView]]) -> list[SceneObjectView]:
        return [
            obj
            for _rank, obj in sorted(ranked.values(), key=lambda pair: (pair[0], pair[1].uid))
        ]

    def _entry_for_label(self, label: str) -> TaxonomyEntry:
        normalized_label = _normalize_label(label)
        taxonomy_entry = self.taxonomy.get(normalized_label)
        semantic_type = ""
        canonical_type = ""
        aliases = {normalized_label}
        if taxonomy_entry is not None:
            semantic_type = taxonomy_entry.semantic_type
            canonical_type = taxonomy_entry.canonical_type
            aliases.update(taxonomy_entry.aliases)
        if not canonical_type:
            canonical_type = infer_canonical_type(normalized_label)
        if not semantic_type:
            semantic_type = infer_semantic_type(normalized_label, canonical_hint=canonical_type)
        return TaxonomyEntry(
            label=normalized_label,
            semantic_type=semantic_type,
            canonical_type=canonical_type,
            aliases=tuple(sorted(aliases)),
        )

    def _object_semantic_type(self, obj: SceneObjectView) -> str:
        desc = _normalize_label(obj.desc)
        taxonomy_entry = self.taxonomy.get(desc)
        if taxonomy_entry is not None and taxonomy_entry.semantic_type:
            return taxonomy_entry.semantic_type
        return str(obj.semantic_type or "")

    def _object_canonical_type(self, obj: SceneObjectView) -> str:
        desc = _normalize_label(obj.desc)
        taxonomy_entry = self.taxonomy.get(desc)
        if taxonomy_entry is not None and taxonomy_entry.canonical_type:
            return taxonomy_entry.canonical_type
        return str(obj.canonical_type or "")
