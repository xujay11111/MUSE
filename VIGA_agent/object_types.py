from __future__ import annotations

import re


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
    "bedside table": "nightstand",
    "nightstand": "nightstand",
    "side table": "side_table",
    "coffee table": "coffee_table",
    "dining table": "dining_table",
    "wall mirror": "wall_mirror",
    "standing mirror": "standing_mirror",
    "accent chair": "accent_chair",
    "armchair": "accent_chair",
    "lounge chair": "lounge_chair",
    "office chair": "office_chair",
    "dining chair": "dining_chair",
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
    "desk lamp": "desk_lamp",
    "table lamp": "table_lamp",
    "bedside table": "nightstand",
    "nightstand": "nightstand",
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
}


def normalize_object_type_source(label: str) -> str:
    normalized = re.sub(r"\s+", " ", str(label or "").strip().lower()).rstrip(".")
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
    for phrase, canonical_type in _CANONICAL_TYPE_PHRASE_MAP.items():
        if phrase in normalized:
            return canonical_type
    tokens = [
        token
        for token in re.findall(r"[a-z0-9]+", normalized)
        if token not in {"a", "an", "the", "left", "right", "side", "of"}
        and token not in _CANONICAL_TYPE_BLACKLIST
    ]
    if not tokens:
        return ""
    token = tokens[-1]
    if token.endswith("s") and len(token) > 3:
        token = token[:-1]
    return token


def _normalize_symbol(text: str) -> str:
    return re.sub(r"\s+", "_", str(text or "").strip().lower()).strip("_")
