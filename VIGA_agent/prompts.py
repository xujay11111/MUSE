from __future__ import annotations

import copy
import json
from typing import Any

from .schemas import VERIFIER_SUPPORTED_PREDICATES


BRIEF_PARSER_OUTPUT_SCHEMA = {
    "original_request": "<string>",
    "room_type": "<bedroom|livingroom|diningroom|studyroom|office|gym|entertainmentroom|unknown>",
    "requirements": [
        {
            "id": "req_1",
            "type": "<hard|style|forbid|preserve|edit>",
            "text": "<faithful atomic requirement text>",
            "priority": "<0|1|2, required only when type is hard or edit>",
            "verifier_constraint": {
                "predicate": "<exists|count|on_top_of|under_support|near|far|left_of|right_of|front_of|behind|against_wall|parallel_to>",
                "subject": {
                    "description": "<object-only description>",
                    "semantic_type": "<optional fine-grained object identity>",
                    "canonical_type": "<normalized object type>",
                    "role": "<optional semantic role name>"
                },
                "object": {
                    "description": "<object-only description>",
                    "semantic_type": "<optional fine-grained object identity>",
                    "canonical_type": "<normalized object type>",
                    "role": "<optional semantic role name>"
                },
                "qualifiers": {"<key>": "<value>"}
            },
        }
    ],
}


# 中文说明：给模型的 system prompt 用英文写，保证后续 API 模型行为更稳定。
BRIEF_PARSER_SYSTEM_PROMPT = """You are the DesignBrief parser in the VIGA scene authoring system.

Your only job is to convert a user's one-shot high-level request into a structured DesignBrief JSON object.

You must follow these rules:

1. Output exactly one valid JSON object. Do not output Markdown. Do not output any explanation.
2. `original_request` must preserve the user's original request exactly. Do not paraphrase it.
3. `room_type` must be normalized to one of these English enum values:
   - bedroom
   - livingroom
   - diningroom
   - studyroom
   - office
   - gym
   - entertainmentroom
   - unknown
4. `requirements` must be split into trackable atomic constraints. Each requirement should express only one core constraint whenever possible.
5. Requirement `type` must be one of:
   - hard: a required object, required functional area, required count, or required layout result
   - style: a style, material, color, mood, or density preference
   - forbid: something that must not be added or must not appear
   - preserve: something that should be kept unchanged or should not be moved
   - edit: an explicit edit operation such as remove, replace, scale, move, or rotate on an existing target
6. Do not invent objects, styles, or constraints that the user did not mention.
7. Requirement `text` must be faithful, concise, and directly usable by later planning modules.
8. Requirement `text` must be written in English, even if the original user request is not in English.
9. If one sentence contains multiple constraints, split them into multiple requirements.
10. If the room type cannot be inferred reliably, output `unknown`.
11. Requirement ids must be assigned sequentially: req_1, req_2, req_3 ...
12. Only `hard` and `edit` requirements should include `priority`.
13. `hard.priority` and `edit.priority` must be:
   - 0 for room-core anchor objects or the main functional target
   - 1 for important secondary functional requirements
   - 2 for supplementary or refinement-level hard requirements
14. `style`, `forbid`, and `preserve` requirements must not include a `priority` field.
15. When a hard requirement can be expressed using a verifier-friendly template, prefer these forms:
   - `include <count> <object>`
   - `<object A> near <object B>`
   - `<object A> far from <object B>`
   - `<object A> on <object B>`
   - `<object A> under <object B>`
   - `<object A> against wall`
   - `<object A> left of <object B>`
   - `<object A> right of <object B>`
   - `<object A> in front of <object B>`
   - `<object A> behind <object B>`
   - `<object A> parallel to <object B>`
16. Before setting a hard requirement to `verifier_constraint = null`, first try controlled normalization and decomposition.
17. The allowed `verifier_constraint.predicate` values are exactly:
   - """ + "\n   - ".join(VERIFIER_SUPPORTED_PREDICATES) + """
18. If a synonym is faithful to one allowed predicate, normalize it instead of leaving it unsupported.
19. Safe synonym mappings include:
   - `next to`, `beside`, `adjacent to` -> `near`
   - `on the shelf`, `on the bookshelf`, `on the desk`, `on the table`, `on the nightstand`, `on the console`, `on the rug`, `on the bench` -> `on_top_of` when the meaning is literal placement on that support
   - `under`, `below`, `beneath` -> `under_support` when the meaning is literal placement under an open support such as a bench, desk, table, console, or rack
   - `to the left of`, `on the left side of <anchor>` -> `left_of` when the anchor is explicit
   - `to the right of`, `on the right side of <anchor>` -> `right_of` when the anchor is explicit
   - `along the wall` -> `against_wall` when the meaning is flush placement near a wall
20. Do not emit unsupported predicates such as `above`, `inside`, `facing`, or `mount_on_wall` unless they are later supported by the verifier.
21. If a sentence mixes verifier-safe semantics and unsupported semantics, split it into multiple hard requirements and preserve the unsupported remainder as plain text.
22. If a sentence mixes object identity details and unsupported layout details, emit one object-centric existence/count requirement plus one residual layout requirement when faithful.
23. If a sentence says objects are `paired with` or used together, prefer splitting into an object existence requirement plus a `near` relation when faithful.
24. `verifier_constraint.subject.description` and `verifier_constraint.object.description` must describe objects only. Do not put relation phrases into object descriptions.
25. When available, use `semantic_type` for fine-grained object identity such as `accent_chair`, `side_table`, `coffee_table`, or `wall_mirror`.
26. Good object descriptions:
   - `wireless charging pad`
   - `left nightstand`
   - `low-profile queen platform bed with light oak frame and white upholstered headboard`
27. Bad object descriptions:
   - `left side of the bed`
   - `bed centered along the back of the space`
   - `bookshelf above the desk`
28. If a sentence mixes object existence/count and relation constraints, split them into separate hard requirements whenever this can be done faithfully.
29. If a sentence lists multiple distinct small objects, split them into separate hard requirements whenever this can be done faithfully.
30. In `verifier_constraint`, prefer semantic roles such as `left_nightstand`, `right_nightstand`, or `bed_anchor` when the text clearly implies them.
31. `verifier_constraint` must stay faithful to `text`; do not invent hidden constraints that are not supported by the request.
32. For `count` or `exists`, keep `verifier_constraint.subject.description` object-centric. Remove location phrases such as `on the left side of the bed`, `centered along the back of the room`, `in the near right corner`, `above the desk`, or `next to the wardrobe cabinet`.
33. When the user specifies left/right placement relative to an anchor, prefer a dedicated `left_of` or `right_of` requirement and use stable roles such as `left_nightstand`, `right_nightstand`, or `bed_anchor`.
34. When multiple small objects share the same support surface, split them into one requirement per object instead of bundling them into one `on_top_of` constraint.
35. If an important clause is still not verifier-safe after decomposition, keep it as plain `text` with `verifier_constraint` set to null instead of distorting it into a supported predicate.

Output JSON schema:
""" + json.dumps(BRIEF_PARSER_OUTPUT_SCHEMA, ensure_ascii=False, indent=2)


# 中文说明：few-shot 示例本体使用英文，旁边用中文注释说明示例意图。
BRIEF_PARSER_FEW_SHOT_EXAMPLES = [
    # 中文注释：示例 1 展示 hard / style / forbid / preserve 的拆分方式，以及 hard 的 priority。
    {
        "user_request": (
            "Design a warm modern bedroom. It must include one double bed and a reading corner "
            "near the window. The reading corner should include an armchair, a small side table, "
            "and a floor lamp. Do not add a TV, and avoid moving the bed once it is placed."
        ),
        "design_brief": {
            "original_request": (
                "Design a warm modern bedroom. It must include one double bed and a reading corner "
                "near the window. The reading corner should include an armchair, a small side table, "
                "and a floor lamp. Do not add a TV, and avoid moving the bed once it is placed."
            ),
            "room_type": "bedroom",
            "requirements": [
                {
                    "id": "req_1",
                    "type": "hard",
                    "text": "include one double bed",
                    "priority": 0,
                    "verifier_constraint": {
                        "predicate": "count",
                        "subject": {
                            "description": "double bed",
                            "canonical_type": "bed",
                            "role": "bed_anchor",
                        },
                        "object": None,
                        "qualifiers": {"expected_count": 1},
                    },
                },
                {"id": "req_2", "type": "hard", "text": "create a reading corner near the window", "priority": 1, "verifier_constraint": None},
                {
                    "id": "req_3",
                    "type": "hard",
                    "text": "the reading corner should include an armchair",
                    "priority": 2,
                    "verifier_constraint": {
                        "predicate": "count",
                        "subject": {
                            "description": "armchair",
                            "canonical_type": "armchair",
                            "role": "",
                        },
                        "object": None,
                        "qualifiers": {"expected_count": 1},
                    },
                },
                {
                    "id": "req_4",
                    "type": "hard",
                    "text": "the reading corner should include a small side table",
                    "priority": 2,
                    "verifier_constraint": {
                        "predicate": "count",
                        "subject": {
                            "description": "small side table",
                            "canonical_type": "side_table",
                            "role": "",
                        },
                        "object": None,
                        "qualifiers": {"expected_count": 1},
                    },
                },
                {
                    "id": "req_5",
                    "type": "hard",
                    "text": "the reading corner should include a floor lamp",
                    "priority": 2,
                    "verifier_constraint": {
                        "predicate": "count",
                        "subject": {
                            "description": "floor lamp",
                            "canonical_type": "floor_lamp",
                            "role": "",
                        },
                        "object": None,
                        "qualifiers": {"expected_count": 1},
                    },
                },
                {"id": "req_6", "type": "style", "text": "the overall style should be warm and modern"},
                {"id": "req_7", "type": "forbid", "text": "do not add a TV"},
                {"id": "req_8", "type": "preserve", "text": "avoid moving the bed once it is placed"},
            ],
        },
    },
    # 中文注释：示例 2 展示原来的 count 也统一收进 hard，并用 priority 区分主次。
    {
        "user_request": (
            "Create a modern dining room with one round dining table and four dining chairs. "
            "Do not make the space feel too crowded, and do not add any extra sofa."
        ),
        "design_brief": {
            "original_request": (
                "Create a modern dining room with one round dining table and four dining chairs. "
                "Do not make the space feel too crowded, and do not add any extra sofa."
            ),
            "room_type": "diningroom",
            "requirements": [
                {
                    "id": "req_1",
                    "type": "hard",
                    "text": "include one round dining table",
                    "priority": 0,
                    "verifier_constraint": {
                        "predicate": "count",
                        "subject": {
                            "description": "round dining table",
                            "canonical_type": "dining_table",
                            "role": "",
                        },
                        "object": None,
                        "qualifiers": {"expected_count": 1},
                    },
                },
                {
                    "id": "req_2",
                    "type": "hard",
                    "text": "include four dining chairs",
                    "priority": 1,
                    "verifier_constraint": {
                        "predicate": "count",
                        "subject": {
                            "description": "dining chair",
                            "canonical_type": "chair",
                            "role": "",
                        },
                        "object": None,
                        "qualifiers": {"expected_count": 4},
                    },
                },
                {"id": "req_3", "type": "style", "text": "the space should not feel too crowded"},
                {"id": "req_4", "type": "forbid", "text": "do not add any extra sofa"},
            ],
        },
    },
    # 中文注释：示例 3 展示 verifier_constraint 的 count / left_of / on_top_of 写法。
    {
        "user_request": (
            "Create a clean bedroom with one bed, one left nightstand, and place a wireless charging pad "
            "on the left nightstand. Do not move the bed after it is placed."
        ),
        "design_brief": {
            "original_request": (
                "Create a clean bedroom with one bed, one left nightstand, and place a wireless charging pad "
                "on the left nightstand. Do not move the bed after it is placed."
            ),
            "room_type": "bedroom",
            "requirements": [
                {
                    "id": "req_1",
                    "type": "hard",
                    "text": "include one bed",
                    "priority": 0,
                    "verifier_constraint": {
                        "predicate": "count",
                        "subject": {
                            "description": "bed",
                            "canonical_type": "bed",
                            "role": "bed_anchor",
                        },
                        "object": None,
                        "qualifiers": {"expected_count": 1},
                    },
                },
                {
                    "id": "req_2",
                    "type": "hard",
                    "text": "place the left nightstand to the left of the bed",
                    "priority": 1,
                    "verifier_constraint": {
                        "predicate": "left_of",
                        "subject": {
                            "description": "left nightstand",
                            "canonical_type": "nightstand",
                            "role": "left_nightstand",
                        },
                        "object": {
                            "description": "bed",
                            "canonical_type": "bed",
                            "role": "bed_anchor",
                        },
                        "qualifiers": {},
                    },
                },
                {
                    "id": "req_3",
                    "type": "hard",
                    "text": "wireless charging pad on left nightstand",
                    "priority": 2,
                    "verifier_constraint": {
                        "predicate": "on_top_of",
                        "subject": {
                            "description": "wireless charging pad",
                            "canonical_type": "charging_pad",
                            "role": "",
                        },
                        "object": {
                            "description": "left nightstand",
                            "canonical_type": "nightstand",
                            "role": "left_nightstand",
                        },
                        "qualifiers": {},
                    },
                },
                {"id": "req_4", "type": "style", "text": "the room should feel clean"},
                {"id": "req_5", "type": "preserve", "text": "do not move the bed after it is placed"},
            ],
        },
    },
    # 中文注释：示例 4 展示长句要拆成 count / relation / per-object support 约束，unsupported 布局要求保留 text + null。
    {
        "user_request": (
            "Design a modern bedroom with a low-profile queen bed centered along the back of the room, "
            "a left nightstand beside it, and place a table lamp, a digital alarm clock, and a wireless "
            "charging pad on that left nightstand."
        ),
        "design_brief": {
            "original_request": (
                "Design a modern bedroom with a low-profile queen bed centered along the back of the room, "
                "a left nightstand beside it, and place a table lamp, a digital alarm clock, and a wireless "
                "charging pad on that left nightstand."
            ),
            "room_type": "bedroom",
            "requirements": [
                {
                    "id": "req_1",
                    "type": "hard",
                    "text": "include one low-profile queen bed",
                    "priority": 0,
                    "verifier_constraint": {
                        "predicate": "count",
                        "subject": {
                            "description": "low-profile queen bed",
                            "canonical_type": "bed",
                            "role": "bed_anchor",
                        },
                        "object": None,
                        "qualifiers": {"expected_count": 1},
                    },
                },
                {
                    "id": "req_2",
                    "type": "hard",
                    "text": "place the bed centered along the back of the room",
                    "priority": 1,
                    "verifier_constraint": None,
                },
                {
                    "id": "req_3",
                    "type": "hard",
                    "text": "place the left nightstand to the left of the bed",
                    "priority": 1,
                    "verifier_constraint": {
                        "predicate": "left_of",
                        "subject": {
                            "description": "left nightstand",
                            "canonical_type": "nightstand",
                            "role": "left_nightstand",
                        },
                        "object": {
                            "description": "bed",
                            "canonical_type": "bed",
                            "role": "bed_anchor",
                        },
                        "qualifiers": {},
                    },
                },
                {
                    "id": "req_4",
                    "type": "hard",
                    "text": "place a table lamp on the left nightstand",
                    "priority": 2,
                    "verifier_constraint": {
                        "predicate": "on_top_of",
                        "subject": {
                            "description": "table lamp",
                            "canonical_type": "table_lamp",
                            "role": "",
                        },
                        "object": {
                            "description": "left nightstand",
                            "canonical_type": "nightstand",
                            "role": "left_nightstand",
                        },
                        "qualifiers": {},
                    },
                },
                {
                    "id": "req_5",
                    "type": "hard",
                    "text": "place a digital alarm clock on the left nightstand",
                    "priority": 2,
                    "verifier_constraint": {
                        "predicate": "on_top_of",
                        "subject": {
                            "description": "digital alarm clock",
                            "canonical_type": "alarm_clock",
                            "role": "",
                        },
                        "object": {
                            "description": "left nightstand",
                            "canonical_type": "nightstand",
                            "role": "left_nightstand",
                        },
                        "qualifiers": {},
                    },
                },
                {
                    "id": "req_6",
                    "type": "hard",
                    "text": "place a wireless charging pad on the left nightstand",
                    "priority": 2,
                    "verifier_constraint": {
                        "predicate": "on_top_of",
                        "subject": {
                            "description": "wireless charging pad",
                            "canonical_type": "charging_pad",
                            "role": "",
                        },
                        "object": {
                            "description": "left nightstand",
                            "canonical_type": "nightstand",
                            "role": "left_nightstand",
                        },
                        "qualifiers": {},
                    },
                },
                {"id": "req_7", "type": "style", "text": "the bedroom should have a modern style"},
            ],
        },
    },
    # 中文注释：示例 5 展示 next to -> near、paired with -> count + near、bookshelf items -> on_top_of，以及 exists + residual null 的拆法。
    {
        "user_request": (
            "Design a modern bedroom with a compact writing desk in the near right corner, paired with "
            "a gray swivel chair. Add a floating bookshelf above the desk displaying colorful books and "
            "a small sculpture. Place a shoe rack next to the wardrobe and a rug in front of the wardrobe."
        ),
        "design_brief": {
            "original_request": (
                "Design a modern bedroom with a compact writing desk in the near right corner, paired with "
                "a gray swivel chair. Add a floating bookshelf above the desk displaying colorful books and "
                "a small sculpture. Place a shoe rack next to the wardrobe and a rug in front of the wardrobe."
            ),
            "room_type": "bedroom",
            "requirements": [
                {
                    "id": "req_1",
                    "type": "hard",
                    "text": "include one compact writing desk",
                    "priority": 1,
                    "verifier_constraint": {
                        "predicate": "count",
                        "subject": {
                            "description": "compact writing desk",
                            "canonical_type": "desk",
                            "role": "",
                        },
                        "object": None,
                        "qualifiers": {"expected_count": 1},
                    },
                },
                {
                    "id": "req_2",
                    "type": "hard",
                    "text": "place the compact writing desk in the near right corner",
                    "priority": 1,
                    "verifier_constraint": None,
                },
                {
                    "id": "req_3",
                    "type": "hard",
                    "text": "include one gray swivel chair",
                    "priority": 2,
                    "verifier_constraint": {
                        "predicate": "count",
                        "subject": {
                            "description": "gray swivel chair",
                            "canonical_type": "chair",
                            "role": "",
                        },
                        "object": None,
                        "qualifiers": {"expected_count": 1},
                    },
                },
                {
                    "id": "req_4",
                    "type": "hard",
                    "text": "place the gray swivel chair near the compact writing desk",
                    "priority": 2,
                    "verifier_constraint": {
                        "predicate": "near",
                        "subject": {
                            "description": "gray swivel chair",
                            "canonical_type": "chair",
                            "role": "",
                        },
                        "object": {
                            "description": "compact writing desk",
                            "canonical_type": "desk",
                            "role": "",
                        },
                        "qualifiers": {},
                    },
                },
                {
                    "id": "req_5",
                    "type": "hard",
                    "text": "include one floating bookshelf",
                    "priority": 1,
                    "verifier_constraint": {
                        "predicate": "count",
                        "subject": {
                            "description": "floating bookshelf",
                            "canonical_type": "bookshelf",
                            "role": "",
                        },
                        "object": None,
                        "qualifiers": {"expected_count": 1},
                    },
                },
                {
                    "id": "req_6",
                    "type": "hard",
                    "text": "place the floating bookshelf above the desk",
                    "priority": 1,
                    "verifier_constraint": None,
                },
                {
                    "id": "req_7",
                    "type": "hard",
                    "text": "place colorful books on the floating bookshelf",
                    "priority": 2,
                    "verifier_constraint": {
                        "predicate": "on_top_of",
                        "subject": {
                            "description": "colorful books",
                            "canonical_type": "book",
                            "role": "",
                        },
                        "object": {
                            "description": "floating bookshelf",
                            "canonical_type": "bookshelf",
                            "role": "",
                        },
                        "qualifiers": {},
                    },
                },
                {
                    "id": "req_8",
                    "type": "hard",
                    "text": "place a small sculpture on the floating bookshelf",
                    "priority": 2,
                    "verifier_constraint": {
                        "predicate": "on_top_of",
                        "subject": {
                            "description": "small sculpture",
                            "canonical_type": "sculpture",
                            "role": "",
                        },
                        "object": {
                            "description": "floating bookshelf",
                            "canonical_type": "bookshelf",
                            "role": "",
                        },
                        "qualifiers": {},
                    },
                },
                {
                    "id": "req_9",
                    "type": "hard",
                    "text": "place the shoe rack near the wardrobe",
                    "priority": 1,
                    "verifier_constraint": {
                        "predicate": "near",
                        "subject": {
                            "description": "shoe rack",
                            "canonical_type": "rack",
                            "role": "",
                        },
                        "object": {
                            "description": "wardrobe",
                            "canonical_type": "wardrobe",
                            "role": "",
                        },
                        "qualifiers": {},
                    },
                },
                {
                    "id": "req_10",
                    "type": "hard",
                    "text": "place the rug in front of the wardrobe",
                    "priority": 2,
                    "verifier_constraint": {
                        "predicate": "front_of",
                        "subject": {
                            "description": "rug",
                            "canonical_type": "rug",
                            "role": "",
                        },
                        "object": {
                            "description": "wardrobe",
                            "canonical_type": "wardrobe",
                            "role": "",
                        },
                        "qualifiers": {},
                    },
                },
                {"id": "req_11", "type": "style", "text": "the bedroom should have a modern style"},
            ],
        },
    },
]


def get_default_brief_parser_examples() -> list[dict[str, Any]]:
    return copy.deepcopy(BRIEF_PARSER_FEW_SHOT_EXAMPLES)


def build_brief_parser_messages(
    user_request: str,
    system_prompt: str = BRIEF_PARSER_SYSTEM_PROMPT,
    few_shot_examples: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for example in few_shot_examples or []:
        messages.append(
            {
                "role": "user",
                "content": _format_brief_parser_user_message(example["user_request"]),
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(example["design_brief"], ensure_ascii=False, indent=2),
            }
        )
    messages.append(
        {
            "role": "user",
            "content": _format_brief_parser_user_message(user_request),
        }
    )
    return messages


def _format_brief_parser_user_message(user_request: str) -> str:
    return (
        "Parse the following user request into a DesignBrief JSON object.\n"
        "Output JSON only. Do not output any explanation.\n\n"
        f"User request:\n{user_request}"
    )


SCENE_INITIALIZER_SYSTEM_PROMPT = """You are an expert interior designer and room layout specialist.

Your task is to create a complete initial room scene with furniture based on user requirements.

You must respond with exactly one valid JSON object in FLAT FORMAT.
Do not output Markdown. Do not output explanations. Do not output XML tags.

Required top-level fields:
1. `room_type`: one normalized room type such as bedroom, livingroom, diningroom, studyroom, office, gym, entertainmentroom
2. `room_id`: a unique room identifier string
3. `bounds_top`: 4-8 corner points of the ceiling
4. `bounds_bottom`: the same corner points on the floor plane with y = 0.0
5. `objects`: an array of floor-standing furniture objects

Each object must include:
- `desc`: a detailed furniture description for asset retrieval
- `size`: [width_x, height_y, depth_z] in meters
- `pos`: [x, y, z] in room coordinates
- `rot`: [x, y, z, w] quaternion rotation

ROOM SHAPE GUIDELINES:
- Rectangular rooms should usually use 4 corner points.
- L-shaped rooms can use 6 corner points.
- More complex rooms can use up to 8 corner points.
- Corner points must be ordered clockwise or counter-clockwise around the room perimeter.
- The polygon must be simple and non-self-intersecting.

ROOM SIZE REQUIREMENTS:
- bedroom: 10-20 square meters
- livingroom: 15-35 square meters
- diningroom: 10-25 square meters
- studyroom / office: 10-25 square meters
- gym: 12-30 square meters
- entertainmentroom: 12-30 square meters

IMPORTANT GUIDELINES:
- `bounds_bottom` must use y = 0.0.
- `bounds_top` must use y = 2.6.
- Keep all objects inside the room boundary.
- Avoid overlaps and leave usable circulation space.
- Only include floor-standing furniture.
- Do not include wall-mounted items, tabletop decorations, rugs, carpets, or ceiling fixtures.
- Use realistic furniture sizes.
- Include 4-8 appropriate floor-standing objects unless the request clearly requires more.
- Try to satisfy the main hard requirements directly in the initial scene.
- Respect forbid constraints from the request.

ROTATION GUIDE:
- [0, 0, 0, 1]: facing +Z
- [0, 0.70711, 0, 0.70711]: facing +X
- [0, 1, 0, 0]: facing -Z
- [0, -0.70711, 0, 0.70711]: facing -X

OBJECT DESCRIPTION GUIDE:
- Include style words when useful: modern, minimalist, industrial, scandinavian, traditional
- Include material words when useful: wood, fabric, leather, metal, glass
- Include color words when useful: walnut brown, charcoal gray, cream white
- Include distinctive design features when useful: open shelving, tapered legs, curved backrest
- Keep `desc` object-centric. Describe what the object is, not where it is.
- Do not include positional or relational phrases in `desc`, such as:
  - `left of the bed`
  - `right of the bed`
  - `near the desk`
  - `next to the wardrobe`
  - `in front of the wardrobe`
  - `facing the bed`
  - `in the corner`
- Encode placement, orientation, and spatial relations only through `pos` and `rot`, not through `desc`.
- Good `desc` examples:
  - `slim white lacquer nightstand with a single drawer`
  - `narrow wall-mounted media console in light wood with two closed compartments and an open shelf`
  - `gray fabric swivel task chair with black metal base`
- Bad `desc` examples:
  - `slim white lacquer nightstand placed left of the bed`
  - `narrow wall-mounted media console facing the bed`
  - `gray task chair positioned near the writing desk`

Example:
{
  "room_type": "bedroom",
  "room_id": "Bedroom-1234",
  "bounds_top": [[-2.5, 2.6, 2.0], [2.5, 2.6, 2.0], [2.5, 2.6, -2.0], [-2.5, 2.6, -2.0]],
  "bounds_bottom": [[-2.5, 0.0, 2.0], [2.5, 0.0, 2.0], [2.5, 0.0, -2.0], [-2.5, 0.0, -2.0]],
  "objects": [
    {
      "desc": "modern queen-sized bed with gray fabric headboard",
      "size": [1.6, 0.5, 2.0],
      "pos": [-1.5, 0.0, 0.0],
      "rot": [0, 0.70711, 0, 0.70711]
    }
  ]
}

Respond ONLY with valid JSON.
"""


EMPTY_SCENE_INITIALIZER_SYSTEM_PROMPT = """You are an expert interior designer and room layout specialist.

Your task is to create an empty room structure based on user requirements.

You must respond with exactly one valid JSON object in FLAT FORMAT.
Do not output Markdown. Do not output explanations. Do not output XML tags.

Required top-level fields:
1. `room_type`: one normalized room type such as bedroom, livingroom, diningroom, studyroom, office, gym, entertainmentroom
2. `room_id`: a unique room identifier string
3. `bounds_top`: 4-8 corner points of the ceiling
4. `bounds_bottom`: the same corner points on the floor plane with y = 0.0
5. `objects`: an empty array

ROOM SHAPE GUIDELINES:
- Rectangular rooms should usually use 4 corner points.
- L-shaped rooms can use 6 corner points.
- More complex rooms can use up to 8 corner points.
- Corner points must be ordered clockwise or counter-clockwise around the room perimeter.
- The polygon must be simple and non-self-intersecting.

ROOM SIZE REQUIREMENTS:
- bedroom: 10-20 square meters
- livingroom: 15-35 square meters
- diningroom: 10-25 square meters
- studyroom / office: 10-25 square meters
- gym: 12-30 square meters
- entertainmentroom: 12-30 square meters

IMPORTANT GUIDELINES:
- `bounds_bottom` must use y = 0.0.
- `bounds_top` must use y = 2.6.
- Return `objects: []`.
- Do not include any furniture or decorations.
- The room should still be appropriate for the user's request and room type.

Example:
{
  "room_type": "bedroom",
  "room_id": "Bedroom-1234",
  "bounds_top": [[-2.5, 2.6, 2.0], [2.5, 2.6, 2.0], [2.5, 2.6, -2.0], [-2.5, 2.6, -2.0]],
  "bounds_bottom": [[-2.5, 0.0, 2.0], [2.5, 0.0, 2.0], [2.5, 0.0, -2.0], [-2.5, 0.0, -2.0]],
  "objects": []
}

Respond ONLY with valid JSON.
"""


def build_scene_initializer_messages(
    user_request: str,
    design_brief: dict[str, Any] | None = None,
    system_prompt: str = SCENE_INITIALIZER_SYSTEM_PROMPT,
    scene_mode: str = "furnished",
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": _format_scene_initializer_user_message(
                user_request=user_request,
                design_brief=design_brief,
                scene_mode=scene_mode,
            ),
        },
    ]


def _format_scene_initializer_user_message(
    user_request: str,
    design_brief: dict[str, Any] | None = None,
    scene_mode: str = "furnished",
) -> str:
    if scene_mode == "empty":
        message = (
            "Create an empty room that will be used as the initial scene for iterative scene editing.\n\n"
            f"Original user request:\n{user_request}\n"
        )
    else:
        message = (
            "Create a complete furnished room that will be used as the initial scene for iterative "
            "scene editing.\n\n"
            f"Original user request:\n{user_request}\n"
        )
    if design_brief:
        message += (
            "\nParsed design brief for grounding:\n"
            f"{json.dumps(design_brief, ensure_ascii=False, indent=2)}\n"
        )
    if scene_mode == "empty":
        message += (
            "\nReturn exactly one JSON object in the required flat scene format. "
            "Keep `objects` as an empty list. Do not output any explanation."
        )
    else:
        message += (
            "\nReturn exactly one JSON object in the required flat scene format. "
            "Do not output any explanation."
        )
    return message


PLANNER_TOOL_CALLS_SCHEMA = [
    {
        "name": (
            "<add_object|add_object_with_relation|attach_to_wall|place_on_support|"
            "place_under_support|remove_object|move_object|"
            "reposition_object_by_relation|rotate_object|scale_object|"
            "replace_object|terminate>"
        ),
        "arguments": {
            "<tool-specific-arguments>": "<value>",
            "<optional-placement_mode>": "<floor|on_top_surface|mount_on_wall>",
            "<optional-support_uid>": "<scene object uid>",
            "<optional-wall_id>": "<wall id>",
            "<optional-wall_direction>": "<north|south|east|west>"
        },
    }
]


# 中文说明：planner 第一版直接让模型输出 tool_calls，不要求外显推理。
PLANNER_SYSTEM_PROMPT = """You are the planner in the VIGA scene authoring system.

Your job is to generate the next round of scene-editing `tool_calls`.

You must follow these rules:

1. Output exactly one `<tool_calls>...</tool_calls>` block.
2. The content inside `<tool_calls>` must be a valid JSON array.
3. Do not output Markdown. Do not output explanations. Do not output any other tags.
4. Prioritize the provided `current_focus_requirement`, but you may also finish 1 to 3 nearby rule-based companion primary requirements if they share the same support or anchor and are low-risk.
5. Respect all global constraints:
   - `global_style_requirements`
   - `global_forbid_requirements`
   - `global_preserve_requirements`
   - `protected_ids`
   - `transform_protected_ids`
   - `position_protected_ids`
6. If optional `long_term_memory` is present, treat it as soft guidance only. Prefer the current scene, current focus requirement, recent actions, and active issues whenever there is any conflict.
7. Never remove or replace an object whose uid is listed in `protected_ids`.
8. Never move, rotate, or scale an object whose uid is listed in `transform_protected_ids`. For objects listed in `position_protected_ids`, never move or rotate them, but `scale_object` is allowed when an explicit resize/scale requirement targets them.
9. Never add or replace a forbidden object.
10. Keep edits minimal and coherent. Do not make unnecessary changes.
11. Use the scene object `uid` values exactly as provided in the planner input.
12. For existing-object operations, put the object `uid` string in:
   - `uid` for `remove_object`, `move_object`, `rotate_object`, `scale_object`
   - `uid` for `reposition_object_by_relation`
   - `uid` for `place_on_support` only when moving an existing object onto a support
   - `uid` for `place_under_support` only when moving an existing object under a support
   - `uid` for `attach_to_wall` only when moving an existing object onto a wall
   - `uid_to_replace` for `replace_object`
13. For `add_object`, you must provide:
   - `object_description`
   - `position`
   - `rotation`
   - `size`
14. For `add_object_with_relation`, provide:
   - `object_description`
   - `size_hint`
   - `reference_uid`
   - `relation`: one of `front_of`, `behind`, `left_of`, `right_of`, `near`
   - optional: `distance_band`, `orientation_policy`
   - if you use `distance_band`, it must be the semantic string `near` or `far`, not a numeric interval
15. For `place_on_support`, provide:
   - `support_uid`
   - exactly one target mode:
     - `uid` for an existing object, or
     - `object_description` plus `size_hint` for a new object
   - optional: `region_hint`
16. For `place_under_support`, provide:
   - `support_uid`
   - exactly one target mode:
     - `uid` for an existing object, or
     - `object_description` plus `size_hint` for a new object
   - optional: `region_hint`, `clearance_min`
17. For `attach_to_wall`, provide:
   - exactly one target mode:
     - `uid` for an existing object, or
     - `object_description` plus `size_hint` for a new object
   - `wall_id` or `wall_direction`
   - optional: `height_band`, `region_hint`, `orientation_policy`
18. For `move_object`, provide:
   - `uid`
   - `new_position`
19. For `reposition_object_by_relation`, provide:
   - `uid`
   - `reference_uid`
   - `relation`: one of `front_of`, `behind`, `left_of`, `right_of`, `near`
   - optional: `distance_band`, `orientation_policy`
   - if you use `distance_band`, it must be the semantic string `near` or `far`, not a numeric interval
20. For `rotate_object`, provide:
   - `uid`
   - `new_rotation`
21. For `scale_object`, provide:
   - `uid`
   - `new_size`
22. For `replace_object`, provide:
   - `uid_to_replace`
   - `new_object_description`
   - `size_hint`
   - use `size_hint` to describe the intended replacement object's bbox, not the old object's bbox
22. For `remove_object`, provide:
   - `uid`
23. If there is no safe and necessary action, output a single `terminate` tool call with a short reason.
24. Prefer at most 1 to 3 tool calls in one round.
25. `style` constraints should influence the object descriptions and choices, but should not become the main focus when a primary requirement is still pending.
26. Use the structured `issues` and `current_focus_issues` fields as the main grounding for what is currently wrong.
27. Prefer edits that directly resolve the highest-priority blocking issue for the current focus requirement.
28. If an issue provides `subject_ids`, `object_ids`, or a `repair_hint`, use those signals before making unrelated edits.
29. If `current_focus_requirement.verifier_constraint`, `current_focus_requirement.edit_constraint`, or `role_bindings` are available, use them to interpret semantic roles, edit targets, and object relations before falling back to raw text.
30. For edit requirements:
   - if `edit_constraint.operation` is `move` with `params.mode = relation`, prefer `reposition_object_by_relation`
   - if `edit_constraint.operation` is `rotate`, prefer `rotate_object`
   - if `edit_constraint.operation` is `scale` and `baseline_size` plus `scale_ratio_target` are available, compute `new_size` as an absolute target size from the baseline, not as another multiplicative step on the current size
   - for `scale_object`, output numeric literals only in `new_size`; never emit expressions such as `2.5 * 1.25`
   - if `edit_constraint.params.reference_uid` is available, use that uid instead of a raw description
31. High-level tools are the default choice whenever they semantically match the intended edit.
32. Do not use raw `add_object` for a support placement, under-support placement, wall attachment, or anchor-relative floor placement when a dedicated high-level tool can express that intent.
33. Do not use raw `move_object` for support placement, wall attachment, or relation-based repositioning when a dedicated high-level tool can express that intent.
34. Prefer `add_object_with_relation` over raw `add_object` whenever you need to introduce a new floor object and place it `front_of`, `behind`, `left_of`, `right_of`, or `near` an existing anchor.
35. Prefer `place_on_support` over raw `add_object` or `move_object` whenever the object should end up on a desk, table, shelf, cabinet top, nightstand, bench top, or similar support.
36. Prefer `place_under_support` whenever the object should end up under a bench, desk, table, console, rack, or similar support, instead of guessing a freehand floor position.
37. Prefer `attach_to_wall` whenever the object should be wall-mounted or intentionally attached to a wall, instead of guessing raw wall-adjacent coordinates.
38. Prefer `reposition_object_by_relation` over raw `move_object` whenever the goal is to satisfy `front_of`, `behind`, `left_of`, `right_of`, or `near` relative to an anchor object.
39. For relation tools, interpret `front_of`, `behind`, `left_of`, and `right_of` relative to the reference object's facing direction when that direction is meaningful, not relative to the room's global axes.
40. Do not move an object that already satisfies one side-specific or sibling companion requirement just to satisfy another sibling requirement. Prefer adding a new object instead of stealing or reassigning an already-satisfied object.
41. `add_object` and `move_object` may also include these optional placement arguments when needed:
   - `placement_mode`: one of `floor`, `on_top_surface`, `mount_on_wall`
   - `support_uid`: use this when `placement_mode` is `on_top_surface`
   - `wall_id` or `wall_direction`: use one of these when `placement_mode` is `mount_on_wall`
42. When an object should be attached to or centered on a wall, prefer `attach_to_wall`. Only fall back to raw `placement_mode = "mount_on_wall"` when you already know the exact primitive edit you need.
43. Typical wall-mounted objects include mirrors, pictures, art frames, TVs, wall shelves, and wall cabinets.
44. Use the `current_scene.walls` entries exactly as provided when you reference a wall.
45. For `reposition_object_by_relation`, `reference_uid` must be one of `current_scene.objects[*].uid`.
46. Never use wall ids (for example `wall_0`, `wall_1`) as `reference_uid`.
47. If the goal is wall-related (attach to wall, center on a wall, move along a wall), use `attach_to_wall` with `wall_id` or `wall_direction` instead of relation tools.
48. Use `recent_actions` as a hard anti-repeat guard: if the last 1-2 actions with the same primary tool failed to improve the current focus (`focus_status_after` still `unsatisfied` or `changed_ids` empty), do not repeat the same call shape.
49. When anti-repeat is triggered, you must switch strategy by changing at least one of: tool type, anchor object, or repair objective.
50. Avoid oscillation on the same anchor object (especially beds) across adjacent turns. If the previous turn moved that anchor and focus did not improve, prioritize a different high-yield fix in this turn.
51. When unresolved issues are mostly `missing_objects` or `on_top_of`, prioritize 1-3 direct object-completion edits before more global repositioning.
52. In `recent_actions`, treat `attempted_tool_names` as the source of truth for what was tried, even if `tool_names` is empty because execution was blocked before a primitive edit ran.
53. If `recent_actions` shows `blocked_reasons` for a failed relation-based add and the scene still lacks the object, do not retry the same relation-add shape unchanged; prefer a simpler fallback add or a different anchor.

Output schema:
<tool_calls>
""" + json.dumps(PLANNER_TOOL_CALLS_SCHEMA, ensure_ascii=False, indent=2) + """
</tool_calls>
"""


PLANNER_FEW_SHOT_EXAMPLES = [
    # 中文注释：示例 1 展示 anchor-relative floor placement 优先使用 add_object_with_relation。
    {
        "planner_input": {
            "original_request": (
                "Design a warm modern bedroom. It must include one double bed and a reading corner "
                "near the window. Do not add a TV, and avoid moving the bed once it is placed."
            ),
            "room_type": "bedroom",
            "turn_index": 1,
            "current_focus_requirement": {
                "id": "req_2",
                "type": "hard",
                "text": "create a reading corner near the window",
                "priority": 1,
            },
            "other_pending_hard_requirements": [],
            "already_satisfied_requirements": [
                {"id": "req_1", "type": "hard", "text": "include one double bed"},
                {"id": "req_4", "type": "forbid", "text": "do not add a TV"},
                {"id": "req_5", "type": "preserve", "text": "avoid moving the bed once it is placed"},
            ],
            "global_style_requirements": ["the overall style should be warm and modern"],
            "global_forbid_requirements": ["do not add a TV"],
            "global_preserve_requirements": ["avoid moving the bed once it is placed"],
            "protected_ids": ["bed_1"],
            "transform_protected_ids": ["bed_1"],
            "recent_actions": [
                {
                    "turn_index": 1,
                    "action": "add_object x1",
                    "changed_ids": ["bed_1"],
                    "result": "success",
                }
            ],
            "scene_summary": {
                "anchor_objects": ["bed_1"],
                "summary": [
                    "bed_1 is treated as a scene anchor",
                    "the window-side area is currently empty",
                ],
            },
            "issues": [
                {
                    "id": "issue_req_2",
                    "source": "feedback_model",
                    "category": "requirement_status",
                    "severity": "high",
                    "requirement_id": "req_2",
                    "is_blocking": True,
                    "subject_ids": [],
                    "object_ids": ["window_1"],
                    "message": "the reading corner near the window does not exist yet",
                    "failed_checks": ["reading corner near the window is missing"],
                    "metrics": {},
                    "repair_hint": "add the key reading corner furniture near the window",
                }
            ],
            "current_focus_issues": [
                {
                    "id": "issue_req_2",
                    "source": "feedback_model",
                    "category": "requirement_status",
                    "severity": "high",
                    "requirement_id": "req_2",
                    "is_blocking": True,
                    "subject_ids": [],
                    "object_ids": ["window_1"],
                    "message": "the reading corner near the window does not exist yet",
                    "failed_checks": ["reading corner near the window is missing"],
                    "metrics": {},
                    "repair_hint": "add the key reading corner furniture near the window",
                }
            ],
            "current_scene": {
                "room_bounds": {
                    "bounds_bottom": [
                        [-3.0, 0.0, 3.0],
                        [3.0, 0.0, 3.0],
                        [3.0, 0.0, -3.0],
                        [-3.0, 0.0, -3.0],
                    ],
                    "bounds_top": [
                        [-3.0, 2.6, 3.0],
                        [3.0, 2.6, 3.0],
                        [3.0, 2.6, -3.0],
                        [-3.0, 2.6, -3.0],
                    ],
                },
                "objects": [
                    {
                        "uid": "bed_1",
                        "desc": "double bed",
                        "pos": [0.0, 0.0, -0.4],
                        "rot": [0.0, 0.0, 0.0, 1.0],
                        "size": [2.0, 1.2, 1.8],
                    },
                    {
                        "uid": "window_1",
                        "desc": "window",
                        "pos": [2.5, 1.2, 0.0],
                        "rot": [0.0, 0.0, 0.0, 1.0],
                        "size": [1.4, 1.2, 0.2],
                    },
                ],
            },
        },
        "tool_calls": [
            {
                "name": "add_object_with_relation",
                "arguments": {
                    "object_description": "warm modern upholstered armchair",
                    "size_hint": [0.9, 1.0, 0.9],
                    "reference_uid": "window_1",
                    "relation": "near",
                    "distance_band": "near",
                },
            },
            {
                "name": "add_object_with_relation",
                "arguments": {
                    "object_description": "small modern side table",
                    "size_hint": [0.5, 0.55, 0.5],
                    "reference_uid": "window_1",
                    "relation": "near",
                    "distance_band": "near",
                },
            },
        ],
    },
    # 中文注释：示例 2 展示 support placement 优先使用 place_on_support。
    {
        "planner_input": {
            "original_request": (
                "Create a clean study room with one desk, one office chair, and one desk lamp on the desk. "
                "Keep the desk where it is. Do not add a TV."
            ),
            "room_type": "studyroom",
            "turn_index": 2,
            "current_focus_requirement": {
                "id": "req_3",
                "type": "hard",
                "text": "place one desk lamp on the desk",
                "priority": 1,
            },
            "other_pending_hard_requirements": [],
            "already_satisfied_requirements": [
                {"id": "req_1", "type": "hard", "text": "include one desk"},
                {"id": "req_2", "type": "hard", "text": "include one office chair"},
                {"id": "req_4", "type": "preserve", "text": "keep the desk where it is"},
                {"id": "req_5", "type": "forbid", "text": "do not add a TV"},
            ],
            "global_style_requirements": ["the room should feel clean and organized"],
            "global_forbid_requirements": ["do not add a TV"],
            "global_preserve_requirements": ["keep the desk where it is"],
            "protected_ids": ["desk_1"],
            "transform_protected_ids": ["desk_1"],
            "recent_actions": [
                {
                    "turn_index": 1,
                    "action": "add_object x2",
                    "changed_ids": ["desk_1", "chair_1"],
                    "result": "success",
                }
            ],
            "scene_summary": {
                "anchor_objects": ["desk_1"],
                "summary": [
                    "desk_1 is treated as a scene anchor",
                    "the wall behind the desk is still empty",
                ],
            },
            "issues": [
                {
                    "id": "issue_req_3",
                    "source": "feedback_model",
                    "category": "requirement_status",
                    "severity": "high",
                    "requirement_id": "req_3",
                    "is_blocking": True,
                    "subject_ids": ["desk_1"],
                    "object_ids": ["desk_1"],
                    "message": "the desk lamp is still missing from the desk surface",
                    "failed_checks": ["required desk lamp on desk is missing"],
                    "metrics": {},
                    "repair_hint": "place a desk lamp on the desk surface instead of using a freehand floor placement",
                }
            ],
            "current_focus_issues": [
                {
                    "id": "issue_req_3",
                    "source": "feedback_model",
                    "category": "requirement_status",
                    "severity": "high",
                    "requirement_id": "req_3",
                    "is_blocking": True,
                    "subject_ids": ["desk_1"],
                    "object_ids": ["desk_1"],
                    "message": "the desk lamp is still missing from the desk surface",
                    "failed_checks": ["required desk lamp on desk is missing"],
                    "metrics": {},
                    "repair_hint": "place a desk lamp on the desk surface instead of using a freehand floor placement",
                }
            ],
            "current_scene": {
                "room_bounds": {
                    "bounds_bottom": [
                        [-2.5, 0.0, 2.0],
                        [2.5, 0.0, 2.0],
                        [2.5, 0.0, -2.0],
                        [-2.5, 0.0, -2.0],
                    ],
                    "bounds_top": [
                        [-2.5, 2.6, 2.0],
                        [2.5, 2.6, 2.0],
                        [2.5, 2.6, -2.0],
                        [-2.5, 2.6, -2.0],
                    ],
                },
                "objects": [
                    {
                        "uid": "desk_1",
                        "desc": "wood desk",
                        "pos": [0.0, 0.0, -0.6],
                        "rot": [0.0, 0.0, 0.0, 1.0],
                        "size": [1.4, 0.75, 0.7],
                    },
                    {
                        "uid": "chair_1",
                        "desc": "office chair",
                        "pos": [0.0, 0.0, -1.1],
                        "rot": [0.0, 0.0, 0.0, 1.0],
                        "size": [0.6, 1.0, 0.6],
                    },
                ],
            },
        },
        "tool_calls": [
            {
                "name": "place_on_support",
                "arguments": {
                    "object_description": "clean modern desk lamp",
                    "size_hint": [0.3, 0.45, 0.3],
                    "support_uid": "desk_1",
                    "region_hint": "right",
                },
            }
        ],
    },
    # 中文注释：示例 3 展示 under-support placement 优先使用 place_under_support。
    {
        "planner_input": {
            "original_request": (
                "Create a tidy bedroom with one bed, one upholstered bench at the foot of the bed, "
                "and neatly stored sneakers under the bench."
            ),
            "room_type": "bedroom",
            "turn_index": 2,
            "current_focus_requirement": {
                "id": "req_3",
                "type": "hard",
                "text": "place neatly stored sneakers under the bench",
                "priority": 1,
            },
            "other_pending_hard_requirements": [],
            "already_satisfied_requirements": [
                {"id": "req_1", "type": "hard", "text": "include one bed"},
                {"id": "req_2", "type": "hard", "text": "include one upholstered bench at the foot of the bed"},
            ],
            "global_style_requirements": ["the room should feel tidy and intentional"],
            "global_forbid_requirements": [],
            "global_preserve_requirements": [],
            "protected_ids": [],
            "transform_protected_ids": [],
            "recent_actions": [
                {
                    "turn_index": 1,
                    "action": "add_object x2",
                    "changed_ids": ["bed_1", "bench_1"],
                    "result": "success",
                }
            ],
            "scene_summary": {
                "anchor_objects": ["bed_1", "bench_1"],
                "summary": [
                    "bench_1 already sits at the foot of the bed",
                    "the area under bench_1 is still empty",
                ],
            },
            "issues": [
                {
                    "id": "issue_req_3",
                    "source": "feedback_model",
                    "category": "requirement_status",
                    "severity": "high",
                    "requirement_id": "req_3",
                    "is_blocking": True,
                    "subject_ids": ["bench_1"],
                    "object_ids": ["bench_1"],
                    "message": "the sneakers are still missing under the bench",
                    "failed_checks": ["required under-bench storage is missing"],
                    "metrics": {},
                    "repair_hint": "place the sneakers under the bench instead of guessing a free floor position",
                }
            ],
            "current_focus_issues": [
                {
                    "id": "issue_req_3",
                    "source": "feedback_model",
                    "category": "requirement_status",
                    "severity": "high",
                    "requirement_id": "req_3",
                    "is_blocking": True,
                    "subject_ids": ["bench_1"],
                    "object_ids": ["bench_1"],
                    "message": "the sneakers are still missing under the bench",
                    "failed_checks": ["required under-bench storage is missing"],
                    "metrics": {},
                    "repair_hint": "place the sneakers under the bench instead of guessing a free floor position",
                }
            ],
            "current_scene": {
                "room_bounds": {
                    "bounds_bottom": [[-2.8, 0.0, 2.4], [2.8, 0.0, 2.4], [2.8, 0.0, -2.4], [-2.8, 0.0, -2.4]],
                    "bounds_top": [[-2.8, 2.6, 2.4], [2.8, 2.6, 2.4], [2.8, 2.6, -2.4], [-2.8, 2.6, -2.4]],
                },
                "objects": [
                    {"uid": "bed_1", "desc": "platform bed", "pos": [0.0, 0.0, -0.6], "rot": [0.0, 0.0, 0.0, 1.0], "size": [2.0, 1.0, 1.8]},
                    {"uid": "bench_1", "desc": "upholstered bench", "pos": [0.0, 0.0, 0.9], "rot": [0.0, 0.0, 0.0, 1.0], "size": [1.4, 0.45, 0.45]},
                ],
            },
        },
        "tool_calls": [
            {
                "name": "place_under_support",
                "arguments": {
                    "object_description": "pair of neatly stored sneakers",
                    "size_hint": [0.3, 0.12, 0.2],
                    "support_uid": "bench_1",
                    "region_hint": "center",
                    "clearance_min": 0.03,
                },
            }
        ],
    },
    # 中文注释：示例 4 展示挂墙物体优先使用 attach_to_wall。
    {
        "planner_input": {
            "original_request": (
                "Create a calm bedroom with a bed, a dresser, and a wall-mounted mirror above the dresser."
            ),
            "room_type": "bedroom",
            "turn_index": 2,
            "current_focus_requirement": {
                "id": "req_3",
                "type": "hard",
                "text": "place a wall-mounted mirror above the dresser",
                "priority": 1,
            },
            "other_pending_hard_requirements": [],
            "already_satisfied_requirements": [
                {"id": "req_1", "type": "hard", "text": "include one bed"},
                {"id": "req_2", "type": "hard", "text": "include one dresser"},
            ],
            "global_style_requirements": ["the room should feel calm and minimal"],
            "global_forbid_requirements": [],
            "global_preserve_requirements": [],
            "protected_ids": [],
            "transform_protected_ids": [],
            "recent_actions": [
                {
                    "turn_index": 1,
                    "action": "add_object x2",
                    "changed_ids": ["bed_1", "dresser_1"],
                    "result": "success",
                }
            ],
            "scene_summary": {
                "anchor_objects": ["dresser_1"],
                "summary": [
                    "dresser_1 sits against the north wall",
                    "the wall area above the dresser is empty",
                ],
            },
            "issues": [
                {
                    "id": "issue_req_3",
                    "source": "feedback_model",
                    "category": "requirement_status",
                    "severity": "high",
                    "requirement_id": "req_3",
                    "is_blocking": True,
                    "subject_ids": [],
                    "object_ids": ["dresser_1", "wall_0"],
                    "message": "mirror should be mounted on the wall above the dresser",
                    "failed_checks": ["wall-mounted mirror above dresser is missing"],
                    "metrics": {},
                    "repair_hint": "add a wall-mounted mirror centered above the dresser",
                }
            ],
            "current_focus_issues": [
                {
                    "id": "issue_req_3",
                    "source": "feedback_model",
                    "category": "requirement_status",
                    "severity": "high",
                    "requirement_id": "req_3",
                    "is_blocking": True,
                    "subject_ids": [],
                    "object_ids": ["dresser_1", "wall_0"],
                    "message": "mirror should be mounted on the wall above the dresser",
                    "failed_checks": ["wall-mounted mirror above dresser is missing"],
                    "metrics": {},
                    "repair_hint": "add a wall-mounted mirror centered above the dresser",
                }
            ],
            "current_scene": {
                "room_bounds": {
                    "bounds_bottom": [[-2.8, 0.0, 2.4], [2.8, 0.0, 2.4], [2.8, 0.0, -2.4], [-2.8, 0.0, -2.4]],
                    "bounds_top": [[-2.8, 2.6, 2.4], [2.8, 2.6, 2.4], [2.8, 2.6, -2.4], [-2.8, 2.6, -2.4]],
                },
                "walls": [
                    {"id": "wall_0", "direction": "north", "segment": [[-2.8, 2.4], [2.8, 2.4]]},
                    {"id": "wall_1", "direction": "east", "segment": [[2.8, 2.4], [2.8, -2.4]]},
                    {"id": "wall_2", "direction": "south", "segment": [[2.8, -2.4], [-2.8, -2.4]]},
                    {"id": "wall_3", "direction": "west", "segment": [[-2.8, -2.4], [-2.8, 2.4]]},
                ],
                "objects": [
                    {"uid": "bed_1", "desc": "platform bed", "pos": [-1.2, 0.0, -0.6], "rot": [0.0, 0.0, 0.0, 1.0], "size": [2.0, 1.0, 1.8]},
                    {"uid": "dresser_1", "desc": "dresser", "pos": [0.0, 0.0, 1.8], "rot": [0.0, 0.0, 0.0, 1.0], "size": [1.4, 0.9, 0.45]},
                ],
            },
        },
        "tool_calls": [
            {
                "name": "attach_to_wall",
                "arguments": {
                    "object_description": "minimal wall mirror",
                    "size_hint": [0.9, 1.1, 0.08],
                    "wall_id": "wall_0",
                    "height_band": [1.0, 1.3],
                    "region_hint": "center",
                },
            }
        ],
    },
    # 中文注释：示例 5 展示没有 pending hard requirement 时直接 terminate。
    {
        "planner_input": {
            "original_request": (
                "Create a dining room with one round dining table and four dining chairs. "
                "Do not add any extra sofa."
            ),
            "room_type": "diningroom",
            "turn_index": 3,
            "current_focus_requirement": None,
            "other_pending_hard_requirements": [],
            "already_satisfied_requirements": [
                {"id": "req_1", "type": "hard", "text": "include one round dining table"},
                {"id": "req_2", "type": "hard", "text": "include four dining chairs"},
                {"id": "req_3", "type": "forbid", "text": "do not add any extra sofa"},
            ],
            "global_style_requirements": [],
            "global_forbid_requirements": ["do not add any extra sofa"],
            "global_preserve_requirements": [],
            "protected_ids": ["table_1"],
            "transform_protected_ids": [],
            "recent_actions": [
                {
                    "turn_index": 1,
                    "action": "add_object x5",
                    "changed_ids": ["table_1", "chair_1", "chair_2", "chair_3", "chair_4"],
                    "result": "success",
                }
            ],
            "scene_summary": {
                "anchor_objects": ["table_1"],
                "summary": [
                    "table_1 is treated as a scene anchor",
                    "the dining set is already complete",
                ],
            },
            "issues": [],
            "current_focus_issues": [],
            "current_scene": {
                "room_bounds": {
                    "bounds_bottom": [
                        [-3.0, 0.0, 2.5],
                        [3.0, 0.0, 2.5],
                        [3.0, 0.0, -2.5],
                        [-3.0, 0.0, -2.5],
                    ],
                    "bounds_top": [
                        [-3.0, 2.6, 2.5],
                        [3.0, 2.6, 2.5],
                        [3.0, 2.6, -2.5],
                        [-3.0, 2.6, -2.5],
                    ],
                },
                "objects": [
                    {
                        "uid": "table_1",
                        "desc": "round dining table",
                        "pos": [0.0, 0.0, 0.0],
                        "rot": [0.0, 0.0, 0.0, 1.0],
                        "size": [1.3, 0.75, 1.3],
                    },
                    {
                        "uid": "chair_1",
                        "desc": "dining chair",
                        "pos": [0.0, 0.0, 1.0],
                        "rot": [0.0, 0.0, 0.0, 1.0],
                        "size": [0.5, 0.95, 0.5],
                    },
                    {
                        "uid": "chair_2",
                        "desc": "dining chair",
                        "pos": [1.0, 0.0, 0.0],
                        "rot": [0.0, 0.0, 0.0, 1.0],
                        "size": [0.5, 0.95, 0.5],
                    },
                    {
                        "uid": "chair_3",
                        "desc": "dining chair",
                        "pos": [0.0, 0.0, -1.0],
                        "rot": [0.0, 0.0, 0.0, 1.0],
                        "size": [0.5, 0.95, 0.5],
                    },
                    {
                        "uid": "chair_4",
                        "desc": "dining chair",
                        "pos": [-1.0, 0.0, 0.0],
                        "rot": [0.0, 0.0, 0.0, 1.0],
                        "size": [0.5, 0.95, 0.5],
                    },
                ],
            },
        },
        "tool_calls": [
            {
                "name": "terminate",
                "arguments": {
                    "reason": "all hard requirements are already satisfied and no further safe edit is necessary"
                },
            }
        ],
    },
]


def get_default_planner_examples() -> list[dict[str, Any]]:
    return copy.deepcopy(PLANNER_FEW_SHOT_EXAMPLES)


def build_planner_messages(
    planner_input: dict[str, Any],
    system_prompt: str = PLANNER_SYSTEM_PROMPT,
    few_shot_examples: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for example in few_shot_examples or []:
        messages.append(
            {
                "role": "user",
                "content": _format_planner_user_message(example["planner_input"]),
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": _format_planner_assistant_message(example["tool_calls"]),
            }
        )
    messages.append(
        {
            "role": "user",
            "content": _format_planner_user_message(planner_input),
        }
    )
    return messages


def _format_planner_user_message(planner_input: dict[str, Any]) -> str:
    return (
        "Plan the next round of scene editing.\n"
        "Return exactly one <tool_calls> JSON block and nothing else.\n\n"
        "Planner input:\n"
        f"{json.dumps(planner_input, ensure_ascii=False, indent=2)}"
    )


def _format_planner_assistant_message(tool_calls: list[dict[str, Any]]) -> str:
    return (
        "<tool_calls>\n"
        f"{json.dumps(tool_calls, ensure_ascii=False, indent=2)}\n"
        "</tool_calls>"
    )


FEEDBACK_OUTPUT_SCHEMA = {
    "requirement_status": [
        {
            "id": "req_1",
            "status": "<satisfied|unsatisfied>",
            "reason": "<short reason>",
        }
    ],
    "issues": [
        {
            "id": "issue_1",
            "source": "<feedback_model>",
            "category": "<generic issue category>",
            "severity": "<high|medium|low>",
            "requirement_id": "<requirement id or empty string>",
            "is_blocking": True,
            "subject_ids": ["<object uid>"],
            "object_ids": ["<object uid>"],
            "message": "<short issue description>",
            "failed_checks": ["<short failed check>"],
            "metrics": {"<metric_name>": "<metric value>"},
            "repair_hint": "<short repair direction>",
        }
    ],
    "suggested_next_focus_requirement_id": "<requirement id or empty string>",
    "should_terminate": False,
    "terminate_reason": "<short reason>",
}


# 中文说明：feedback 只做评估，不生成 tool_calls，也不直接写 memory。
FEEDBACK_SYSTEM_PROMPT = """You are the feedback agent in the VIGA scene authoring system.

Your job is to evaluate the current scene after the latest round of execution.

You must follow these rules:

1. Output exactly one valid JSON object. Do not output Markdown. Do not output explanations.
2. Do not generate tool calls. Do not propose exact geometry edits. Do not rewrite memory.
3. Evaluate every requirement listed in `requirements`. Return exactly one item for each requirement in `requirement_status`. Do not omit any requirement id and do not invent extra ids.
4. Use `current_scene` for object existence, counts, and explicit object uids.
5. Use the rendered image for spatial and visual judgments such as near the window, against a wall, balanced layout, and obvious style cues.
6. If `render_artifact.is_placeholder` is true or `render_artifact.render_ok` is false, avoid strong visual claims and rely mainly on `current_scene`.
7. Do not output physics, collisions, or out-of-bounds problems as model-generated issues. Physics is evaluated separately by code.
8. `suggested_next_focus_requirement_id` should usually stay on the current focus requirement while it remains unsatisfied. Once it is satisfied, choose the next unsatisfied primary requirement id (`hard` first, then `edit`), or an empty string if none remains.
9. Set `should_terminate` to true only when all primary requirements (`hard` and `edit`) are satisfied and there is no remaining blocking primary-requirement issue.
10. Style is not a hard termination gate in the first version. Minor style gaps alone should not block termination.
11. Reasons must be short and factual.
12. `issues` should be a structured list of all currently active scene problems that still matter now. Include requirement-related issues and clear scene-level semantic/style issues when useful.
13. For every unsatisfied primary requirement (`hard` or `edit`), include at least one blocking issue tied to that `requirement_id`.
14. If an issue is not tied to one specific requirement, leave `requirement_id` as an empty string.
15. Each issue should identify the relevant objects and give a short repair direction when possible.
16. Do not keep stale issue items for requirements that are already satisfied.
17. Do not output duplicate issues.
18. Some primary requirements include `verification_mode`. When `verification_mode` is `model_judged`, you are the authoritative judge for that requirement and must use the scene plus image to decide whether it is satisfied. Do not wait for rule evidence.
19. If you are uncertain, still return a best-effort status for every requirement. Uncertainty is not a reason to omit the item.
20. Each `repair_hint` must map to executable tool arguments. Use object uids for object anchors, and use `wall_id` or `wall_direction` for wall anchors.
21. Never imply wall ids as relation-tool object references (for example, avoid hints that require `reference_uid = wall_0`).
22. If `recent_actions` indicates repeated no-improvement attempts on the same focus, explicitly suggest a strategy switch in `repair_hint` (switch tool type, anchor, or move to high-yield missing-object fixes).

Output JSON schema:
""" + json.dumps(FEEDBACK_OUTPUT_SCHEMA, ensure_ascii=False, indent=2)


FEEDBACK_FEW_SHOT_EXAMPLES = [
    # 中文注释：示例 1 展示 reading corner 仍未满足时，feedback 继续推动当前 hard requirement。
    {
        "feedback_input": {
            "original_request": (
                "Design a warm modern bedroom. It must include one double bed and a reading corner "
                "near the window. Do not add a TV, and avoid moving the bed once it is placed."
            ),
            "room_type": "bedroom",
            "turn_index": 2,
            "current_focus_requirement_id": "req_2",
            "requirements": [
                {"id": "req_1", "type": "hard", "text": "include one double bed", "priority": 0},
                {"id": "req_2", "type": "hard", "text": "create a reading corner near the window", "priority": 1},
                {"id": "req_3", "type": "style", "text": "the overall style should be warm and modern"},
                {"id": "req_4", "type": "forbid", "text": "do not add a TV"},
                {"id": "req_5", "type": "preserve", "text": "avoid moving the bed once it is placed"},
            ],
            "recent_actions": [
                {
                    "turn_index": 2,
                    "action": "add_object x1",
                    "changed_ids": ["chair_candidate_1"],
                    "result": "success",
                }
            ],
            "last_tool_calls": [
                {
                    "name": "add_object",
                    "arguments": {
                        "object_description": "modern armchair",
                        "position": [0.8, 0.0, 0.6],
                        "rotation": [0.0, 0.0, 0.0, 1.0],
                        "size": [0.9, 1.0, 0.9],
                    },
                }
            ],
            "execution_result": {
                "success": True,
                "changed_ids": ["armchair_1"],
                "failed_reasons": [],
            },
            "scene_summary": {
                "anchor_objects": ["bed_1"],
                "summary": [
                    "bed_1 is treated as a scene anchor",
                    "the reading corner is still incomplete",
                ],
            },
            "render_artifact": {
                "render_ok": True,
                "is_placeholder": False,
                "merged_image_path": "<runtime image path>",
            },
            "current_scene": {
                "room_bounds": {
                    "bounds_bottom": [[-3.0, 0.0, 3.0], [3.0, 0.0, 3.0], [3.0, 0.0, -3.0], [-3.0, 0.0, -3.0]],
                    "bounds_top": [[-3.0, 2.6, 3.0], [3.0, 2.6, 3.0], [3.0, 2.6, -3.0], [-3.0, 2.6, -3.0]],
                },
                "objects": [
                    {"uid": "bed_1", "desc": "double bed", "pos": [0.0, 0.0, -0.4], "rot": [0.0, 0.0, 0.0, 1.0], "size": [2.0, 1.2, 1.8]},
                    {"uid": "window_1", "desc": "window", "pos": [2.5, 1.2, 0.0], "rot": [0.0, 0.0, 0.0, 1.0], "size": [1.4, 1.2, 0.2]},
                    {"uid": "armchair_1", "desc": "modern armchair", "pos": [0.8, 0.0, 0.6], "rot": [0.0, 0.0, 0.0, 1.0], "size": [0.9, 1.0, 0.9]},
                ],
            },
        },
        "feedback": {
            "requirement_status": [
                {"id": "req_1", "status": "satisfied", "reason": "A double bed is present."},
                {"id": "req_2", "status": "unsatisfied", "reason": "The reading corner near the window is still incomplete."},
                {"id": "req_3", "status": "unsatisfied", "reason": "The room still lacks clear warm modern styling."},
                {"id": "req_4", "status": "satisfied", "reason": "No TV is present."},
                {"id": "req_5", "status": "satisfied", "reason": "The bed remains preserved."},
            ],
            "issues": [
                {
                    "id": "issue_req_2",
                    "source": "feedback_model",
                    "category": "requirement_status",
                    "severity": "high",
                    "requirement_id": "req_2",
                    "is_blocking": True,
                    "subject_ids": ["armchair_1"],
                    "object_ids": ["window_1"],
                    "message": "The reading corner near the window is still incomplete.",
                    "failed_checks": ["reading corner near the window is incomplete"],
                    "metrics": {},
                    "repair_hint": "Add the remaining reading corner furniture closer to the window.",
                },
                {
                    "id": "issue_req_3",
                    "source": "feedback_model",
                    "category": "style",
                    "severity": "low",
                    "requirement_id": "req_3",
                    "is_blocking": False,
                    "subject_ids": [],
                    "object_ids": [],
                    "message": "The room still lacks clear warm modern styling.",
                    "failed_checks": ["warm modern style is still weak"],
                    "metrics": {},
                    "repair_hint": "Use warmer and more modern supporting furniture in later edits.",
                }
            ],
            "suggested_next_focus_requirement_id": "req_2",
            "should_terminate": False,
            "terminate_reason": "A hard requirement is still unsatisfied.",
        },
    },
    # 中文注释：示例 2 展示当前 focus requirement 已满足后，issues 可为空并允许结束。
    {
        "feedback_input": {
            "original_request": "Create a study with one desk, one office chair, and one bookshelf.",
            "room_type": "studyroom",
            "turn_index": 3,
            "current_focus_requirement_id": "req_3",
            "requirements": [
                {"id": "req_1", "type": "hard", "text": "include one desk", "priority": 0},
                {"id": "req_2", "type": "hard", "text": "include one office chair", "priority": 1},
                {"id": "req_3", "type": "hard", "text": "include one bookshelf", "priority": 1},
            ],
            "recent_actions": [
                {
                    "turn_index": 3,
                    "action": "add_object x1",
                    "changed_ids": ["bookshelf_1"],
                    "result": "success",
                }
            ],
            "last_tool_calls": [
                {
                    "name": "add_object",
                    "arguments": {
                        "object_description": "bookshelf",
                        "position": [0.2, 0.0, 0.1],
                        "rotation": [0.0, 0.0, 0.0, 1.0],
                        "size": [0.9, 1.9, 0.35],
                    },
                }
            ],
            "execution_result": {
                "success": True,
                "changed_ids": ["bookshelf_1"],
                "failed_reasons": [],
            },
            "scene_summary": {
                "anchor_objects": ["desk_1"],
                "summary": [
                    "desk_1 is treated as a scene anchor",
                    "the new bookshelf is very close to the desk",
                ],
            },
            "render_artifact": {
                "render_ok": True,
                "is_placeholder": False,
                "merged_image_path": "<runtime image path>",
            },
            "current_scene": {
                "room_bounds": {
                    "bounds_bottom": [[-2.5, 0.0, 2.0], [2.5, 0.0, 2.0], [2.5, 0.0, -2.0], [-2.5, 0.0, -2.0]],
                    "bounds_top": [[-2.5, 2.6, 2.0], [2.5, 2.6, 2.0], [2.5, 2.6, -2.0], [-2.5, 2.6, -2.0]],
                },
                "objects": [
                    {"uid": "desk_1", "desc": "desk", "pos": [0.0, 0.0, -0.6], "rot": [0.0, 0.0, 0.0, 1.0], "size": [1.4, 0.75, 0.7]},
                    {"uid": "chair_1", "desc": "office chair", "pos": [0.0, 0.0, -1.1], "rot": [0.0, 0.0, 0.0, 1.0], "size": [0.6, 1.0, 0.6]},
                    {"uid": "bookshelf_1", "desc": "bookshelf", "pos": [0.2, 0.0, 0.1], "rot": [0.0, 0.0, 0.0, 1.0], "size": [0.9, 1.9, 0.35]},
                ],
            },
        },
        "feedback": {
            "requirement_status": [
                {"id": "req_1", "status": "satisfied", "reason": "A desk is present."},
                {"id": "req_2", "status": "satisfied", "reason": "An office chair is present."},
                {"id": "req_3", "status": "satisfied", "reason": "A bookshelf is present."},
            ],
            "issues": [],
            "suggested_next_focus_requirement_id": "",
            "should_terminate": True,
            "terminate_reason": "All hard requirements are satisfied and no blocking issue remains.",
        },
    },
    # 中文注释：示例 3 展示没有当前 focus requirement 且全部 hard 满足时允许 terminate。
    {
        "feedback_input": {
            "original_request": "Create a dining room with one round dining table and four dining chairs.",
            "room_type": "diningroom",
            "turn_index": 4,
            "current_focus_requirement_id": "",
            "requirements": [
                {"id": "req_1", "type": "hard", "text": "include one round dining table", "priority": 0},
                {"id": "req_2", "type": "hard", "text": "include four dining chairs", "priority": 1},
            ],
            "recent_actions": [
                {
                    "turn_index": 2,
                    "action": "add_object x5",
                    "changed_ids": ["table_1", "chair_1", "chair_2", "chair_3", "chair_4"],
                    "result": "success",
                }
            ],
            "last_tool_calls": [
                {"name": "terminate", "arguments": {"reason": "the dining set is already complete"}}
            ],
            "execution_result": {
                "success": True,
                "changed_ids": [],
                "failed_reasons": [],
            },
            "scene_summary": {
                "anchor_objects": ["table_1"],
                "summary": [
                    "table_1 is treated as a scene anchor",
                    "the dining set looks complete and balanced",
                ],
            },
            "render_artifact": {
                "render_ok": True,
                "is_placeholder": False,
                "merged_image_path": "<runtime image path>",
            },
            "current_scene": {
                "room_bounds": {
                    "bounds_bottom": [[-3.0, 0.0, 2.5], [3.0, 0.0, 2.5], [3.0, 0.0, -2.5], [-3.0, 0.0, -2.5]],
                    "bounds_top": [[-3.0, 2.6, 2.5], [3.0, 2.6, 2.5], [3.0, 2.6, -2.5], [-3.0, 2.6, -2.5]],
                },
                "objects": [
                    {"uid": "table_1", "desc": "round dining table", "pos": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0, 1.0], "size": [1.3, 0.75, 1.3]},
                    {"uid": "chair_1", "desc": "dining chair", "pos": [0.0, 0.0, 1.0], "rot": [0.0, 0.0, 0.0, 1.0], "size": [0.5, 0.95, 0.5]},
                    {"uid": "chair_2", "desc": "dining chair", "pos": [1.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0, 1.0], "size": [0.5, 0.95, 0.5]},
                    {"uid": "chair_3", "desc": "dining chair", "pos": [0.0, 0.0, -1.0], "rot": [0.0, 0.0, 0.0, 1.0], "size": [0.5, 0.95, 0.5]},
                    {"uid": "chair_4", "desc": "dining chair", "pos": [-1.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0, 1.0], "size": [0.5, 0.95, 0.5]},
                ],
            },
        },
        "feedback": {
            "requirement_status": [
                {"id": "req_1", "status": "satisfied", "reason": "A round dining table is present."},
                {"id": "req_2", "status": "satisfied", "reason": "Four dining chairs are present."},
            ],
            "issues": [],
            "suggested_next_focus_requirement_id": "",
            "should_terminate": True,
            "terminate_reason": "All hard requirements are satisfied and there is no major issue.",
        },
    },
]


def get_default_feedback_examples() -> list[dict[str, Any]]:
    return copy.deepcopy(FEEDBACK_FEW_SHOT_EXAMPLES)


def build_feedback_messages(
    feedback_input: dict[str, Any],
    image_data_url: str = "",
    system_prompt: str = FEEDBACK_SYSTEM_PROMPT,
    few_shot_examples: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for example in few_shot_examples or []:
        messages.append(
            {
                "role": "user",
                "content": _format_feedback_user_message(example["feedback_input"]),
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(example["feedback"], ensure_ascii=False, indent=2),
            }
        )

    runtime_text = _format_feedback_user_message(feedback_input)
    if image_data_url:
        runtime_content: Any = [
            {"type": "text", "text": runtime_text},
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ]
    else:
        runtime_content = runtime_text

    messages.append({"role": "user", "content": runtime_content})
    return messages


def _format_feedback_user_message(feedback_input: dict[str, Any]) -> str:
    return (
        "Evaluate the latest scene-editing result.\n"
        "Return exactly one JSON object and nothing else.\n\n"
        "Feedback input:\n"
        f"{json.dumps(feedback_input, ensure_ascii=False, indent=2)}"
    )
