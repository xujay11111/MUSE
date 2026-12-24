from __future__ import annotations

from muse.scene_formats import convert_flat_to_grouped, convert_grouped_to_flat


def test_convert_flat_to_grouped_preserves_room_and_objects() -> None:
    flat_scene = {
        "room_type": "studyroom",
        "room_id": "study_001",
        "bounds_top": [[0, 2.8, 0]],
        "bounds_bottom": [[0, 0.0, 0]],
        "objects": [{"uid": "desk_1"}, {"uid": "chair_1"}],
    }

    grouped = convert_flat_to_grouped(flat_scene)

    assert grouped["room_type"] == "studyroom"
    assert grouped["room_id"] == "study_001"
    assert grouped["room_envelope"]["bounds_top"] == [[0, 2.8, 0]]
    assert [obj["uid"] for obj in grouped["groups"][0]["objects"]] == ["desk_1", "chair_1"]


def test_convert_grouped_to_flat_collects_all_objects() -> None:
    grouped_scene = {
        "room_type": "office",
        "room_id": "office_001",
        "room_envelope": {
            "bounds_top": [[0, 3.0, 0]],
            "bounds_bottom": [[0, 0.0, 0]],
        },
        "groups": [
            {"objects": [{"uid": "desk_1"}]},
            {"objects": [{"uid": "bookshelf_1"}]},
        ],
    }

    flat = convert_grouped_to_flat(grouped_scene)

    assert flat["room_type"] == "office"
    assert flat["bounds_bottom"] == [[0, 0.0, 0]]
    assert [obj["uid"] for obj in flat["objects"]] == ["desk_1", "bookshelf_1"]

