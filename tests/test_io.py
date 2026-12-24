from __future__ import annotations

from muse.io import ensure_dir, load_json, save_text, write_json


def test_io_helpers_round_trip(tmp_path) -> None:
    output_dir = ensure_dir(tmp_path / "artifacts")
    json_path = write_json(output_dir / "scene.json", {"room_type": "studyroom"})
    text_path = save_text(output_dir / "prompt.txt", "Create a study.")

    assert json_path.is_file()
    assert text_path.read_text(encoding="utf-8") == "Create a study."
    assert load_json(json_path)["room_type"] == "studyroom"

