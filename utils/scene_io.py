import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union


ConversationTurn = Tuple[str, str]
PathLike = Union[str, Path]


def ensure_output_dir(output_dir: PathLike) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def build_prompt_output_dir(output_base_dir: PathLike, prompt_idx: int) -> Path:
    output_dir = Path(output_base_dir) / f"prompt_{prompt_idx}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def load_scene_json(scene_path: PathLike) -> Dict[str, Any]:
    with open(scene_path, 'r', encoding='utf-8') as file_obj:
        return json.load(file_obj)


def save_prompt_text(output_dir: PathLike, prompt_text: str) -> Path:
    output_path = ensure_output_dir(output_dir)
    prompt_file = output_path / "prompt.txt"
    with open(prompt_file, 'w', encoding='utf-8') as file_obj:
        file_obj.write(prompt_text)
    return prompt_file


def save_response_text(output_dir: PathLike, iteration: int, response_text: str) -> Path:
    output_path = ensure_output_dir(output_dir)
    response_file = output_path / f"response_iter_{iteration}.txt"
    with open(response_file, 'w', encoding='utf-8') as file_obj:
        file_obj.write(response_text)
    return response_file


def save_scene_json(
    output_dir: PathLike,
    iteration: int,
    scene_data: Dict[str, Any],
    is_final: bool = False,
) -> Path:
    output_path = ensure_output_dir(output_dir)
    suffix = "_final" if is_final else ""
    scene_file = output_path / f"scene_iter_{iteration}{suffix}.json"
    with open(scene_file, 'w', encoding='utf-8') as file_obj:
        json.dump(scene_data, file_obj, indent=2, ensure_ascii=False)
    return scene_file


def save_conversation_history(
    output_dir: PathLike,
    conversation_history: Sequence[ConversationTurn],
) -> Optional[Path]:
    if not conversation_history:
        return None

    output_path = ensure_output_dir(output_dir)
    history_file = output_path / "conversation_history.txt"
    with open(history_file, 'w', encoding='utf-8') as file_obj:
        for i, (user_msg, assistant_msg) in enumerate(conversation_history, 1):
            file_obj.write(f"=== Iteration {i} ===\n")
            file_obj.write(f"User: {user_msg}\n\n")
            file_obj.write(f"Assistant: {assistant_msg}\n\n")
            file_obj.write("-" * 80 + "\n\n")
    return history_file
