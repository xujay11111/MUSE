from __future__ import annotations

import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw

from utils.blender_wrapper import render_scene_blender_external
from utils.image_merger import merge_rendered_views_with_annotations
from utils.path_config import PathConfig

from .schemas import RenderArtifact
from .surface_agent import ensure_room_surfaces


_RENDER_LOCK = threading.Lock()


@dataclass(slots=True)
class RendererConfig:
    output_root: str = "./viga_render_output"
    enable_visualization: bool = False
    fast_mode: bool = True
    export_final_scene_glb: bool = os.environ.get("VIGA_EXPORT_FINAL_SCENE_GLB", "1") == "1"
    render_fn: Callable[[dict[str, Any], str, str, bool, bool, bool], str | None] | None = None


class APIRenderer:
    """Render scenes to top/diag/merged images for feedback."""

    def __init__(self, config: RendererConfig | None = None):
        self.config = config or RendererConfig()

    def render_scene(
        self,
        scene: dict[str, Any],
        turn_index: int,
    ) -> RenderArtifact:
        scene = ensure_room_surfaces(scene)
        output_dir = Path(self.config.output_root) / f"turn_{turn_index}"
        if output_dir.exists():
            shutil.rmtree(output_dir, ignore_errors=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        scene_id = f"scene_turn_{turn_index}"
        temp_render_dir = output_dir / "raw"
        temp_render_dir.mkdir(parents=True, exist_ok=True)

        top_path = temp_render_dir / "top" / "frame.png"
        diag_path = temp_render_dir / "diag" / "frame.png"
        merged_path = output_dir / "merged.png"

        try:
            with _RENDER_LOCK:
                render_fn = self.config.render_fn or _default_render_fn
                render_result = render_fn(
                    scene,
                    str(temp_render_dir),
                    scene_id,
                    self.config.enable_visualization,
                    self.config.fast_mode,
                    False,
                )

            if render_result:
                candidate_dir = Path(render_result)
                if candidate_dir.exists():
                    temp_render_dir = candidate_dir
                    top_path = temp_render_dir / "top" / "frame.png"
                    diag_path = temp_render_dir / "diag" / "frame.png"

            if top_path.exists() and diag_path.exists():
                debug_top = output_dir / "top.png"
                debug_diag = output_dir / "diag.png"
                shutil.copy2(top_path, debug_top)
                shutil.copy2(diag_path, debug_diag)

                if _looks_like_placeholder_views(top_path, diag_path):
                    placeholder_path = _create_placeholder_image(
                        output_dir=output_dir,
                        turn_index=turn_index,
                        object_count=_count_objects(scene),
                    )
                    return RenderArtifact(
                        render_ok=False,
                        merged_image_path=str(placeholder_path),
                        output_dir=str(output_dir),
                        top_image_path=str(debug_top),
                        diag_image_path=str(debug_diag),
                        glb_path="",
                        is_placeholder=True,
                        error_message="renderer wrapper returned placeholder top/diag views",
                    )

                merge_rendered_views_with_annotations(top_path, diag_path, merged_path)
                return RenderArtifact(
                    render_ok=True,
                    merged_image_path=str(merged_path),
                    output_dir=str(output_dir),
                    top_image_path=str(debug_top),
                    diag_image_path=str(debug_diag),
                    glb_path="",
                    is_placeholder=False,
                    error_message="",
                )

            placeholder_path = _create_placeholder_image(
                output_dir=output_dir,
                turn_index=turn_index,
                object_count=_count_objects(scene),
            )
            return RenderArtifact(
                render_ok=False,
                merged_image_path=str(placeholder_path),
                output_dir=str(output_dir),
                top_image_path="",
                diag_image_path="",
                glb_path="",
                is_placeholder=True,
                error_message="top/diag render images were not produced",
            )

        except Exception as exc:  # noqa: BLE001
            placeholder_path = _create_placeholder_image(
                output_dir=output_dir,
                turn_index=turn_index,
                object_count=_count_objects(scene),
            )
            return RenderArtifact(
                render_ok=False,
                merged_image_path=str(placeholder_path),
                output_dir=str(output_dir),
                top_image_path="",
                diag_image_path="",
                glb_path="",
                is_placeholder=True,
                error_message=str(exc),
            )

    def export_scene_glb(
        self,
        scene: dict[str, Any],
        scene_name: str = "final_scene",
    ) -> str:
        if not self.config.export_final_scene_glb:
            return ""

        scene = ensure_room_surfaces(scene)
        export_dir = Path(self.config.output_root) / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        raw_glb_path = export_dir / f"{scene_name}.glb"

        try:
            with _RENDER_LOCK:
                render_fn = self.config.render_fn or _default_render_fn
                render_fn(
                    scene,
                    str(export_dir),
                    scene_name,
                    self.config.enable_visualization,
                    self.config.fast_mode,
                    True,
                )
        except Exception:  # noqa: BLE001
            return ""

        if raw_glb_path.exists():
            return str(raw_glb_path)
        return ""


def _default_render_fn(
    scene: dict[str, Any],
    output_dir: str,
    scene_id: str,
    enable_visualization: bool,
    fast_mode: bool,
    export_scene_glb: bool,
) -> str | None:
    if not _ensure_render_environment():
        return None
    return render_scene_blender_external(
        scene,
        output_dir,
        scene_id=scene_id,
        enable_visualization=enable_visualization,
        fast_mode=fast_mode,
        export_glb=export_scene_glb,
    )


def _count_objects(scene: dict[str, Any]) -> int:
    if "groups" in scene:
        return sum(len(group.get("objects", [])) for group in scene.get("groups", []))
    return len(scene.get("objects", []))


def _create_placeholder_image(
    output_dir: Path,
    turn_index: int,
    object_count: int,
) -> Path:
    placeholder_path = output_dir / "placeholder.png"
    image = Image.new("RGB", (1024, 512), color="lightgray")
    draw = ImageDraw.Draw(image)
    text = (
        f"Turn {turn_index}\n"
        f"Objects: {object_count}\n"
        "Placeholder Render"
    )
    draw.text((48, 180), text, fill="black")
    image.save(placeholder_path)
    return placeholder_path


def _looks_like_placeholder_views(top_path: Path, diag_path: Path) -> bool:
    try:
        top_image = Image.open(top_path)
        diag_image = Image.open(diag_path)
        return top_image.mode != "RGBA" or diag_image.mode != "RGBA"
    except Exception:  # noqa: BLE001
        return False


def _ensure_render_environment() -> bool:
    config = PathConfig.get_instance()

    blender_candidates = [
        os.environ.get("BLENDER_EXECUTABLE", ""),
        config.blender_executable or "",
        str(Path.home() / ".local" / "blender" / "blender-4.0.2-linux-x64" / "blender"),
        str(Path.home() / ".local" / "bin" / "blender"),
    ]
    blender_executable = next(
        (candidate for candidate in blender_candidates if candidate and Path(candidate).exists()),
        "",
    )
    if blender_executable:
        os.environ["BLENDER_EXECUTABLE"] = blender_executable
    else:
        return False

    future_asset_candidates = [
        os.environ.get("PTH_3DFUTURE_ASSETS", ""),
        config.future3d_models_dir or "",
    ]
    future_assets_path = next(
        (candidate for candidate in future_asset_candidates if candidate and Path(candidate).exists()),
        "",
    )
    if future_assets_path:
        os.environ["PTH_3DFUTURE_ASSETS"] = future_assets_path

    return True
