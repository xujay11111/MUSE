from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .schemas import AssetSelectionResult, AssetSource, UnresolvedAsset


_PLACEHOLDER_IDS = {"", "<NEED_RETRIEVAL>", "<NEED_RETRIVEAL>"}


@dataclass(slots=True)
class AssetSelectorConfig:
    asset_source: AssetSource = "3d-future"
    asset_retrieval_module: Any | None = None
    objaverse_retriever: Any | None = None
    unified_retriever: Any | None = None
    greedy: bool = True
    objaverse_threshold: float = 25.0
    objaverse_top_k: int = 8
    download_objaverse_glbs: bool = True
    unified_top_k: int = 20


class APIAssetSelector:
    """Resolve concrete asset ids after semantic scene editing."""

    def __init__(self, config: AssetSelectorConfig | None = None):
        self.config = config or AssetSelectorConfig()

    def resolve_scene_assets(
        self,
        scene: dict[str, Any],
        asset_source: AssetSource | None = None,
    ) -> AssetSelectionResult:
        source = asset_source or self.config.asset_source
        initial_scene = deepcopy(scene)
        candidates_before = _collect_unresolved_objects(initial_scene)

        if not candidates_before:
            return AssetSelectionResult(
                resolved_scene=initial_scene,
                asset_source=source,
                attempted_count=0,
                resolved_count=0,
                unresolved_assets=[],
                errors=[],
            )

        errors: list[str] = []
        resolved_scene = deepcopy(initial_scene)

        if source == "3d-future":
            resolved_scene = self._run_3d_future(resolved_scene, errors)
        elif source == "objaverse":
            resolved_scene = self._run_objaverse(resolved_scene, errors)
        elif source == "auto":
            resolved_scene = self._run_auto(resolved_scene, errors)
        elif source == "unified":
            resolved_scene = self._run_unified(resolved_scene, errors)
        else:
            errors.append(f"Unsupported asset_source: {source}")

        objects_after = _collect_scene_objects(resolved_scene)
        unresolved_assets: list[UnresolvedAsset] = []

        for object_path, obj_before in candidates_before.items():
            obj_after = objects_after.get(object_path)
            if obj_after is None:
                unresolved_assets.append(
                    UnresolvedAsset(
                        object_path=object_path,
                        description=_get_object_description(obj_before),
                        reason="object disappeared during asset selection",
                    )
                )
                continue
            if _needs_asset_selection(obj_after):
                unresolved_assets.append(
                    UnresolvedAsset(
                        object_path=object_path,
                        description=_get_object_description(obj_after),
                        reason="still missing asset id after asset selection",
                    )
                )

        attempted_count = len(candidates_before)
        resolved_count = attempted_count - len(unresolved_assets)
        return AssetSelectionResult(
            resolved_scene=resolved_scene,
            asset_source=source,
            attempted_count=attempted_count,
            resolved_count=resolved_count,
            unresolved_assets=unresolved_assets,
            errors=errors,
        )

    def _run_auto(self, scene: dict[str, Any], errors: list[str]) -> dict[str, Any]:
        resolved_scene = scene

        if self.config.asset_retrieval_module is not None:
            resolved_scene = self._run_3d_future(resolved_scene, errors)
        else:
            errors.append("3d-future asset retrieval module is not configured")

        if _collect_unresolved_objects(resolved_scene) and self.config.objaverse_retriever is not None:
            resolved_scene = self._run_objaverse(resolved_scene, errors)
        elif _collect_unresolved_objects(resolved_scene) and self.config.objaverse_retriever is None:
            errors.append("objaverse retriever is not configured")

        return resolved_scene

    def _run_3d_future(self, scene: dict[str, Any], errors: list[str]) -> dict[str, Any]:
        module = self.config.asset_retrieval_module
        if module is None:
            errors.append("3d-future asset retrieval module is not configured")
            return scene

        try:
            return module.sample_all_assets(scene, is_greedy_sampling=self.config.greedy)
        except TypeError:
            try:
                return module.sample_all_assets(scene)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"3d-future asset selection failed: {exc}")
                return scene
        except Exception as exc:  # noqa: BLE001
            errors.append(f"3d-future asset selection failed: {exc}")
            return scene

    def _run_objaverse(self, scene: dict[str, Any], errors: list[str]) -> dict[str, Any]:
        retriever = self.config.objaverse_retriever
        if retriever is None:
            errors.append("objaverse retriever is not configured")
            return scene

        try:
            return retriever.sample_all_assets(
                scene,
                is_greedy_sampling=self.config.greedy,
                threshold=self.config.objaverse_threshold,
                top_k=self.config.objaverse_top_k,
                download_glbs=self.config.download_objaverse_glbs,
            )
        except TypeError:
            try:
                return retriever.sample_all_assets(scene, is_greedy_sampling=self.config.greedy)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"objaverse asset selection failed: {exc}")
                return scene
        except Exception as exc:  # noqa: BLE001
            errors.append(f"objaverse asset selection failed: {exc}")
            return scene

    def _run_unified(self, scene: dict[str, Any], errors: list[str]) -> dict[str, Any]:
        retriever = self.config.unified_retriever
        if retriever is None:
            errors.append("unified asset retriever is not configured")
            return scene

        try:
            return retriever.sample_all_assets(
                scene,
                is_greedy_sampling=self.config.greedy,
                top_k=self.config.unified_top_k,
            )
        except TypeError:
            try:
                return retriever.sample_all_assets(scene, is_greedy_sampling=self.config.greedy)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"unified asset selection failed: {exc}")
                return scene
        except Exception as exc:  # noqa: BLE001
            errors.append(f"unified asset selection failed: {exc}")
            return scene


def _collect_unresolved_objects(scene: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        object_path: obj
        for object_path, obj in _collect_scene_objects(scene).items()
        if _needs_asset_selection(obj)
    }


def _collect_scene_objects(scene: dict[str, Any]) -> dict[str, dict[str, Any]]:
    objects: dict[str, dict[str, Any]] = {}
    if "groups" in scene:
        for group_idx, group in enumerate(scene.get("groups", [])):
            for obj_idx, obj in enumerate(group.get("objects", [])):
                objects[f"groups[{group_idx}].objects[{obj_idx}]"] = obj
        return objects

    for obj_idx, obj in enumerate(scene.get("objects", [])):
        objects[f"objects[{obj_idx}]"] = obj
    return objects


def _needs_asset_selection(obj: dict[str, Any]) -> bool:
    asset_source = str(obj.get("asset_source") or "").strip().lower()
    jid = obj.get("jid")
    legacy_uid = obj.get("uid")

    has_valid_jid = isinstance(jid, str) and jid not in _PLACEHOLDER_IDS
    has_legacy_objaverse_uid = (
        asset_source == "objaverse"
        and isinstance(legacy_uid, str)
        and legacy_uid not in _PLACEHOLDER_IDS
    )

    if has_valid_jid:
        return False
    if has_legacy_objaverse_uid:
        return False
    return True


def _get_object_description(obj: dict[str, Any]) -> str:
    description = obj.get("desc")
    if isinstance(description, str) and description:
        return description
    return "unknown object"
