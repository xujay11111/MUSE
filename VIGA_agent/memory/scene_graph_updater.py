from __future__ import annotations

from copy import deepcopy
from typing import Any

from ..schemas import ExecutionResult
from .scene_graph_builder import SceneGraphBuilder, SceneGraphBuilderConfig
from .scene_graph_schema import SceneGraphSnapshot


class SceneGraphUpdater:
    def __init__(self, config: SceneGraphBuilderConfig | None = None) -> None:
        self.builder = SceneGraphBuilder(config)

    def initialize(
        self,
        scene: dict[str, Any],
        *,
        room_type: str = "",
        scene_id: str = "",
    ) -> SceneGraphSnapshot:
        return self.builder.build(
            deepcopy(scene),
            room_type=room_type,
            scene_id=scene_id,
            version=0,
            last_updated_turn=0,
            metadata={"update_mode": "initialize"},
        )

    def update(
        self,
        previous_graph: SceneGraphSnapshot,
        scene: dict[str, Any],
        *,
        room_type: str = "",
        turn_index: int = 0,
        execution_result: ExecutionResult | None = None,
    ) -> SceneGraphSnapshot:
        metadata = {
            "update_mode": "rebuild_from_scene",
            "previous_version": previous_graph.version,
            "previous_scene_id": previous_graph.scene_id,
        }
        if execution_result is not None:
            metadata["changed_ids"] = list(execution_result.changed_ids)
            metadata["execution_success"] = bool(execution_result.success)
        graph = self.builder.build(
            deepcopy(scene),
            room_type=room_type or previous_graph.room_type,
            scene_id=previous_graph.scene_id,
            version=previous_graph.version + 1,
            last_updated_turn=turn_index,
            metadata=metadata,
        )
        if execution_result is not None and execution_result.changed_ids:
            graph.diagnostics.append(
                "changed ids from execution result: " + ", ".join(execution_result.changed_ids)
            )
        return graph
