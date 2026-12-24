from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


SceneGraphNodeType = Literal["object", "wall", "window", "door", "zone", "group"]
SceneGraphEdgeRelation = Literal[
    "on_top_of",
    "under_support",
    "near",
    "far",
    "left_of",
    "right_of",
    "front_of",
    "behind",
    "against_wall",
    "parallel_to",
]
SceneGraphSourceType = Literal["scene", "rule", "placement", "execution", "inferred"]
SceneGraphDependencyType = Literal[
    "support_dependency",
    "anchor_dependency",
    "motif_dependency",
    "wall_dependency",
]
DependencyStrength = Literal["weak", "medium", "strong"]


@dataclass(slots=True)
class SceneGraphNode:
    id: str
    node_type: SceneGraphNodeType
    label: str
    canonical_type: str = ""
    role_tags: list[str] = field(default_factory=list)
    pos: list[float] = field(default_factory=list)
    rot: list[float] = field(default_factory=list)
    size: list[float] = field(default_factory=list)
    source: SceneGraphSourceType = "scene"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SceneGraphEdge:
    source: str
    target: str
    relation: SceneGraphEdgeRelation
    source_type: SceneGraphSourceType = "rule"
    confidence: float = 1.0
    qualifiers: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SceneGraphDependency:
    source: str
    target: str
    dependency_type: SceneGraphDependencyType
    strength: DependencyStrength = "medium"
    source_type: SceneGraphSourceType = "inferred"
    qualifiers: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SceneGraphGroup:
    group_id: str
    group_type: str
    members: list[str] = field(default_factory=list)
    pattern: str = ""
    anchor_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SceneGraphSnapshot:
    scene_id: str
    version: int = 0
    last_updated_turn: int = 0
    room_type: str = ""
    nodes: list[SceneGraphNode] = field(default_factory=list)
    edges: list[SceneGraphEdge] = field(default_factory=list)
    dependencies: list[SceneGraphDependency] = field(default_factory=list)
    anchors: list[str] = field(default_factory=list)
    groups: list[SceneGraphGroup] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "version": self.version,
            "last_updated_turn": self.last_updated_turn,
            "room_type": self.room_type,
            "nodes": [item.to_dict() for item in self.nodes],
            "edges": [item.to_dict() for item in self.edges],
            "dependencies": [item.to_dict() for item in self.dependencies],
            "anchors": list(self.anchors),
            "groups": [item.to_dict() for item in self.groups],
            "diagnostics": list(self.diagnostics),
            "metadata": dict(self.metadata),
        }
