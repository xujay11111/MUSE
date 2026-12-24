from __future__ import annotations

from collections import Counter
from typing import Any

from .scene_graph_schema import SceneGraphSnapshot


def summarize_scene_graph(graph: SceneGraphSnapshot) -> dict[str, Any]:
    relation_counts = Counter(edge.relation for edge in graph.edges)
    dependency_counts = Counter(item.dependency_type for item in graph.dependencies)
    anchor_labels = [
        node.label
        for node in graph.nodes
        if node.id in set(graph.anchors)
    ]
    motif_patterns = [group.pattern for group in graph.groups if group.pattern]

    salient_relations: list[str] = []
    for edge in graph.edges[:8]:
        salient_relations.append(f"{edge.source} {edge.relation} {edge.target}")

    return {
        "scene_id": graph.scene_id,
        "version": graph.version,
        "last_updated_turn": graph.last_updated_turn,
        "room_type": graph.room_type,
        "num_nodes": len(graph.nodes),
        "num_object_nodes": sum(1 for node in graph.nodes if node.node_type in {"object", "window", "door"}),
        "num_edges": len(graph.edges),
        "num_dependencies": len(graph.dependencies),
        "anchors": list(graph.anchors),
        "anchor_labels": anchor_labels,
        "relation_counts": dict(relation_counts),
        "dependency_counts": dict(dependency_counts),
        "motif_patterns": motif_patterns,
        "salient_relations": salient_relations,
        "diagnostics": list(graph.diagnostics),
    }
