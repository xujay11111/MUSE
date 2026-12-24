from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


_CANVAS_WIDTH = 1600
_CANVAS_HEIGHT = 1200
_PLAN_LEFT = 80
_PLAN_TOP = 80
_PLAN_SIZE = 980
_LEGEND_LEFT = 1100
_LEGEND_TOP = 90
_LEGEND_LINE_HEIGHT = 28
_COLOR_CYCLE = (
    "#4E79A7",
    "#F28E2B",
    "#E15759",
    "#76B7B2",
    "#59A14F",
    "#EDC948",
    "#B07AA1",
    "#FF9DA7",
    "#9C755F",
    "#BAB0AC",
)


def write_closed_loop_debug_bundle(output_root: Path, payload: dict[str, Any]) -> None:
    debug_root = output_root / "debug"
    result = payload.get("result", {})

    meta_payload = {
        "case": payload.get("case", ""),
        "mode": payload.get("mode", ""),
        "run_time_sec": payload.get("run_time_sec", 0),
        "initial_scene_source": payload.get("initial_scene_source", ""),
        "status": result.get("status", ""),
        "stop_reason": result.get("stop_reason", ""),
    }
    _write_json(debug_root / "meta.json", meta_payload)
    _write_json(debug_root / "design_brief.json", result.get("design_brief", {}))
    _write_json(debug_root / "initial_scene.json", result.get("initial_scene", {}))
    _write_json(debug_root / "initial_working_memory.json", result.get("initial_working_memory", {}))
    _write_json(debug_root / "initial_feedback.json", result.get("initial_feedback", {}))
    _write_json(debug_root / "initial_render_artifact.json", result.get("initial_render_artifact", {}))
    if result.get("initial_asset_selection_result") is not None:
        _write_json(
            debug_root / "initial_asset_selection_result.json",
            result.get("initial_asset_selection_result"),
        )
    _write_json(debug_root / "final_scene.json", result.get("final_scene", {}))
    _write_json(debug_root / "final_working_memory.json", result.get("final_working_memory", {}))
    _write_json(debug_root / "final_feedback.json", result.get("final_feedback", {}))

    final_render_artifact = _resolve_final_render_artifact(result)
    _write_json(debug_root / "final_render_artifact.json", final_render_artifact)

    for turn in result.get("turns", []):
        turn_index = int(turn.get("turn_index", 0))
        turn_root = debug_root / "turns" / f"turn_{turn_index:02d}"
        _write_json(turn_root / "planner_tool_calls.json", turn.get("planner_tool_calls", []))
        _write_json(turn_root / "executor_run_result.json", turn.get("executor_run_result", {}))
        _write_json(turn_root / "render_artifact.json", turn.get("render_artifact", {}))
        _write_json(turn_root / "feedback.json", turn.get("feedback", {}))
        _write_json(turn_root / "working_memory_before.json", turn.get("working_memory_before", {}))
        _write_json(turn_root / "working_memory_after.json", turn.get("working_memory_after", {}))

    final_scene = result.get("final_scene", {})
    plan_payload = _build_scene_plan_payload(final_scene)
    _write_json(debug_root / "final_scene_plan.json", plan_payload)
    _render_scene_plan_image(debug_root / "final_scene_plan.png", plan_payload)

    turn_summary_payload = _build_turn_summary_payload(result)
    _write_json(debug_root / "turn_summary.json", turn_summary_payload)

    final_issues_payload = _build_final_issues_payload(result, final_render_artifact, plan_payload)
    _write_json(debug_root / "final_scene_issues.json", final_issues_payload)

    final_summary_payload = _build_final_summary_payload(
        payload=payload,
        result=result,
        final_render_artifact=final_render_artifact,
        turn_summary_payload=turn_summary_payload,
        final_issues_payload=final_issues_payload,
    )
    _write_json(debug_root / "final_summary.json", final_summary_payload)
    (debug_root / "final_summary.md").write_text(
        _build_final_summary_markdown(final_summary_payload),
        encoding="utf-8",
    )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _resolve_final_render_artifact(result: dict[str, Any]) -> dict[str, Any]:
    turns = result.get("turns", [])
    if turns:
        return dict(turns[-1].get("render_artifact", {}))
    return dict(result.get("initial_render_artifact", {}))


def _build_scene_plan_payload(scene: dict[str, Any]) -> dict[str, Any]:
    room_polygon = _extract_room_polygon(scene)
    objects = _extract_objects(scene)
    object_layouts: list[dict[str, Any]] = []
    for index, obj in enumerate(objects, start=1):
        layout = _build_object_layout(obj, room_polygon, index)
        if layout is not None:
            object_layouts.append(layout)
    return {
        "room_polygon_xz": room_polygon,
        "object_count": len(objects),
        "plotted_object_count": len(object_layouts),
        "oob_object_count": sum(1 for item in object_layouts if item["is_out_of_bounds"]),
        "objects": object_layouts,
    }


def _extract_room_polygon(scene: dict[str, Any]) -> list[list[float]]:
    floor = scene.get("floor")
    if isinstance(floor, dict) and isinstance(floor.get("polygon"), list):
        polygon = _extract_xz_points(floor.get("polygon"))
        if polygon:
            return polygon
    room_envelope = scene.get("room_envelope")
    if isinstance(room_envelope, dict):
        polygon = _extract_xz_points(room_envelope.get("bounds_bottom"))
        if polygon:
            return polygon
    return []


def _extract_xz_points(points: Any) -> list[list[float]]:
    if not isinstance(points, list):
        return []
    normalized: list[list[float]] = []
    for point in points:
        if not isinstance(point, list) or len(point) < 3:
            continue
        try:
            normalized.append([float(point[0]), float(point[2])])
        except (TypeError, ValueError):
            continue
    return normalized


def _extract_objects(scene: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(scene.get("groups"), list):
        grouped_objects: list[dict[str, Any]] = []
        for group in scene.get("groups", []):
            if isinstance(group, dict) and isinstance(group.get("objects"), list):
                grouped_objects.extend(
                    item for item in group.get("objects", []) if isinstance(item, dict)
                )
        if grouped_objects:
            return grouped_objects
    if isinstance(scene.get("objects"), list):
        return [item for item in scene.get("objects", []) if isinstance(item, dict)]
    return []


def _build_object_layout(
    obj: dict[str, Any],
    room_polygon: list[list[float]],
    index: int,
) -> dict[str, Any] | None:
    size = _normalize_float_list(obj.get("size"), 3)
    pos = _normalize_float_list(obj.get("pos"), 3)
    if len(size) != 3 or len(pos) != 3:
        return None
    yaw = _yaw_from_quaternion(obj.get("rot"))
    corners = _rectangle_corners(center_x=pos[0], center_z=pos[2], width=size[0], depth=size[2], yaw=yaw)
    is_oob = bool(room_polygon) and any(not _point_in_polygon(corner, room_polygon) for corner in corners)
    return {
        "index": index,
        "uid": str(obj.get("uid") or f"object_{index}"),
        "desc": str(obj.get("desc") or obj.get("description") or obj.get("name") or "").strip(),
        "position": pos,
        "size": size,
        "rotation_yaw_deg": round(math.degrees(yaw), 1),
        "corners_xz": [[round(point[0], 4), round(point[1], 4)] for point in corners],
        "is_out_of_bounds": is_oob,
    }


def _normalize_float_list(value: Any, expected_len: int) -> list[float]:
    if not isinstance(value, list) or len(value) < expected_len:
        return []
    normalized: list[float] = []
    for item in value[:expected_len]:
        try:
            normalized.append(float(item))
        except (TypeError, ValueError):
            return []
    return normalized


def _yaw_from_quaternion(value: Any) -> float:
    quaternion = _normalize_float_list(value, 4)
    if len(quaternion) != 4:
        return 0.0
    x, y, z, w = quaternion
    m00 = 1.0 - 2.0 * (y * y + z * z)
    m02 = 2.0 * (x * z + w * y)
    return math.atan2(m02, m00)


def _rectangle_corners(
    center_x: float,
    center_z: float,
    width: float,
    depth: float,
    yaw: float,
) -> list[tuple[float, float]]:
    half_w = width / 2.0
    half_d = depth / 2.0
    local_corners = [
        (-half_w, -half_d),
        (half_w, -half_d),
        (half_w, half_d),
        (-half_w, half_d),
    ]
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    rotated: list[tuple[float, float]] = []
    for local_x, local_z in local_corners:
        world_x = center_x + local_x * cos_yaw - local_z * sin_yaw
        world_z = center_z + local_x * sin_yaw + local_z * cos_yaw
        rotated.append((world_x, world_z))
    return rotated


def _point_in_polygon(point: tuple[float, float], polygon: list[list[float]]) -> bool:
    if len(polygon) < 3:
        return True
    x, y = point
    inside = False
    prev_x, prev_y = polygon[-1]
    for curr_x, curr_y in polygon:
        intersects = ((curr_y > y) != (prev_y > y)) and (
            x < (prev_x - curr_x) * (y - curr_y) / ((prev_y - curr_y) or 1e-9) + curr_x
        )
        if intersects:
            inside = not inside
        prev_x, prev_y = curr_x, curr_y
    return inside


def _render_scene_plan_image(path: Path, plan_payload: dict[str, Any]) -> None:
    room_polygon = plan_payload.get("room_polygon_xz", [])
    objects = plan_payload.get("objects", [])

    image = Image.new("RGB", (_CANVAS_WIDTH, _CANVAS_HEIGHT), color="white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, _CANVAS_WIDTH - 1, _CANVAS_HEIGHT - 1), outline="#D0D0D0", width=2)
    draw.text((_PLAN_LEFT, 28), "Final Scene Plan View", fill="black")
    draw.text((_LEGEND_LEFT, 28), "Objects", fill="black")

    world_bounds = _compute_world_bounds(room_polygon, objects)
    scale = _compute_scale(world_bounds)

    plan_rect = (
        _PLAN_LEFT,
        _PLAN_TOP,
        _PLAN_LEFT + _PLAN_SIZE,
        _PLAN_TOP + _PLAN_SIZE,
    )
    draw.rectangle(plan_rect, outline="#A0A0A0", width=2, fill="#FBFBFB")

    if room_polygon:
        draw.polygon(_map_polygon(room_polygon, world_bounds, scale), outline="#222222", fill="#EAEAEA")
    for idx, obj in enumerate(objects):
        polygon = _map_polygon(obj.get("corners_xz", []), world_bounds, scale)
        fill = _COLOR_CYCLE[idx % len(_COLOR_CYCLE)]
        outline = "#B00020" if obj.get("is_out_of_bounds") else "#222222"
        draw.polygon(polygon, fill=fill, outline=outline)
        center = _map_point(
            (obj["position"][0], obj["position"][2]),
            world_bounds,
            scale,
        )
        draw.ellipse((center[0] - 4, center[1] - 4, center[0] + 4, center[1] + 4), fill="black")
        draw.text((center[0] + 6, center[1] - 6), str(obj.get("index", idx + 1)), fill="black")

    summary_lines = [
        f"Objects: {plan_payload.get('plotted_object_count', 0)} / {plan_payload.get('object_count', 0)} plotted",
        f"OOB flagged: {plan_payload.get('oob_object_count', 0)}",
    ]
    for line_index, line in enumerate(summary_lines):
        draw.text((_PLAN_LEFT, _PLAN_TOP + _PLAN_SIZE + 18 + line_index * 20), line, fill="black")

    legend_y = _LEGEND_TOP
    for idx, obj in enumerate(objects[:34]):
        color = _COLOR_CYCLE[idx % len(_COLOR_CYCLE)]
        draw.rectangle((_LEGEND_LEFT, legend_y + 4, _LEGEND_LEFT + 18, legend_y + 22), fill=color, outline="black")
        label = f"{obj['index']:02d}. {obj['uid']}"
        if obj.get("is_out_of_bounds"):
            label += " [OOB]"
        draw.text((_LEGEND_LEFT + 28, legend_y), label, fill="black")
        desc = _truncate_text(obj.get("desc", ""), 58)
        draw.text((_LEGEND_LEFT + 28, legend_y + 14), desc, fill="#444444")
        legend_y += _LEGEND_LINE_HEIGHT * 2
        if legend_y > _CANVAS_HEIGHT - 36:
            break

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _compute_world_bounds(
    room_polygon: list[list[float]],
    objects: list[dict[str, Any]],
) -> tuple[float, float, float, float]:
    xs: list[float] = []
    zs: list[float] = []
    for point in room_polygon:
        if len(point) >= 2:
            xs.append(float(point[0]))
            zs.append(float(point[1]))
    for obj in objects:
        for point in obj.get("corners_xz", []):
            if len(point) >= 2:
                xs.append(float(point[0]))
                zs.append(float(point[1]))
    if not xs or not zs:
        return (-5.0, 5.0, -5.0, 5.0)
    min_x = min(xs)
    max_x = max(xs)
    min_z = min(zs)
    max_z = max(zs)
    padding_x = max(0.4, (max_x - min_x) * 0.08)
    padding_z = max(0.4, (max_z - min_z) * 0.08)
    return (
        min_x - padding_x,
        max_x + padding_x,
        min_z - padding_z,
        max_z + padding_z,
    )


def _compute_scale(world_bounds: tuple[float, float, float, float]) -> float:
    min_x, max_x, min_z, max_z = world_bounds
    span_x = max(max_x - min_x, 1e-6)
    span_z = max(max_z - min_z, 1e-6)
    return min((_PLAN_SIZE - 40) / span_x, (_PLAN_SIZE - 40) / span_z)


def _map_polygon(
    polygon: list[list[float]] | list[tuple[float, float]],
    world_bounds: tuple[float, float, float, float],
    scale: float,
) -> list[tuple[float, float]]:
    return [_map_point((float(point[0]), float(point[1])), world_bounds, scale) for point in polygon]


def _map_point(
    point: tuple[float, float],
    world_bounds: tuple[float, float, float, float],
    scale: float,
) -> tuple[float, float]:
    min_x, _max_x, min_z, max_z = world_bounds
    px = _PLAN_LEFT + 20 + (point[0] - min_x) * scale
    py = _PLAN_TOP + 20 + (max_z - point[1]) * scale
    return (px, py)


def _truncate_text(text: str, max_len: int) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= max_len:
        return normalized
    return normalized[: max_len - 3] + "..."


def _build_turn_summary_payload(result: dict[str, Any]) -> dict[str, Any]:
    requirement_map = {
        str(requirement.get("id")): requirement
        for requirement in result.get("design_brief", {}).get("requirements", [])
        if isinstance(requirement, dict)
    }
    turns_payload: list[dict[str, Any]] = []
    for turn in result.get("turns", []):
        turn_index = int(turn.get("turn_index", 0))
        working_memory_before = turn.get("working_memory_before", {})
        working_memory_after = turn.get("working_memory_after", {})
        focus_requirement_id = str(working_memory_before.get("current_focus_requirement_id") or "")
        requirement = requirement_map.get(focus_requirement_id, {})
        recent_action = _find_recent_action_for_turn(working_memory_after, turn_index)
        turns_payload.append(
            {
                "turn_index": turn_index,
                "focus_requirement_id": focus_requirement_id,
                "focus_requirement_text": requirement.get("text", ""),
                "focus_constraint_kind": requirement.get("constraint_kind", ""),
                "planner_actions": [_summarize_tool_call(item) for item in turn.get("planner_tool_calls", [])],
                "executed_actions": [
                    _summarize_tool_call(item)
                    for item in turn.get("executor_run_result", {}).get("executed_tool_calls", [])
                ],
                "changed_ids": turn.get("executor_run_result", {}).get("execution_result", {}).get("changed_ids", []),
                "recent_action": recent_action,
                "focus_status_after": (recent_action or {}).get("focus_status_after", ""),
                "suggested_next_focus_requirement_id": turn.get("feedback", {}).get(
                    "suggested_next_focus_requirement_id", ""
                ),
                "issue_messages": [
                    item.get("message", "")
                    for item in turn.get("feedback", {}).get("issues", [])
                    if isinstance(item, dict) and item.get("message")
                ],
            }
        )
    return {
        "turn_count": len(turns_payload),
        "turns": turns_payload,
    }


def _find_recent_action_for_turn(working_memory_after: dict[str, Any], turn_index: int) -> dict[str, Any] | None:
    recent_actions = working_memory_after.get("recent_actions", [])
    if not isinstance(recent_actions, list):
        return None
    for action in reversed(recent_actions):
        if isinstance(action, dict) and int(action.get("turn_index", -1)) == turn_index:
            return action
    return None


def _summarize_tool_call(tool_call: Any) -> str:
    if not isinstance(tool_call, dict):
        return str(tool_call)
    name = str(tool_call.get("name") or tool_call.get("tool_name") or "tool").strip() or "tool"
    arguments = tool_call.get("arguments")
    if not isinstance(arguments, dict) or not arguments:
        return name
    fragments: list[str] = []
    for key in ("object_description", "uid", "target_uid", "support_uid", "placement_mode"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            fragments.append(f"{key}={_truncate_text(value.strip(), 28)}")
    if "position" in arguments and isinstance(arguments.get("position"), list):
        fragments.append(f"position={arguments['position']}")
    if not fragments:
        fragments.extend(
            f"{key}={arguments[key]}"
            for key in list(arguments.keys())[:2]
        )
    return f"{name}({', '.join(fragments)})"


def _build_final_issues_payload(
    result: dict[str, Any],
    final_render_artifact: dict[str, Any],
    plan_payload: dict[str, Any],
) -> dict[str, Any]:
    final_feedback = result.get("final_feedback", {})
    issues = final_feedback.get("issues", [])
    render_issue = None
    if final_render_artifact and (
        not final_render_artifact.get("render_ok", False) or final_render_artifact.get("is_placeholder", False)
    ):
        render_issue = {
            "category": "render",
            "message": final_render_artifact.get("error_message") or "final render artifact is a placeholder",
            "merged_image_path": final_render_artifact.get("merged_image_path", ""),
            "output_dir": final_render_artifact.get("output_dir", ""),
        }
    unsatisfied_requirements = [
        item
        for item in final_feedback.get("requirement_status", [])
        if isinstance(item, dict) and item.get("status") == "unsatisfied"
    ]
    return {
        "issue_count": len(issues),
        "issues": issues,
        "physics_issue_count": sum(
            1
            for item in issues
            if isinstance(item, dict) and str(item.get("source") or "") == "physics"
        ),
        "unsatisfied_requirement_count": len(unsatisfied_requirements),
        "unsatisfied_requirements": unsatisfied_requirements,
        "render_issue": render_issue,
        "plan_view_oob_objects": [
            {
                "uid": item.get("uid", ""),
                "desc": item.get("desc", ""),
            }
            for item in plan_payload.get("objects", [])
            if item.get("is_out_of_bounds")
        ],
    }


def _build_final_summary_payload(
    payload: dict[str, Any],
    result: dict[str, Any],
    final_render_artifact: dict[str, Any],
    turn_summary_payload: dict[str, Any],
    final_issues_payload: dict[str, Any],
) -> dict[str, Any]:
    design_brief = result.get("design_brief", {})
    requirement_map = {
        str(requirement.get("id")): requirement
        for requirement in design_brief.get("requirements", [])
        if isinstance(requirement, dict)
    }
    requirement_items: list[dict[str, Any]] = []
    satisfied_count = 0
    unsatisfied_count = 0
    for status in result.get("final_feedback", {}).get("requirement_status", []):
        if not isinstance(status, dict):
            continue
        requirement = requirement_map.get(str(status.get("id") or ""), {})
        merged = {
            "id": status.get("id", ""),
            "type": requirement.get("type", ""),
            "constraint_kind": requirement.get("constraint_kind", ""),
            "text": requirement.get("text", ""),
            "depends_on_requirement_ids": requirement.get("depends_on_requirement_ids", []),
            "status": status.get("status", ""),
            "reason": status.get("reason", ""),
            "failure_mode": status.get("failure_mode", ""),
        }
        requirement_items.append(merged)
        if merged["status"] == "satisfied":
            satisfied_count += 1
        elif merged["status"] == "unsatisfied":
            unsatisfied_count += 1
    return {
        "case": payload.get("case", ""),
        "mode": payload.get("mode", ""),
        "run_time_sec": payload.get("run_time_sec", 0),
        "status": result.get("status", ""),
        "stop_reason": result.get("stop_reason", ""),
        "turn_count": turn_summary_payload.get("turn_count", 0),
        "requirement_totals": {
            "total": len(requirement_items),
            "satisfied": satisfied_count,
            "unsatisfied": unsatisfied_count,
        },
        "final_render_artifact": final_render_artifact,
        "final_issues_path": "debug/final_scene_issues.json",
        "final_plan_path": "debug/final_scene_plan.png",
        "requirements": requirement_items,
        "turns": turn_summary_payload.get("turns", []),
        "final_issue_counts": {
            "issues": final_issues_payload.get("issue_count", 0),
            "physics_issues": final_issues_payload.get("physics_issue_count", 0),
            "unsatisfied_requirements": final_issues_payload.get("unsatisfied_requirement_count", 0),
        },
    }


def _build_final_summary_markdown(summary_payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Closed Loop Summary")
    lines.append("")
    lines.append(f"- Case: {summary_payload.get('case', '')}")
    lines.append(f"- Mode: {summary_payload.get('mode', '')}")
    lines.append(f"- Status: {summary_payload.get('status', '')}")
    lines.append(f"- Stop reason: {summary_payload.get('stop_reason', '')}")
    lines.append(f"- Runtime (sec): {summary_payload.get('run_time_sec', 0)}")
    lines.append(f"- Turns: {summary_payload.get('turn_count', 0)}")
    totals = summary_payload.get("requirement_totals", {})
    lines.append(
        f"- Requirements: {totals.get('satisfied', 0)} satisfied / {totals.get('total', 0)} total"
    )
    issue_counts = summary_payload.get("final_issue_counts", {})
    lines.append(f"- Final issues: {issue_counts.get('issues', 0)}")
    lines.append(f"- Physics issues: {issue_counts.get('physics_issues', 0)}")
    lines.append("")
    lines.append("## Final Requirement Status")
    lines.append("")
    for requirement in summary_payload.get("requirements", []):
        prefix = "[x]" if requirement.get("status") == "satisfied" else "[ ]"
        lines.append(
            f"- {prefix} {requirement.get('id', '')} "
            f"({requirement.get('type', '')}/{requirement.get('constraint_kind', '')}): "
            f"{requirement.get('text', '')}"
        )
        lines.append(f"  - Reason: {requirement.get('reason', '')}")
        if requirement.get("failure_mode"):
            lines.append(f"  - Failure mode: {requirement.get('failure_mode', '')}")
    lines.append("")
    lines.append("## Turn Trace")
    lines.append("")
    for turn in summary_payload.get("turns", []):
        lines.append(
            f"- Turn {turn.get('turn_index', 0)} | focus={turn.get('focus_requirement_id', '')} | "
            f"status_after={turn.get('focus_status_after', '')}"
        )
        lines.append(f"  - Requirement: {turn.get('focus_requirement_text', '')}")
        planner_actions = turn.get("planner_actions", [])
        executed_actions = turn.get("executed_actions", [])
        lines.append(f"  - Planned: {', '.join(planner_actions) if planner_actions else 'none'}")
        lines.append(f"  - Executed: {', '.join(executed_actions) if executed_actions else 'none'}")
        if turn.get("changed_ids"):
            lines.append(f"  - Changed ids: {', '.join(turn.get('changed_ids', []))}")
        if turn.get("issue_messages"):
            lines.append(f"  - Issues: {_truncate_text(' | '.join(turn.get('issue_messages', [])), 180)}")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    lines.append(f"- Final plan: {summary_payload.get('final_plan_path', '')}")
    lines.append(f"- Final issues: {summary_payload.get('final_issues_path', '')}")
    return "\n".join(lines) + "\n"
