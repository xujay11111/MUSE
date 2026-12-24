#!/usr/bin/env python3
"""Integrity validator for AuthorBench splits, lightweight scenes, and builder determinism.

Exits 0 iff every dataset, prompt, check, source-scene, and reproducibility invariant passes.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from muse.authorbench import (  # noqa: E402
    EDIT_COMPLEXITY_ORDER,
    ROOM_ORDER,
    TARGET_PER_CELL,
    build_eval_subset_payload,
)
from muse.scorer.matcher import build_case_label_matcher  # noqa: E402
from muse.scorer.predicates import PredicateThresholds, check_scene_goals  # noqa: E402
from muse.scorer.schema import normalize_scene  # noqa: E402

NON_RESIDENTIAL_PREFIXES = (
    "imaginarium_casino_",
    "imaginarium_supermarket_",
    "imaginarium_floristshop_",
    "imaginarium_storge_",
    "imaginarium_laundromat_",
    "imaginarium_musicstudio_",
    "imaginarium_waiting_room_",
    "imaginarium_dental_office_",
    "imaginarium_workshop_",
    "imaginarium_gameroom_",
    "e2a_game_room",
)

BANNED_SUPPORT_HOSTS_ANY = {
    "wall art",
    "wall art panel",
    "christma tree",
    "christmas tree",
    "desktop ornament",
    "full length standing mirror",
    "wardrobe",
    "storage locker",
    "wall mounted cabinet",
    "spice rack",
    "tall bookshelf",
    "pool table",
}

BANNED_SUPPORT_HOSTS_UNDER = {
    "kitchen cabinet",
    "wine cabinet",
    "tv cabinet",
    "shoe cabinet",
    "display cabinet",
    "storage shelf",
}

BANNED_ROTATE_SUBJECTS = {
    "vegetable",
    "fruit",
    "salt",
    "salt shaker",
    "plate",
    "bowl",
    "cup",
    "mug",
    "bottle",
}

BROKEN_GRAMMAR_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("clothe basket", re.compile(r"\bclothe basket\b", re.IGNORECASE)),
    ("christma tree", re.compile(r"\bchristma tree\b", re.IGNORECASE)),
    ("media shelve", re.compile(r"\bmedia shelve\b", re.IGNORECASE)),
    ("wall bookcas", re.compile(r"\bwall bookcas\b", re.IGNORECASE)),
    ("stack of dishe", re.compile(r"\bstack of dishe\b", re.IGNORECASE)),
    ("the a bag of", re.compile(r"\bthe a bag of\b", re.IGNORECASE)),
    ("miscellaneou item", re.compile(r"\bmiscellaneou item\b", re.IGNORECASE)),
    ("storge", re.compile(r"\bstorge\b", re.IGNORECASE)),
    ("kid chair", re.compile(r"\bkid chair\b", re.IGNORECASE)),
    ("sheer curtainses", re.compile(r"\bsheer curtainses\b", re.IGNORECASE)),
]

# Built dynamically so check_release_hygiene.py never flags this auditor itself.
FORBIDDEN_SCENE_TOKENS = (
    "".join(["/", "mnt", "/"]),
    "".join(["/", "root", "/"]),
    "".join(["/", "home", "/"]),
    "".join(["/", "Users", "/"]),
    ".glb",
    ".fbx",
    ".obj",
    "render_path",
    "texture_path",
)


def _count_matching_instances(scene: dict[str, Any], keyword: str) -> int:
    kw = keyword.lower().strip()
    if not kw:
        return 0
    cnt = 0
    for o in scene.get("objects", []):
        cat = str(o.get("category") or "").lower().strip()
        lbl = str(o.get("label") or "").lower().strip()
        desc = str(o.get("desc") or "").lower().strip()
        if kw == cat or kw == lbl or kw == desc or kw in cat or kw in desc:
            cnt += 1
    return cnt


def audit_scene_file(scene_path: Path, repo_root: Path) -> list[str]:
    errors: list[str] = []
    rel = scene_path.relative_to(repo_root).as_posix()
    raw_text = scene_path.read_text(encoding="utf-8")

    for tok in FORBIDDEN_SCENE_TOKENS:
        if tok in raw_text:
            errors.append(f"[SCENE_PATH_LEAK] {rel}: contains forbidden token {tok!r}")

    scene = json.loads(raw_text)
    env = scene.get("room_envelope", {})
    bb = env.get("bounds_bottom", [])
    bt = env.get("bounds_top", [])
    if len(bb) < 4 or len(bt) < 4:
        errors.append(f"[SCENE_ENVELOPE] {rel}: incomplete bounds_bottom/bounds_top")
        return errors

    xs = [float(p[0]) for p in bb]
    zs = [float(p[2]) for p in bb]
    x_min, x_max = min(xs), max(xs)
    z_min, z_max = min(zs), max(zs)
    cx, cz = (x_min + x_max) / 2.0, (z_min + z_max) / 2.0
    ceiling_h = float(bt[0][1])

    # Check walls: exact 4 cardinal walls with consistent id, direction, outward_normal, and segment
    walls = scene.get("walls", [])
    dirs = [str(w.get("direction") or "").lower() for w in walls]
    if len(walls) != 4 or set(dirs) != {"north", "east", "south", "west"}:
        errors.append(f"[WALL_COUNT] {rel}: expected 4 cardinal walls, got {dirs}")

    for w in walls:
        wid = str(w.get("id") or "").lower()
        wdir = str(w.get("direction") or "").lower()
        norm = w.get("outward_normal")
        seg = w.get("segment")
        if not wid.endswith(f"_{wdir}"):
            errors.append(f"[WALL_ID_MISMATCH] {rel}: id={wid!r} disagrees with direction={wdir!r}")
        if norm and len(norm) == 2:
            nx, nz = float(norm[0]), float(norm[1])
            norm_dir = (
                ("east" if nx > 0 else "west")
                if abs(nx) >= abs(nz)
                else ("north" if nz > 0 else "south")
            )
            if norm_dir != wdir:
                errors.append(f"[WALL_NORMAL_MISMATCH] {rel}: {wid} norm={norm} != {wdir}")
        if seg and len(seg) == 2:
            mx = (float(seg[0][0]) + float(seg[1][0])) / 2.0
            mz = (float(seg[0][1]) + float(seg[1][1])) / 2.0
            dx, dz = mx - cx, mz - cz
            seg_dir = (
                ("east" if dx > 0 else "west")
                if abs(dx) >= abs(dz)
                else ("north" if dz > 0 else "south")
            )
            if seg_dir != wdir:
                errors.append(f"[WALL_SEGMENT_MISMATCH] {rel}: {wid} segment midpoint implies {seg_dir} != {wdir}")

    # Check objects: 0 null categories, 0 room_shell, valid metric scale on E2A
    source = str(scene.get("source") or "")
    objs = scene.get("objects", [])
    if source == "e2a" and not (2.6 <= ceiling_h <= 3.05):
        errors.append(f"[E2A_CEILING] {rel}: ceiling_h={ceiling_h:.2f}m outside [2.6, 3.05]m")

    for o in objs:
        uid = str(o.get("uid") or "")
        cat = o.get("category")
        desc = str(o.get("desc") or "")
        if not isinstance(cat, str) or not cat.strip():
            errors.append(f"[NULL_CATEGORY] {rel}: {uid} has null/empty category")
            continue
        if cat.strip().lower() == "room_shell" or desc.strip().lower() == "room shell":
            errors.append(f"[ROOM_SHELL_OBJECT] {rel}: {uid} is a room_shell inside objects[]")
        desc_l = desc.lower()
        cat_l = cat.strip().lower()
        if any(
            w in desc_l
            for w in ("pendant light", "chandelier", "ceiling light", "ceiling lamp")
        ) and not any(w in cat_l for w in ("light", "lamp", "chandelier", "fan")):
            errors.append(
                f"[MISLABELED_CEILING_FIXTURE] {rel}: {uid} category={cat!r} desc={desc[:50]!r}"
            )

        pos = o.get("pos", [0.0, 0.0, 0.0])
        size = o.get("size", [0.0, 0.0, 0.0])
        if source == "e2a":
            if float(pos[1]) < -0.02:
                errors.append(f"[E2A_BELOW_FLOOR] {rel}: {uid} y={pos[1]}")
            if float(pos[1]) + float(size[1]) > ceiling_h + 0.05:
                errors.append(
                    f"[E2A_ABOVE_CEIL] {rel}: {uid} ({cat}) top={pos[1]+size[1]:.2f} > {ceiling_h:.2f}"
                )
            if "chair" in cat.lower() and "bean bag" not in cat.lower():
                if not (0.65 <= float(size[1]) <= 1.05):
                    errors.append(
                        f"[E2A_CHAIR_SCALE] {rel}: {uid} ({cat}) height={size[1]:.2f}m outside [0.65, 1.05]m"
                    )

    return errors


def audit_construction_cases(
    cases: list[dict[str, Any]], repo_root: Path
) -> list[str]:
    errors: list[str] = []
    seen_prompts: dict[str, str] = {}

    for c in cases:
        cid = str(c.get("case_id") or "")
        prompt = str(c.get("prompt") or "")
        p_low = prompt.lower()
        goals = c.get("goal_checks", [])

        # Duplicate prompt check
        if prompt in seen_prompts:
            errors.append(f"[CONSTRUCT_DUP] {cid} duplicates {seen_prompts[prompt]}")
        seen_prompts[prompt] = cid

        # Grammar check
        for label, pat in BROKEN_GRAMMAR_PATTERNS:
            if pat.search(prompt):
                errors.append(f"[CONSTRUCT_GRAMMAR] {cid}: matched {label!r}")

        # Initial scene path exists if provided
        init_path = c.get("initial_scene_path")
        if init_path:
            abs_p = repo_root / init_path
            if not abs_p.is_file():
                errors.append(f"[CONSTRUCT_MISSING_SCENE] {cid}: missing {init_path}")

        # No raw 'exists' checks in construction
        for g in goals:
            if g.get("kind") == "exists":
                errors.append(f"[CONSTRUCT_EXISTS] {cid}: raw exists check {g}")

        # Missing wall checks
        wall_mentions = re.findall(r"(?:against|on) the (north|south|east|west) wall", p_low)
        wall_checks = [g for g in goals if g.get("kind") == "wall"]
        if len(wall_mentions) > len(wall_checks):
            errors.append(
                f"[CONSTRUCT_MISSING_WALL] {cid}: prompt mentions {wall_mentions}, only {len(wall_checks)} wall checks"
            )

        # Missing support checks
        sup_mentions = re.findall(
            r"on (?:top of )?the ([a-z ]+?)(?:,|\.| and | against | near )", p_low
        )
        sup_mentions = [
            s for s in sup_mentions if "wall" not in s and "left side" not in s and "right side" not in s
        ]
        sup_checks = [g for g in goals if g.get("kind") == "support"]
        if len(sup_mentions) > len(sup_checks):
            errors.append(
                f"[CONSTRUCT_MISSING_SUPPORT] {cid}: prompt mentions {sup_mentions}, only {len(sup_checks)} support checks"
            )

        # Substring-duplicate relation checks
        rels = [g for g in goals if g.get("kind") == "relation"]
        for i, r1 in enumerate(rels):
            for r2 in rels[i + 1 :]:
                if r1.get("predicate") != r2.get("predicate"):
                    continue
                s1, o1 = str(r1.get("subject_keyword") or ""), str(r1.get("object_keyword") or "")
                s2, o2 = str(r2.get("subject_keyword") or ""), str(r2.get("object_keyword") or "")
                if (o1 == o2 and s1 != s2 and (s1 in s2 or s2 in s1)) or (
                    s1 == s2 and o1 != o2 and (o1 in o2 or o2 in o1)
                ):
                    errors.append(
                        f"[CONSTRUCT_SUBSTR_REL_DUP] {cid}: {r1.get('text')!r} vs {r2.get('text')!r}"
                    )

        # Window relation consistency
        if "near the window" in p_low:
            if not any(
                g.get("kind") == "relation" and str(g.get("object_keyword") or "").lower() == "window"
                for g in goals
            ):
                errors.append(f"[CONSTRUCT_MISSING_WINDOW] {cid}: 'near the window' lacks window relation check")

        # Explicit zone checks in prompt
        for g in goals:
            if g.get("kind") == "zone":
                zname = str(g.get("zone_name") or "").lower()
                if zname and zname not in p_low:
                    errors.append(f"[CONSTRUCT_IMPLICIT_ZONE] {cid}: zone {zname!r} not stated in prompt")

    return errors


def audit_editing_cases(
    cases: list[dict[str, Any]],
    repo_root: Path,
    *,
    is_eval: bool = False,
) -> list[str]:
    errors: list[str] = []
    scene_cache: dict[str, dict[str, Any]] = {}
    norm_scene_cache: dict[str, dict[str, Any]] = {}
    seen_sigs: dict[tuple[str, str, str, str], str] = {}
    thresholds = PredicateThresholds()

    for c in cases:
        cid = str(c.get("case_id") or "")
        sid = str(c.get("initial_scene_id") or "")
        prompt = str(c.get("prompt") or "")
        goals = c.get("goal_checks", [])
        preserves = c.get("preserve_checks", [])

        # 1. Room-type purity
        if any(sid.startswith(prefix) for prefix in NON_RESIDENTIAL_PREFIXES):
            errors.append(f"[MISLABELED_ROOM] {cid}: non-residential scene {sid}")

        # 2. Grammar check across whole case JSON
        blob = json.dumps(c)
        for label, pat in BROKEN_GRAMMAR_PATTERNS:
            if pat.search(blob):
                errors.append(f"[EDIT_GRAMMAR] {cid}: matched {label!r}")

        # 3. Deduplication
        sig = (
            sid,
            prompt,
            json.dumps(goals, sort_keys=True),
            json.dumps(preserves, sort_keys=True),
        )
        if sig in seen_sigs:
            errors.append(f"[EDIT_DUPLICATE] {cid} duplicates {seen_sigs[sig]}")
        seen_sigs[sig] = cid

        # 4. Initial scene exists on disk
        rel_scene = str(c.get("initial_scene_path") or "")
        abs_scene = repo_root / rel_scene
        if not rel_scene.startswith("benchmarks/scenes/") or not abs_scene.is_file():
            errors.append(f"[EDIT_MISSING_SCENE] {cid}: invalid/missing initial_scene_path={rel_scene!r}")
            continue
        if rel_scene not in scene_cache:
            scene_cache[rel_scene] = json.loads(abs_scene.read_text(encoding="utf-8"))
            norm_scene_cache[rel_scene] = normalize_scene(scene_cache[rel_scene])
        scene = scene_cache[rel_scene]
        norm_scene = norm_scene_cache[rel_scene]
        objs_by_uid = {o["uid"]: o for o in scene.get("objects", [])}

        # 5. Goal check invariants
        removed_uids: set[str] = set()
        for g in goals:
            k = g.get("kind")
            if k == "absent":
                errors.append(
                    f"[RAW_ABSENT] {cid}: raw absent check {g} (use uid_absent or max_count_delta)"
                )
            elif k == "uid_absent":
                tuid = str(g.get("target_uid") or "")
                if not tuid or tuid not in objs_by_uid:
                    errors.append(f"[INVALID_UID_ABSENT] {cid}: target_uid={tuid!r} not in {sid}")
                else:
                    removed_uids.add(tuid)
            elif k == "max_count_delta":
                if "extra " in str(g.get("keyword") or "").lower():
                    errors.append(f"[BAD_MAX_COUNT_DELTA] {cid}: keyword still has 'extra ': {g}")
            elif k == "support":
                host = str(g.get("support_keyword") or "").lower().strip()
                pred = str(g.get("predicate") or "").lower().strip()
                if host in BANNED_SUPPORT_HOSTS_ANY or (
                    pred == "under_support" and host in BANNED_SUPPORT_HOSTS_UNDER
                ):
                    errors.append(f"[ABSURD_SUPPORT] {cid}: {pred} on {host!r}")
            elif k == "relation":
                s = str(g.get("subject_keyword") or "").lower().strip()
                o = str(g.get("object_keyword") or "").lower().strip()
                if s and o and s == o:
                    errors.append(f"[SELF_RELATION] {cid}: {s!r} near {o!r}")
            elif k == "rotate":
                s = str(g.get("subject_keyword") or "").lower().strip()
                if s in BANNED_ROTATE_SUBJECTS:
                    errors.append(f"[ABSURD_ROTATE] {cid}: rotate {s!r}")
                ruid = g.get("reference_uid")
                rkw = str(g.get("reference_keyword") or "")
                if ruid and _count_matching_instances(scene, rkw) >= 2 and ruid not in prompt:
                    errors.append(f"[AMBIGUOUS_ROTATE_REF] {cid}: {ruid} ({rkw}) not disambiguated in prompt")
            elif k == "scale":
                suid = str(g.get("subject_uid") or "")
                if suid and suid in objs_by_uid:
                    if g.get("baseline_size") != objs_by_uid[suid]["size"]:
                        errors.append(
                            f"[SCALE_BASELINE_MISMATCH] {cid}: {suid} baseline={g.get('baseline_size')} != scene={objs_by_uid[suid]['size']}"
                        )

        # 6. Pre-satisfied exists check on non-removed existing target
        for g in goals:
            if g.get("kind") == "exists":
                kw = str(g.get("keyword") or "").lower().strip()
                for t in c.get("target_objects", []):
                    tuid = t.get("uid")
                    if tuid and tuid not in removed_uids and str(t.get("keyword") or "").lower().strip() == kw:
                        errors.append(f"[PRESATISFIED_EXISTS] {cid}: redundant exists({kw!r}) for {tuid}")

        # 7. Position unchanged check whenever prompt promises it
        if "keep its position unchanged" in prompt.lower():
            pos_checks = [g for g in goals if g.get("kind") == "position_unchanged"]
            if not pos_checks:
                errors.append(f"[MISSING_POSITION_UNCHANGED] {cid}: prompt states 'Keep its position unchanged'")
            for pc in pos_checks:
                if str(pc.get("target_uid") or "") not in objs_by_uid:
                    errors.append(f"[INVALID_POSITION_UNCHANGED] {cid}: target_uid={pc.get('target_uid')!r}")

        # 8. Target disambiguation
        for t in c.get("target_objects", []):
            tuid = t.get("uid")
            tkw = str(t.get("keyword") or "")
            if tuid:
                if tuid not in objs_by_uid:
                    errors.append(f"[INVALID_TARGET_UID] {cid}: {tuid} not in {sid}")
                elif _count_matching_instances(scene, tkw) >= 2 and tuid not in prompt:
                    errors.append(f"[AMBIGUOUS_TARGET] {cid}: {tuid} ({tkw}) not disambiguated in prompt")

        # 9. Preserve UID scoping & disambiguation
        for p in preserves:
            puid = str(p.get("uid") or "")
            pkw = str(p.get("keyword") or "")
            if not puid or puid not in objs_by_uid:
                errors.append(f"[INVALID_PRESERVE_UID] {cid}: uid={puid!r} not in {sid}")
            elif _count_matching_instances(scene, pkw) >= 2 and puid not in prompt:
                errors.append(f"[AMBIGUOUS_PRESERVE] {cid}: {puid} ({pkw}) not disambiguated in prompt")

        # 10. No-op non-triviality: literal initial_scene must NOT strictly satisfy all editing goals
        noop_res = check_scene_goals(
            norm_scene,
            goals,
            initial_scene=norm_scene,
            preserve_checks=preserves,
            target_objects=c.get("target_objects", []),
            label_matcher=build_case_label_matcher(c),
            thresholds=thresholds,
            y_convention="bottom",
            case_id=cid,
            subset="editing",
        )
        if noop_res.get("strict_success"):
            errors.append(
                f"[NOOP_PRESATISFIED] {cid}: passes strict_success=True on literal no-op (pred == initial)"
            )

    # Eval-specific stratification & living_room diversity invariants
    if is_eval:
        cells = Counter((c["edit_complexity"], c["room_type"]) for c in cases)
        for ec in EDIT_COMPLEXITY_ORDER:
            for rt in ROOM_ORDER:
                if cells[(ec, rt)] != TARGET_PER_CELL:
                    errors.append(
                        f"[EVAL_CELL_QUOTA] ({ec}, {rt}) has {cells[(ec, rt)]} != {TARGET_PER_CELL}"
                    )
        lr_imag = {
            c["initial_scene_id"]
            for c in cases
            if c["room_type"] == "living_room"
            and c["initial_scene_id"].startswith("imaginarium_livingroom_")
        }
        if len(lr_imag) < 10:
            errors.append(
                f"[EVAL_LIVINGROOM_DIVERSITY] only {len(lr_imag)} imaginarium_livingroom_* scenes sampled (need >=10)"
            )

    return errors


def run_audit(repo_root: Path) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    splits_dir = repo_root / "benchmarks" / "split_prompts"
    scenes_dir = repo_root / "benchmarks" / "scenes"

    # 1. Audit all lightweight scene files under benchmarks/scenes/
    scene_files = sorted(scenes_dir.rglob("*.json")) if scenes_dir.exists() else []
    if not scene_files:
        errors.append("[NO_SCENES] benchmarks/scenes/ is missing or empty")
    for sf in scene_files:
        errors.extend(audit_scene_file(sf, repo_root))

    # 2. Load AuthorBench split files
    full_path = splits_dir / "authorbench_full.json"
    edit_path = splits_dir / "authorbench_editing.json"
    eval_path = splits_dir / "authorbench_eval.json"

    for p in (full_path, edit_path, eval_path):
        if not p.is_file():
            errors.append(f"[MISSING_SPLIT] {p.relative_to(repo_root).as_posix()} does not exist")

    if errors and not all(p.is_file() for p in (full_path, edit_path, eval_path)):
        return errors, {"scenes_checked": len(scene_files)}

    full_data = json.loads(full_path.read_text(encoding="utf-8"))
    edit_data = json.loads(edit_path.read_text(encoding="utf-8"))
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))

    # 3. Validate construction & editing pools + eval
    errors.extend(audit_construction_cases(full_data["construction_cases"], repo_root))
    errors.extend(audit_editing_cases(full_data["editing_cases"], repo_root, is_eval=False))
    errors.extend(audit_editing_cases(eval_data["editing_cases"], repo_root, is_eval=True))

    if [c["case_id"] for c in edit_data["editing_cases"]] != [
        c["case_id"] for c in full_data["editing_cases"]
    ]:
        errors.append("[POOL_SYNC] authorbench_editing.json disagrees with authorbench_full.json")

    # 4. Builder determinism (0 case divergence)
    rebuilt_eval = build_eval_subset_payload(
        full_data,
        input_file_label="benchmarks/split_prompts/authorbench_full.json",
    )
    if [c["case_id"] for c in rebuilt_eval["editing_cases"]] != [
        c["case_id"] for c in eval_data["editing_cases"]
    ]:
        errors.append("[BUILDER_DIVERGENCE] build_eval_subset_payload(authorbench_full) != shipped authorbench_eval")

    summary = {
        "scenes_checked": len(scene_files),
        "scenes_total_mb": round(sum(f.stat().st_size for f in scene_files) / (1024 * 1024), 2),
        "construction_cases": len(full_data["construction_cases"]),
        "editing_pool_cases": len(full_data["editing_cases"]),
        "eval_editing_cases": len(eval_data["editing_cases"]),
        "eval_unique_scenes": len({c["initial_scene_id"] for c in eval_data["editing_cases"]}),
        "eval_living_room_imaginarium_scenes": len(
            {
                c["initial_scene_id"]
                for c in eval_data["editing_cases"]
                if c["room_type"] == "living_room"
                and c["initial_scene_id"].startswith("imaginarium_livingroom_")
            }
        ),
        "error_count": len(errors),
    }
    return errors, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate AuthorBench dataset and scene integrity.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args()

    errors, summary = run_audit(args.repo_root.resolve())
    if errors:
        print(f"AuthorBench validation FAILED ({len(errors)} violation(s)):")
        for err in errors[:50]:
            print(f"  - {err}")
        if len(errors) > 50:
            print(f"  ... and {len(errors) - 50} more")
        return 1

    print(
        "AuthorBench validation PASSED: "
        f"{summary['scenes_checked']} scenes ({summary['scenes_total_mb']} MB), "
        f"{summary['construction_cases']} construction + "
        f"{summary['editing_pool_cases']} editing pool "
        f"({summary['eval_editing_cases']} eval across {summary['eval_unique_scenes']} scenes, "
        f"{summary['eval_living_room_imaginarium_scenes']} Imaginarium living rooms), "
        "0 violations, 0 builder divergence."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
