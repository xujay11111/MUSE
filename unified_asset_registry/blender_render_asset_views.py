import argparse
import math
import sys
from pathlib import Path

import bpy  # type: ignore
import mathutils  # type: ignore


RENDER_CANDIDATES = (
    "raw_model.glb",
    "raw_model.obj",
    "normalized_model.obj",
)


def parse_args() -> argparse.Namespace:
    argv = []
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :]

    parser = argparse.ArgumentParser(description="Render multiview images for a single asset in Blender.")
    parser.add_argument("--asset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--angles", type=str, default="0,45,315")
    parser.add_argument("--elevation", type=float, default=20.0)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--camera-distance-scale", type=float, default=2.6)
    parser.add_argument("--target-extent", type=float, default=1.4)
    parser.add_argument("--render-engine", choices=("BLENDER_EEVEE", "CYCLES"), default="CYCLES")
    parser.add_argument("--cycles-samples", type=int, default=32)
    parser.add_argument("--gpu-device-type", type=str, default="AUTO")
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for collection in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.lights, bpy.data.cameras):
        for datablock in list(collection):
            if datablock.users == 0:
                collection.remove(datablock)


def resolve_mesh_path(asset_path: Path) -> Path:
    if asset_path.is_file():
        return asset_path
    for filename in RENDER_CANDIDATES:
        candidate = asset_path / filename
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No supported mesh file found under {asset_path}")


def import_asset(mesh_path: Path) -> list[bpy.types.Object]:
    bpy.ops.object.select_all(action="DESELECT")
    ext = mesh_path.suffix.lower()
    if ext == ".glb":
        bpy.ops.import_scene.gltf(filepath=str(mesh_path))
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(mesh_path))
        else:
            bpy.ops.import_scene.obj(filepath=str(mesh_path))
    else:
        raise ValueError(f"Unsupported mesh extension: {mesh_path.suffix}")

    imported = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
    if not imported:
        raise RuntimeError(f"No mesh objects imported from {mesh_path}")
    return imported


def compute_world_bounds(objects: list[bpy.types.Object]) -> tuple[mathutils.Vector, mathutils.Vector]:
    points = []
    for obj in objects:
        for corner in obj.bound_box:
            points.append(obj.matrix_world @ mathutils.Vector(corner))
    min_corner = mathutils.Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
    max_corner = mathutils.Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
    return min_corner, max_corner


def normalize_asset(objects: list[bpy.types.Object], target_extent: float) -> float:
    min_corner, max_corner = compute_world_bounds(objects)
    center = (min_corner + max_corner) * 0.5
    extent = max(max_corner.x - min_corner.x, max_corner.y - min_corner.y, max_corner.z - min_corner.z)
    if extent <= 1e-6:
        raise RuntimeError("Imported asset has near-zero extent.")

    for obj in objects:
        obj.location -= center

    scale = target_extent / extent
    for obj in objects:
        obj.scale = tuple(component * scale for component in obj.scale)

    bpy.context.view_layer.update()
    min_corner, max_corner = compute_world_bounds(objects)
    return max(max_corner.x - min_corner.x, max_corner.y - min_corner.y, max_corner.z - min_corner.z)


def configure_cycles_gpu(scene: bpy.types.Scene, gpu_device_type: str) -> None:
    cycles_addon = bpy.context.preferences.addons.get("cycles")
    if cycles_addon is None:
        raise RuntimeError("Cycles addon is not available in this Blender build.")

    prefs = cycles_addon.preferences
    requested_types = (
        ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI")
        if gpu_device_type == "AUTO"
        else (gpu_device_type,)
    )

    for device_type in requested_types:
        try:
            prefs.compute_device_type = device_type
            prefs.get_devices()
        except Exception:  # noqa: BLE001
            continue
        devices = list(getattr(prefs, "devices", []))
        if not devices:
            continue
        used = 0
        for device in devices:
            try:
                device.use = device.type in {"OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"}
                if device.use:
                    used += 1
            except Exception:  # noqa: BLE001
                continue
        if used > 0:
            scene.cycles.device = "GPU"
            print(f"configured cycles GPU backend={device_type} devices={used}", flush=True)
            return

    raise RuntimeError("No usable Cycles GPU devices were found.")


def setup_world(render_engine: str, cycles_samples: int, gpu_device_type: str) -> None:
    scene = bpy.context.scene
    scene.render.engine = render_engine
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Standard"
    scene.display_settings.display_device = "sRGB"

    if render_engine == "BLENDER_EEVEE" and hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = 32
        scene.eevee.use_soft_shadows = True
    elif render_engine == "CYCLES":
        scene.cycles.samples = cycles_samples
        scene.cycles.preview_samples = min(cycles_samples, 16)
        scene.cycles.use_denoising = True
        configure_cycles_gpu(scene, gpu_device_type)

    world = scene.world or bpy.data.worlds.new("AssetPreviewWorld")
    scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background is not None:
        background.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
        background.inputs[1].default_value = 0.2

    bpy.ops.object.light_add(type="SUN", location=(0.0, 0.0, 6.0))
    sun = bpy.context.active_object
    sun.data.energy = 2.0
    sun.rotation_euler = (math.radians(35.0), 0.0, math.radians(30.0))

    for location in ((2.5, 2.5, 3.0), (-2.5, 2.5, 3.0), (0.0, -3.0, 2.0)):
        bpy.ops.object.light_add(type="AREA", location=location)
        light = bpy.context.active_object
        light.data.energy = 1200.0
        light.data.shape = "RECTANGLE"
        light.data.size = 2.0
        light.data.size_y = 2.0


def ensure_camera() -> bpy.types.Object:
    bpy.ops.object.camera_add(location=(0.0, -3.0, 1.5))
    camera = bpy.context.active_object
    camera.data.lens = 50
    camera.data.clip_start = 0.01
    camera.data.clip_end = 100.0
    bpy.context.scene.camera = camera
    return camera


def aim_camera(camera: bpy.types.Object, target: mathutils.Vector) -> None:
    direction = target - camera.location
    if direction.length == 0:
        direction = mathutils.Vector((0.0, 0.0, -1.0))
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_views(
    output_dir: Path,
    camera: bpy.types.Object,
    angles: list[float],
    extent: float,
    elevation: float,
    resolution: int,
    camera_distance_scale: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution

    target = mathutils.Vector((0.0, 0.0, extent * 0.1))
    elevation_rad = math.radians(elevation)
    radius = max(extent * camera_distance_scale, 2.2)
    height = max(radius * math.sin(elevation_rad), extent * 0.65)
    planar_radius = radius * math.cos(elevation_rad)

    for angle in angles:
        angle_rad = math.radians(angle)
        camera.location = (
            planar_radius * math.cos(angle_rad),
            planar_radius * math.sin(angle_rad),
            height,
        )
        aim_camera(camera, target)
        scene.render.filepath = str(output_dir / f"view_{int(angle):03d}.png")
        bpy.ops.render.render(write_still=True)


def main() -> None:
    args = parse_args()
    angles = [float(value.strip()) for value in args.angles.split(",") if value.strip()]

    clear_scene()
    mesh_path = resolve_mesh_path(args.asset_path.expanduser().resolve())
    imported = import_asset(mesh_path)
    extent = normalize_asset(imported, target_extent=args.target_extent)
    setup_world(
        render_engine=args.render_engine,
        cycles_samples=args.cycles_samples,
        gpu_device_type=args.gpu_device_type.upper(),
    )
    camera = ensure_camera()
    render_views(
        output_dir=args.output_dir.expanduser().resolve(),
        camera=camera,
        angles=angles,
        extent=extent,
        elevation=args.elevation,
        resolution=args.resolution,
        camera_distance_scale=args.camera_distance_scale,
    )
    print(f"rendered {len(angles)} views for {mesh_path}", flush=True)


if __name__ == "__main__":
    main()
