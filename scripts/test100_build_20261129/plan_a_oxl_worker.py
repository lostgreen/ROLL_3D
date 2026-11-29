"""Blender-only read-only GLB audit. No downloaded Python is executed."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import bpy
from mathutils import Vector
import numpy as np


VERSION = 'plan_a_oxl_v1_actual_alpha_bbox_or_gate'


def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load_helpers(folder):
    spec = importlib.util.spec_from_file_location('plan_a_oxl_helpers', folder / 'blender_pilot_audit.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def png_metrics(path):
    """Measure saved PNG alpha silhouette; never substitute a planned camera fit."""
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        width, height = image.size[:]
        values = np.asarray(image.pixels[:], dtype=np.float32).reshape(height, width, 4)
        mask = values[:, :, 3] > .1
        ys, xs = np.nonzero(mask)
        occupancy = float(mask.mean())
        bbox = None if not len(xs) else [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        long_edge = 0. if bbox is None else max((bbox[2] - bbox[0]) / width, (bbox[3] - bbox[1]) / height)
        foreground = values[:, :, :3][mask]
        mean = float(foreground.mean()) if len(foreground) else 0.
        standard_deviation = float(foreground.std(axis=0).mean()) if len(foreground) else 0.
        finite = bool(np.isfinite(values).all())
        framing_pass = occupancy >= .10 or long_edge >= .55
        return dict(path=str(path), width=width, height=height, alpha_threshold=.1,
                    foreground_occupancy=occupancy, actual_foreground_bbox_px_bottom_left=bbox,
                    actual_foreground_bbox_long_edge_fraction=float(long_edge),
                    area_gate=occupancy >= .10, long_edge_gate=long_edge >= .55,
                    framing_pass=framing_pass, finite=finite, foreground_rgb_mean=mean,
                    foreground_rgb_std=standard_deviation,
                    foreground_near_white_fraction=float((foreground.mean(axis=1) > .98).mean()) if len(foreground) else 0.,
                    not_black=mean > .015, not_uniform=standard_deviation > .005,
                    render_gate_pass=bool(framing_pass and finite and mean > .015 and standard_deviation > .005))
    finally:
        bpy.data.images.remove(image)


def main(case, asset, out, helpers):
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    base = load_helpers(helpers)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    bpy.ops.import_scene.gltf(filepath=str(asset))
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH' and len(obj.data.polygons)]
    if not meshes:
        raise ValueError('no_nonempty_mesh')
    all_vertices_finite = True
    for obj in meshes:
        coordinates = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
        obj.data.vertices.foreach_get('co', coordinates)
        if not np.isfinite(coordinates).all():
            all_vertices_finite = False
            break
    points = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    bbox_finite = all(math.isfinite(coordinate) for point in points for coordinate in point)
    if not (all_vertices_finite and bbox_finite):
        raise ValueError('nonfinite_mesh_or_world_bbox')
    low = Vector([min(point[i] for point in points) for i in range(3)])
    high = Vector([max(point[i] for point in points) for i in range(3)])
    center = (low + high) / 2
    span = float((high - low).length)
    if span <= 1e-8:
        raise ValueError('zero_extent_bbox')
    raw, welded, method = base.component_counts(meshes)
    bound_materials = {slot.material.as_pointer(): slot.material for obj in meshes for slot in obj.material_slots if slot.material}
    scene = bpy.context.scene
    imported_lights_and_cameras = [obj for obj in scene.objects if obj.type in ['LIGHT', 'CAMERA']]
    for obj in imported_lights_and_cameras:
        bpy.data.objects.remove(obj, do_unlink=True)
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 8
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 4
    scene.render.resolution_x = scene.render.resolution_y = 384
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.film_transparent = True
    scene.world = bpy.data.worlds.new('PlanAObjectWorld')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs['Color'].default_value = (.65, .65, .65, 1.)
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value = .5
    camera_data = bpy.data.cameras.new('PlanAObjectCamera')
    camera = bpy.data.objects.new('PlanAObjectCamera', camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera_data.type = 'ORTHO'
    camera_data.clip_start = max(.00001, span / 10000)
    camera_data.clip_end = max(1000, span * 10)
    for offset, power in [((1., -1., 2.), 150), ((-1., -.5, 1.), 80), ((0., 1., 1.), 110)]:
        light = base.light(center + Vector(offset) * span, power * span ** 2, span)
        base.pose(light, light.location, center)
    renders = []
    for index, degree in enumerate([45, 165, 285]):
        angle = math.radians(degree)
        origin = center + Vector((math.cos(angle) * span * 1.4, math.sin(angle) * span * 1.4, span * .8))
        base.pose(camera, origin, center)
        inverse_rotation = camera.rotation_euler.to_matrix().transposed()
        projected = [inverse_rotation @ (point - center) for point in points]
        camera_data.ortho_scale = max(max(point[i] for point in projected) - min(point[i] for point in projected) for i in (0, 1)) * 1.12
        path = out / f'preview_{index}.png'
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        measured = png_metrics(path)
        measured.update(azimuth_degrees=degree, camera_origin=list(origin), camera_target=list(center), ortho_scale=camera_data.ortho_scale)
        renders.append(measured)
    result = dict(audit_version=VERSION, candidate_id=case['candidate_id'], source='Objaverse-XL',
                  uid=case.get('objaverse_uid', case.get('source_id', case['candidate_id'])), asset=str(asset),
                  mesh_objects=len(meshes), vertices=sum(len(obj.data.vertices) for obj in meshes),
                  faces=sum(len(obj.data.polygons) for obj in meshes),
                  triangles=sum(sum(max(0, len(polygon.vertices) - 2) for polygon in obj.data.polygons) for obj in meshes),
                  bbox_min=list(low), bbox_max=list(high), bbox_finite=bbox_finite,
                  all_mesh_vertices_finite=all_vertices_finite, nonempty_mesh=True,
                  raw_connected_components=raw, welded_components_diagnostic=welded,
                  component_method=method, components_are_semantic_parts=False,
                  material_count=len(bound_materials), material_names=[material.name for material in bound_materials.values()],
                  mesh_objects_with_materials=sum(any(slot.material for slot in obj.material_slots) for obj in meshes),
                  mesh_objects_with_uv=sum(bool(obj.data.uv_layers) for obj in meshes),
                  renders=renders, render_gate_pass=all(render['render_gate_pass'] for render in renders),
                  framing_rule='actual PNG alpha area >= .10 OR actual alpha bbox long edge >= .55; every view',
                  framing_method='projected world bbox camera fit then saved PNG measurement',
                  source_scripts_executed=False, source_asset_modified=False, cpu_only=True,
                  imported_lights_cameras_removed_for_standard_render=len(imported_lights_and_cameras),
                  blender_version=bpy.app.version_string, seconds=round(time.monotonic() - started, 3))
    dump(out / 'audit.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', required=True, type=Path)
    parser.add_argument('--asset', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--helpers', required=True, type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    main(json.loads(args.case.read_text()), args.asset, args.out, args.helpers)
