"""Blender worker for unmodified CodeData build and local truth rendering."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import bpy
from mathutils import Vector


def load_safety():
    spec = importlib.util.spec_from_file_location('plan_a_code_safety', Path(__file__).with_name('plan_a_code_safety.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def geometry():
    deps = bpy.context.evaluated_depsgraph_get()
    meshes = []
    points = []
    faces = vertices = 0
    assigned = {}
    for obj in bpy.context.scene.objects:
        if obj.hide_render or obj.type not in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'}:
            continue
        evaluated = obj.evaluated_get(deps)
        mesh = evaluated.to_mesh()
        try:
            if not mesh or not mesh.polygons:
                continue
            meshes.append(obj)
            faces += len(mesh.polygons)
            vertices += len(mesh.vertices)
            points.extend(evaluated.matrix_world @ Vector(c) for c in evaluated.bound_box)
            for polygon in mesh.polygons:
                if polygon.material_index < len(mesh.materials):
                    material = mesh.materials[polygon.material_index]
                    if material:
                        assigned[material.name] = material
        finally:
            evaluated.to_mesh_clear()
    if not points or not faces:
        raise ValueError('no_nonempty_evaluated_mesh')
    if not all(math.isfinite(c) for p in points for c in p):
        raise ValueError('nonfinite_bbox')
    lo = Vector([min(p[i] for p in points) for i in range(3)])
    hi = Vector([max(p[i] for p in points) for i in range(3)])
    if max(hi - lo) < 1e-7 or (hi - lo).length > 1e7:
        raise ValueError('empty_or_unreasonable_bbox')
    return dict(objects=meshes, points=points, lo=lo, hi=hi, faces=faces,
                vertices=vertices, assigned=assigned)


def color_nontrivial(color):
    values = list(color)[:3]
    return bool(len(values) == 3 and all(math.isfinite(v) for v in values) and
                not all(v <= .01 for v in values) and not all(v >= .98 for v in values))


def material_diagnostics(material):
    colors = []
    nodes = []
    shader_paths = []
    procedural = False
    surface_connected = False
    if material.use_nodes and material.node_tree:
        node_tree = material.node_tree
        outputs = [n for n in node_tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output]
        visited = set()

        def visit(node):
            nonlocal procedural
            if node.as_pointer() in visited:
                return
            visited.add(node.as_pointer())
            nodes.append(node.bl_idname)
            if node.type in {'TEX_IMAGE', 'TEX_NOISE', 'TEX_VORONOI', 'TEX_GRADIENT', 'TEX_WAVE', 'TEX_MUSGRAVE', 'GROUP'}:
                procedural = True
            if node.type == 'VALTORGB':
                for elem in node.color_ramp.elements:
                    colors.append(dict(origin=node.name + ':ramp', rgb=list(elem.color)[:3]))
            if node.type == 'RGB':
                colors.append(dict(origin=node.name + ':rgb', rgb=list(node.outputs[0].default_value)[:3]))
            if node.type.startswith('BSDF') or node.type == 'EMISSION':
                shader_paths.append(node.bl_idname)
                for inp in node.inputs:
                    if inp.name in {'Base Color', 'Color', 'Emission Color', 'Emission'} and not inp.is_linked:
                        value = getattr(inp, 'default_value', None)
                        if hasattr(value, '__len__') and len(value) >= 3:
                            colors.append(dict(origin=node.name + ':' + inp.name, rgb=list(value)[:3]))
            for inp in node.inputs:
                for link in inp.links:
                    visit(link.from_node)
        for output in outputs:
            surface = output.inputs.get('Surface')
            if surface and surface.is_linked:
                surface_connected = True
                for link in surface.links:
                    visit(link.from_node)
    else:
        surface_connected = True
        colors.append(dict(origin='diffuse_color', rgb=list(material.diffuse_color)[:3]))
    informative_color = any(color_nontrivial(x['rgb']) for x in colors)
    return dict(name=material.name, use_nodes=bool(material.use_nodes),
                surface_connected=surface_connected, surface_shader_types=sorted(set(shader_paths)),
                reachable_nodes=sorted(set(nodes)), reachable_color_samples=colors[:32],
                procedural_or_texture_surface_graph=procedural,
                non_black_white_constant_color=informative_color,
                intrinsic_material_gate=surface_connected and (informative_color or procedural))


def build(args):
    start = time.monotonic()
    source = args.script.resolve()
    work = args.work.resolve()
    safety = load_safety()
    check = safety.scan_source(source)
    write(work / 'safety.json', check)
    if not check['passed']:
        raise ValueError('static_safety_rejected')
    if args.sha256 and check['sha256'] != args.sha256:
        raise ValueError('source_sha256_mismatch')
    # Load explicitly screened computation dependencies before source guard so
    # their native import/bootstrap does not look like source ctypes activity.
    # Source operations themselves remain guarded; no unapproved module loads.
    import importlib
    for module in check['imports']:
        importlib.import_module(module)
    text = source.read_text(encoding='utf-8-sig')
    code = compile(text, str(source), 'exec')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    os.chdir(work)
    guard = safety.install_audit_guard(work)
    source_started = time.monotonic()
    namespace = {'__name__': '__main__', '__file__': str(source), '__package__': None}
    exec(code, namespace)
    if guard['blocked']:
        raise ValueError('source_attempted_blocked_audit_operation')
    source_seconds = time.monotonic() - source_started
    info = geometry()
    materials = [material_diagnostics(m) for m in info['assigned'].values()]
    if not materials:
        raise ValueError('no_material_bound_to_surface')
    if not any(x['intrinsic_material_gate'] for x in materials):
        raise ValueError('all_materials_black_white_or_disconnected')
    # Data-only truth must not depend on an embedded script being autoexecuted
    # when the trusted renderer opens it.
    for text_block in list(bpy.data.texts):
        bpy.data.texts.remove(text_block)
    blend = work / 'built.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), check_existing=False)
    if guard['blocked']:
        raise ValueError('source_attempted_blocked_audit_operation')
    write(work / 'build_receipt.json', dict(
        success=True, stage='build', source_sha256=check['sha256'],
        blender_version=bpy.app.version_string, build_elapsed_s=round(time.monotonic() - start, 3),
        source_execution_s=round(source_seconds, 3), bbox_min=list(info['lo']), bbox_max=list(info['hi']),
        mesh_objects=len(info['objects']), faces=info['faces'], vertices=info['vertices'],
        bound_material_count=len(materials), materials=materials, blend=str(blend),
        source_modified=False, source_scripts_executed=True, python_audit_blocked_events=guard['blocked'],
        source_seed_variables={name: namespace[name] for name in ['SEED', 'seed', 'RANDOM_SEED']
                               if name in namespace and isinstance(namespace[name], (str, int, float, bool, type(None)))},
        seed_env_present_during_source='SEED' in os.environ,
        safety_scope='Conservative static source policy plus Python audit hook, not an OS sandbox',
        build_timeout_scope='Parent hard120s process timeout includes Blender startup, source build, inspection and built.blend save; render separate'))
    guard['active'] = False


def pose(obj, origin, target):
    obj.location = origin
    obj.rotation_euler = (Vector(target) - Vector(origin)).to_track_quat('-Z', 'Y').to_euler()


def render(args):
    import numpy as np
    start = time.monotonic()
    work = args.work.resolve()
    bpy.ops.wm.open_mainfile(filepath=str(work / 'built.blend'), load_ui=False, use_scripts=False)
    bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    info = geometry()
    scene = bpy.context.scene
    for obj in list(scene.objects):
        if obj.type in {'LIGHT', 'CAMERA'}:
            bpy.data.objects.remove(obj, do_unlink=True)
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 16
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 4
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.use_freestyle = False
    scene.use_nodes = False
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    # The object and its original materials are preserved. Lighting/cameras
    # are our own fixed truth protocol, independent of the supplied previews.
    scene.world = bpy.data.worlds.new('PlanA_CodeData_World')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs['Color'].default_value = (.65, .65, .65, 1)
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value = .4
    lo, hi = info['lo'], info['hi']
    center = (lo + hi) / 2
    span = max((hi - lo).length, .001)
    for offset, energy in [((1, -1, 2), 120), ((-1, -.5, 1), 65), ((0, 1, 1), 85)]:
        data = bpy.data.lights.new('PlanA_Area', 'AREA')
        data.energy = energy * span ** 2
        data.shape = 'DISK'
        data.size = span
        obj = bpy.data.objects.new('PlanA_Area', data)
        scene.collection.objects.link(obj)
        pose(obj, center + Vector(offset) * span, center)
    metrics = []
    for index, degree in enumerate([35, 125, 215, 305]):
        angle = math.radians(degree)
        origin = center + Vector((math.cos(angle), math.sin(angle), .55)) * span * 2
        data = bpy.data.cameras.new('PlanA_View_' + str(index))
        camera = bpy.data.objects.new(data.name, data)
        scene.collection.objects.link(camera)
        pose(camera, origin, center)
        data.type = 'ORTHO'
        data.clip_start = max(.0001, span / 10000)
        data.clip_end = max(100, span * 20)
        rotation = camera.rotation_euler.to_matrix().transposed()
        projected = [rotation @ (point - center) for point in info['points']]
        data.ortho_scale = max(max(p[i] for p in projected) - min(p[i] for p in projected) for i in (0, 1)) * 1.12
        scene.camera = camera
        scene.render.filepath = str(work / f'view_{index:02}.png')
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(scene.render.filepath, check_existing=False)
        pixels = np.asarray(image.pixels[:], dtype=np.float32).reshape(512, 512, 4)
        alpha = pixels[:, :, 3] > .1
        rgb = pixels[:, :, :3][alpha]
        yy, xx = np.where(alpha)
        area = float(alpha.mean())
        long_edge = float(max(xx.max() - xx.min() + 1, yy.max() - yy.min() + 1) / 512) if len(xx) else 0.
        black = float((rgb.max(axis=1) <= .015).mean()) if len(rgb) else 1.
        white = float((rgb.min(axis=1) >= .98).mean()) if len(rgb) else 1.
        std = float(rgb.std(axis=0).mean()) if len(rgb) else 0.
        mean = float(rgb.mean()) if len(rgb) else 0.
        finite = bool(np.isfinite(pixels).all())
        framing = area >= .1 or long_edge >= .55
        content = finite and len(rgb) > 0 and mean > .015 and black < .98 and white < .98 and std > .005
        metrics.append(dict(view=index, azimuth_degree=degree, path=scene.render.filepath,
            camera_origin=list(origin), camera_target=list(center), ortho_scale=data.ortho_scale,
            area_occupancy=area, projected_foreground_bbox_long_edge_fraction=long_edge,
            framing_pass=bool(framing), foreground_black_fraction=black, foreground_white_fraction=white,
            rgb_mean=mean, rgb_spatial_std=std, finite=finite, content_pass=bool(content), passed=bool(framing and content)))
        bpy.data.images.remove(image)
    passed = all(x['passed'] for x in metrics)
    truth = work / 'truth.blend'
    scene.camera = bpy.data.objects.get('PlanA_View_0')
    bpy.ops.wm.save_as_mainfile(filepath=str(truth), check_existing=False)
    write(work / 'render_receipt.json', dict(success=passed, stage='render', renders=metrics,
        truth_blend=str(truth), render_elapsed_s=round(time.monotonic() - start, 3),
        framing_rule='area>=0.10 OR projected_foreground_bbox_long_edge>=0.55',
        material_source='original executed full script; no reference material/GLB substitutions',
        truth_protocol='four512px orthographic views;16samples Cycles CPU;original object materials;fixed studio lights'))
    if not passed:
        raise ValueError('render_framing_or_content_gate_failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['build', 'render'], required=True)
    parser.add_argument('--script', type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    args.work.mkdir(parents=True, exist_ok=True)
    try:
        (build if args.stage == 'build' else render)(args)
    except BaseException as error:
        write(args.work / (args.stage + '_failure.json'), dict(stage=args.stage, error_type=type(error).__name__,
              fingerprint=(type(error).__name__ + ':' + str(error))[:360]))
        traceback.print_exc()
        raise
