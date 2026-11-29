"""Render Teacher5's two fixed cameras on an isolated, read-only submitted scene."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import bpy
    from mathutils import Matrix
    parser = argparse.ArgumentParser()
    for key in ('blend', 'task', 'frozen', 'cutaway-script', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--scene', required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    task = json.loads(args.task.read_text())
    row = next(r for r in json.loads(args.frozen.read_text())['rows'] if r['id'] == args.scene)
    cameras = task['public_camera_protocol']['cameras']
    assert len(cameras) == len(row['public_views']) == 2
    # Same trusted cutaway functions used in the historical Teacher5 export.
    template = ast.parse(args.cutaway_script.read_text())
    names = {'bounds', 'candidates', 'camera_transparent_material', 'apply_cutaway'}
    functions = [node for node in template.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    scope = {'re': re}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(args.cutaway_script), 'exec'), scope)
    source_hash = digest(args.blend)
    args.output.mkdir(parents=True, exist_ok=True)
    views = []
    for i, config in enumerate(cameras):
        bpy.ops.wm.open_mainfile(filepath=str(args.blend), use_scripts=False, load_ui=False)
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'
        scene.cycles.device = 'CPU'
        scene.cycles.samples = 12
        scene.cycles.seed = 20261120
        scene.cycles.use_denoising = True
        scene.render.threads_mode = 'FIXED'
        scene.render.threads = 4
        scene.render.resolution_x, scene.render.resolution_y = 640, 480
        scene.render.resolution_percentage = 100
        scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
        scene.render.use_border = scene.render.film_transparent = False
        scene.render.image_settings.file_format = 'JPEG'
        scene.render.image_settings.color_mode = 'RGB'
        scene.render.image_settings.quality = 90
        camera_data = bpy.data.cameras.new('FixedComparisonCamera')
        camera = bpy.data.objects.new(camera_data.name, camera_data)
        scene.collection.objects.link(camera)
        scene.camera = camera
        camera.matrix_world = Matrix(config['matrix_world'])
        camera_data.lens = config['lens_mm']
        camera_data.sensor_width = config['sensor_width_mm']
        camera_data.sensor_fit = config['sensor_fit']
        camera_data.clip_start, camera_data.clip_end = .05, 200
        raw = args.output / f'raw_public_{i}.jpg'
        aux = args.output / f'public_{i}.jpg'
        scene.render.filepath = str(raw)
        bpy.ops.render.render(write_still=True)
        changed = scope['apply_cutaway'](scene, row['public_views'][i])
        scene.render.filepath = str(aux)
        bpy.ops.render.render(write_still=True)
        views.append(dict(view=i, camera=config, raw_sha256=digest(raw), cutaway_sha256=digest(aux), cutaway_objects=changed))
    if digest(args.blend) != source_hash:
        raise RuntimeError('Submitted blend changed during review export')
    receipt = dict(scene=args.scene, source_sha256=source_hash, views=views)
    (args.output / 'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
