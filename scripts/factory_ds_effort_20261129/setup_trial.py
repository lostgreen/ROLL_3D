"""Assemble an isolated native ROLL-3D runtime and paired public task manifests on A800."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT.parent / 'ds_batch_observation_20261128'
BLENDER = '/m2v_intern/xuboshen/zgw/astra_scene_lab/tools/blender-4.5.12/blender'
ARMS = ('low', 'high')
TOOLS = ('execute_blender_code', 'reference.crop', 'image.inspect_batch', 'render_scene_view',
         'scene.list_objects', 'scene.camera_probe', 'scene.spatial_check', 'scene.inspect_material', 'finish')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    if (ROOT / 'runs').exists():
        raise RuntimeError('Existing paired episodes use their frozen runtime')
    source = ROOT / 'source'
    vendor = source / 'v2s_integration/runtime/vendor'
    shutil.copytree(PREVIOUS / 'source/v2s_integration', source / 'v2s_integration',
                    dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    roll = source / 'roll'
    if not roll.exists():
        roll.symlink_to((PREVIOUS / 'source/roll').resolve(), target_is_directory=True)
    shutil.copytree(ROOT / 'overlay/v2s_integration', source / 'v2s_integration', dirs_exist_ok=True)
    # Reapply the previous Linux CPU inspection patch to the updated addon.
    addon = vendor / 'blender-mcp/addon.py'
    old = (PREVIOUS / 'source/v2s_integration/runtime/vendor/blender-mcp/addon.py').read_text().splitlines()
    cpu = (PREVIOUS / 'cpu_runtime/blender-mcp/addon.py').read_text().splitlines()
    import difflib
    changes = [(a, b, c, d) for op, a, b, c, d in difflib.SequenceMatcher(None, old, cpu).get_opcodes()
               if op != 'equal']
    assert len(changes) == 1
    a, b, c, d = changes[0]
    before, after = '\n'.join(old[a:b]), '\n'.join(cpu[c:d])
    text = addon.read_text()
    assert text.count(before) == 1 and 'temporary.render.engine' in before
    addon.write_text(text.replace(before, after))
    files = sorted((ROOT / 'inputs').glob('*/brief.txt'))
    if len(files) != 5:
        raise ValueError('Five frozen public cases required')
    tasks = []
    for brief in files:
        case = brief.parent
        references = list(case.glob('reference_0.*'))
        assert len(references) == 1
        ref = references[0]
        with Image.open(ref) as img:
            img.verify()
        with Image.open(ref) as img:
            w, h = img.size
        dimensions = [max(2, round(640 * side / max(w, h))) for side in (w, h)]
        output = ROOT / 'public' / case.name
        output.mkdir(parents=True, exist_ok=True)
        s0 = output / 'empty.blend'
        subprocess.run([BLENDER, '-b', '-noaudio', '--factory-startup', '--python-exit-code', '1',
                        '--python', str(ROOT / 'code/empty.py'), '--', str(s0), *map(str, dimensions)],
                       check=True, stdout=subprocess.DEVNULL)
        assert s0.stat().st_size > 0
        task = dict(id=case.name, group='blender', instruction=brief.read_text().strip(), references=[
            {'id':'ref:0', 'image':str(ref)}], initial_blend=str(s0), observation_camera='Camera',
            blender_bin=BLENDER, image_size=max(dimensions), render_dimensions=dimensions,
            perception_profile='active_3d_v1', visible_tools=list(TOOLS),
            api_observation_policy='latest_render_and_transient_tool_v1', budget={'max_wall_seconds':10800})
        save(output / 'task.json', task)
        tasks.append(dict(id=case.name, reference_sha256=digest(ref), brief_sha256=digest(brief),
                          s0_sha256=digest(s0), reference_size=[w,h], render_size=dimensions))
    cfg = json.loads((PREVIOUS / 'config.json').read_text())
    assert cfg['max_steps'] == 25 and cfg['parameters']['thinking']['type'] == 'enabled'
    source_files = sorted(p for p in source.joinpath('v2s_integration').rglob('*.py') if p.is_file())
    manifest = dict(tasks=tasks, tools=TOOLS, model=cfg['model'], arms=ARMS, max_decisions=25,
                    max_tokens=32768, wall_seconds=10800, concurrency=2, history='native_tool_history',
                    source_sha256={str(p.relative_to(source)):digest(p) for p in source_files},
                    transport_sha256=digest(PREVIOUS/'code/original_nonstream_transport.py'))
    save(ROOT / 'protocol.json', manifest)
    print('prepared', len(tasks), 'cases', len(source_files), 'source files', flush=True)


if __name__ == '__main__':
    prepare()
