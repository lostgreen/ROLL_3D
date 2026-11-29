import hashlib
import json

import pytest
from PIL import Image

from v2s_integration.envs.reconstruction import ReconstructionEnv
from v2s_integration.ops.factory_tasks import prepare


def test_factory_input_preparation_is_atomic_and_uses_native_task(tmp_path):
    case = tmp_path / 'desk'
    case.mkdir()
    ref = case / 'ref.png'
    Image.new('RGB', (80, 60)).save(ref)
    brief = b'Build the desk from /workspace/ref.png.'
    (case / 'brief.txt').write_bytes(brief)
    task = {'case_id': 'desk', 'brief_file': 'brief.txt', 'brief_sha256': hashlib.sha256(brief).hexdigest(),
            'reference_images': [{'file': ref.name, 'sha256': hashlib.sha256(ref.read_bytes()).hexdigest(),
                                  'source_file_path': '/workspace/ref.png'}]}
    manifest, initial, output = (tmp_path / name for name in ('manifest.json', 'initial.blend', 'tasks'))
    initial.touch()
    manifest.write_text(json.dumps({'tasks': [task]}))
    assert prepare(manifest, initial, output) == 1
    prepared = output / 'desk.json'
    env = ReconstructionEnv(prepared, tmp_path / 'env', max_steps=25)
    assert env.task['instruction'] == 'Build the desk from ref:0.'
    assert env.task['references'] == [{'id': 'ref:0', 'image': str(ref)}]
    assert (env.render_options['width'], env.render_options['height']) == (640, 480)
    assert env.allow_camera_light_edits and env.task['episode_workdir']
    with pytest.raises(FileExistsError):
        prepare(manifest, initial, output)
    (case / 'brief.txt').write_text('changed')
    with pytest.raises(ValueError, match='SHA-256'):
        prepare(manifest, initial, tmp_path / 'second')
    assert not (tmp_path / 'second').exists()
