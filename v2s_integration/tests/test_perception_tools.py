import json
import pytest
from PIL import Image

from v2s_integration.runtime.session import PERCEPTION_TOOLS, create_session, execute_validated, model_tools
from v2s_integration.tests.test_integration import MCP


def session(tmp_path, **options):
    img = tmp_path / 'ref.png'
    Image.new('RGB', (8, 8)).save(img)
    return create_session({'id': 'probe', 'group': 'blender', 'budget': {}, **options}, MCP(), tmp_path / 'art', {'ref:0': str(img)})


def test_opt_in_and_restricted_subsets(tmp_path):
    old = session(tmp_path)
    assert set(PERCEPTION_TOOLS).isdisjoint(t['function']['name'] for t in model_tools(old))
    active = session(tmp_path, perception_profile='active_3d_v1')
    assert set(PERCEPTION_TOOLS).issubset(t['function']['name'] for t in model_tools(active))
    selected = session(tmp_path, visible_tools=['scene.camera_probe', 'finish'])
    assert {t['function']['name'] for t in model_tools(selected)} == {'scene.camera_probe', 'finish'}
    with pytest.raises(ValueError):
        session(tmp_path, visible_tools=['asset.search'])


@pytest.mark.parametrize('args', [
    {'mode': 'pick_pixels', 'pixels': [[-1, .5]]}, {'mode': 'pick_pixels', 'pixels': [[.2, .3]], 'max_hits': 5},
    {'mode': 'project'}, {'mode': 'project', 'pixels': [[.5, .5]]},
    {'mode': 'project', 'world_points': [[0, 0, 0]], 'view': 'last_render', 'camera': 'Camera'},
])
def test_invalid_probe_never_executes(tmp_path, args):
    s = session(tmp_path, visible_tools=['scene.camera_probe'])
    before = len(s.blender.mcp.calls)
    result, log = execute_validated(s, 'scene.camera_probe', args)
    assert log['executed'] is False and result.error_type == 'invalid_arguments'
    assert len(s.blender.mcp.calls) == before


def test_backend_replacement_and_readonly_result(tmp_path):
    s = session(tmp_path, visible_tools=['scene.spatial_check'])
    mcp = MCP()
    s.replace_blender(mcp)
    mcp.call_tool_rich = lambda name, args: {'text': 'Code executed successfully: {"objects":[]}',
                                               'structured': {'scene_delta': {'changed': []}}}
    result, log = execute_validated(s, 'scene.spatial_check', {})
    assert log['executed'] and json.loads(result.text) == {'objects': []} and result.structured == {}
