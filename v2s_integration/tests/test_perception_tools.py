import json
import pytest
from jsonschema import Draft202012Validator
from v2s_integration.agent.actions import parse_action
from PIL import Image

from v2s_integration.runtime.session import PERCEPTION_TOOLS, create_session, execute_validated, model_tools
from v2s_integration.tests.test_integration import MCP


def session(tmp_path, **options):
    img = tmp_path / 'ref.png'
    Image.new('RGB', (8, 8)).save(img)
    return create_session({'id': 'probe', 'group': 'blender', 'budget': {}, **options}, MCP(), tmp_path / 'art', {'ref:0': str(img)})


def test_opt_in_and_restricted_subsets(tmp_path):
    old = session(tmp_path)
    assert set(PERCEPTION_TOOLS).intersection(t['function']['name'] for t in model_tools(old)) == {'image.inspect_batch'}
    active = session(tmp_path, perception_profile='active_3d_v1')
    assert set(PERCEPTION_TOOLS).issubset(t['function']['name'] for t in model_tools(active))
    names = {t['function']['name'] for t in model_tools(active)}
    assert names.isdisjoint({'reference.crop', 'reference.inspect_batch', 'scene.camera_probe'})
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


def test_active_examples_and_simple_camera_schemas(tmp_path):
    s = session(tmp_path, perception_profile='active_3d_v1')
    for tool in model_tools(s):
        fn = tool['function']
        if fn['name'] not in PERCEPTION_TOOLS:
            continue
        arguments = fn['description'].split('Example arguments: ', 1)[1].split('. Example syntax', 1)[0]
        args = json.loads(arguments)
        Draft202012Validator(fn['parameters']).validate(args)
        native = fn['description'][fn['description'].index('<tool_call>'):]
        assert parse_action(native, 1, s.registry).arguments == args
        if fn['name'] in {'scene.project_camera', 'scene.pick_pixels'}:
            assert not {'allOf', 'anyOf', 'if', 'then', 'else', 'not'} & fn['parameters'].keys()
            assert 'mode' not in fn['parameters']['properties']


@pytest.mark.parametrize(('name', 'args'), [
    ('scene.pick_pixels', {'pixels': [[0.5, 0.5]], 'object_names': ['Box']}),
    ('scene.project_camera', {'pixels': [[0.5, 0.5]]}),
    ('scene.project_camera', {}),
    ('scene.pick_pixels', {'camera': 'Camera', 'view': 'active_camera', 'pixels': [[0.5, 0.5]]}),
    ('scene.spatial_check', {'offset': 12, 'object_names': ['Box']}),
])
def test_ambiguous_or_mixed_arguments_skip_blender(tmp_path, name, args):
    s = session(tmp_path, perception_profile='active_3d_v1')
    before = len(s.blender.mcp.calls)
    result, _ = execute_validated(s, name, args)
    assert result.status == 'rejected' and result.error_type == 'invalid_arguments'
    assert len(s.blender.mcp.calls) == before
