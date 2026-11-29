"""Mixed reference/render inspection uses public, currently attached evidence only."""
import base64
import io
import pytest
from PIL import Image

from v2s_integration.agent.api_context import APIContext, BOUNDED_OBSERVATION_POLICY
from v2s_integration.envs.render_slots import sync_public_render_slots
from v2s_integration.runtime.session import create_session, execute_validated, model_tools
from v2s_integration.tests.test_context_policy import environment, image, turn
from v2s_integration.tests.test_integration import MCP, action, make_env, setup


FULL = [0, 0, 1, 1]


@pytest.fixture
def image_session(tmp_path):
    reference = Image.new('RGBA', (16, 16), (128, 64, 32, 255))
    reference.paste((0, 255, 0, 255), (8, 0, 12, 16))
    reference.paste((255, 0, 0, 0), (12, 0, 16, 16))
    ref_path = tmp_path / 'ref.png'
    reference.save(ref_path)
    render = image(tmp_path, 'current', color=(100, 10, 200))
    session = create_session(dict(id='inspect', group='blender', budget={}, visible_tools=['image.inspect_batch']),
                             MCP(), tmp_path / 'artifacts', {'ref:0': str(ref_path)})
    session.public_render_slots.update({'render:observation_0': render['path'], 'render:latest': 'render:observation_0'})
    return session


def test_image_inspect_real_executor_mixed_sources_and_palette(image_session):
    items = [{'image_id': 'ref:0', 'bbox': FULL, 'sample_color': True, 'label': 'reference'},
             {'image_id': 'render:latest', 'bbox': FULL, 'label': 'current render'}]
    result, log = execute_validated(image_session, 'image.inspect_batch', {'items': items})
    assert result.status == 'succeeded' and log['executed']
    assert len(result.images) == len(result.artifact_ids) == 1
    preview = Image.open(io.BytesIO(base64.b64decode(result.images[0]['data'])))
    first, second = result.structured['items']
    assert first['index'] == 1 and second['index'] == 2
    assert second['image_id'] == 'render:observation_0' and 'dominant_colors' not in second
    colors = first['dominant_colors']
    assert [c['srgb_0_255'] for c in colors] == [[128, 64, 32], [0, 255, 0]]
    assert [c['area_fraction'] for c in colors] == pytest.approx([2 / 3, 1 / 3])
    assert colors[0]['linear_rgb_0_1'] == pytest.approx([0.2158605, 0.0512695, 0.0144438], abs=1e-7)
    panel = result.structured['contact_sheet']['panels'][1]
    x0, y0, x1, y1 = panel['image_pixels']
    assert preview.getpixel(((x0 + x1) // 2, (y0 + y1) // 2)) == (100, 10, 200)


@pytest.mark.parametrize('invalid_id', ['render:expired', 'tool:observation_1', '../private/answer.png',
                                        '/tmp/reference.png', 'file:///tmp/test.png', 'https://example.test/image'])
def test_image_inspect_rejects_nonpublic_ids_atomically(image_session, invalid_id):
    before = set(image_session.artifacts.root.iterdir())
    result, _ = execute_validated(image_session, 'image.inspect_batch', {'items': [
        {'image_id': 'ref:0', 'bbox': FULL}, {'image_id': invalid_id, 'bbox': FULL}]})
    assert result.error_type == 'invalid_arguments'
    assert set(image_session.artifacts.root.iterdir()) == before


def test_current_render_slots_follow_context_selection(tmp_path, image_session):
    env = environment(tmp_path)
    env.session = image_session
    env.model_tools = model_tools(image_session)
    context = APIContext(env)
    assert context.observation_policy == BOUNDED_OBSERVATION_POLICY
    assert 'image_inspect_batch' in context.system
    context.request_messages(env)
    assert set(env.session.public_render_slots) == {'render:observation_0', 'render:latest'}
    for step in range(1, 4):
        camera = 'A' if step % 2 else 'B'
        env.turns.append(turn(step, images=[image(tmp_path, f'camera_{step}', camera=camera)], camera=camera))
    sheet = image(tmp_path, 'inspection_sheet')
    env.turns.append(turn(4, tool='image.inspect_batch', images=[sheet]))
    sync_public_render_slots(env)
    assert set(env.session.public_render_slots) == {'render:observation_2', 'render:observation_3', 'render:latest'}
    assert env.session.public_render_slots['render:latest'] == 'render:observation_3'


def test_native_environment_binds_automatic_initial_render_before_tool_execution(setup, monkeypatch):
    task, _, _ = setup
    task.update(group='blender', visible_tools=['image.inspect_batch', 'render_scene_view', 'finish'])
    env = make_env(setup, monkeypatch)
    try:
        env.step(action('image.inspect_batch', {'items': [{'image_id': 'render:latest', 'bbox': FULL}]}))
        assert env.turns[-1]['feedback']['status'] == 'succeeded'
        assert len(env.turns[-1]['tool_images']) == 1
    finally:
        env.close()
