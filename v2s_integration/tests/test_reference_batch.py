"""Batch observation pixels, artifact reuse, and native DeepSeek call boundaries."""
import base64
import io
import json

import pytest
from PIL import Image

from v2s_integration.agent.actions import parse_action
from v2s_integration.rollout.api import decode_action, tools_for_api
from v2s_integration.runtime.session import create_session, execute_validated, model_tools
from v2s_integration.tests.test_integration import MCP, Backend


COLORS = ['red', 'green', 'blue', 'yellow', 'purple', 'orange']


@pytest.fixture
def batch_session(tmp_path):
    image = Image.new('RGB', (360, 180))
    for index, color in enumerate(COLORS):
        image.paste(color, (index * 60, 0, (index + 1) * 60, 180))
    path = tmp_path / 'reference.png'
    image.save(path)
    session = create_session({'id': 'batch', 'group': 'hunyuan', 'budget': {}}, MCP(),
                             tmp_path / 'artifacts', {'ref:0': str(path)}, backend=Backend())
    return session, image


def regions(n):
    return [{'reference_image': 'ref:0', 'bbox': [i / 6, 0, (i + 1) / 6, 1],
             'label': f'object {i + 1}'} for i in range(n)]


@pytest.mark.parametrize('count', [1, 2, 4, 6])
def test_batch_returns_one_labeled_sheet_and_exact_reusable_crops(batch_session, count):
    session, source = batch_session
    result, log = execute_validated(session, 'reference.inspect_batch', {'items': regions(count)})
    assert result.status == 'succeeded' and log['executed']
    assert len(result.images) == 1 and len(result.artifact_ids) == count + 1
    sheet = Image.open(io.BytesIO(base64.b64decode(result.images[0]['data'])))
    assert max(sheet.size) <= 1024
    metadata = result.structured['contact_sheet']
    assert sheet.size == tuple(metadata['size'])
    assert metadata['rows'] == (2 if count <= 4 else 3)
    for item, panel in zip(result.structured['items'], metadata['panels']):
        assert item['index'] == panel['index'] and item['label'] == f'object {item["index"]}'
        path = session.artifacts.root / (item['reference_image'] + '.png')
        with Image.open(path) as crop:
            expected = source.convert('RGBA').crop(item['bbox_pixels'])
            assert crop.size == expected.size and crop.tobytes() == expected.tobytes()
            x1, y1, x2, y2 = panel['image_pixels']
            assert sheet.getpixel(((x1 + x2) // 2, (y1 + y2) // 2)) == expected.getpixel((expected.width // 2, expected.height // 2))[:3]
        manifest = json.loads(path.with_suffix('.manifest.json').read_text())
        assert manifest['tool_name'] == 'reference.inspect_batch'
        assert manifest['normalization']['bbox_pixels'] == item['bbox_pixels']
        assert manifest['sha256'] == item['sha256']
    # Reuse the exact single crop for the real generation provider, not the sheet.
    generated, _ = execute_validated(session, 'asset.generate_3d_from_image',
                                    {'reference_image': result.structured['items'][0]['reference_image'],
                                     'texture': False})
    assert generated.status == 'succeeded'


@pytest.mark.parametrize('items', [
    [], regions(6) + regions(1),
    [*regions(1), {'reference_image': 'unknown', 'bbox': [0, 0, 1, 1]}],
    [*regions(1), {'reference_image': 'ref:0', 'bbox': [1, 0, 0, 1]}],
    [*regions(1), {'reference_image': 'ref:0', 'bbox': [0, 0, .001, 1]}],
    [{'reference_image': 'ref:0', 'bbox': [0, 0, float('nan'), 1]}],
    [{'reference_image': 'ref:0', 'bbox': [False, 0, 1, 1]}],
    [{'reference_image': 'ref:0', 'bbox': [0, 0, 1, 1], 'label': 'bad\nlabel'}],
])
def test_invalid_batch_creates_no_partial_artifacts(batch_session, items):
    session, _ = batch_session
    before = set(session.artifacts.root.iterdir())
    result, _ = execute_validated(session, 'reference.inspect_batch', {'items': items})
    assert result.status == 'rejected' and result.error_type == 'invalid_arguments'
    assert not result.images and not result.artifact_ids
    assert set(session.artifacts.root.iterdir()) == before


def test_native_api_batch_is_one_valid_decision_and_keeps_multi_call_rejection(batch_session):
    session, _ = batch_session
    tools, aliases = tools_for_api(model_tools(session))
    assert any(t['function']['name'] == 'reference_inspect_batch' for t in tools)
    message = {'tool_calls': [{'id': 'ds_batch_1', 'type': 'function', 'function': {
        'name': 'reference_inspect_batch', 'arguments': json.dumps({'items': regions(6)})}}]}
    action = decode_action(message, aliases)
    parsed = parse_action(action, 1, session.registry)
    assert parsed.name == 'reference.inspect_batch' and len(parsed.arguments['items']) == 6
    result, _ = execute_validated(session, parsed.name, parsed.arguments)
    assert result.status == 'succeeded' and len(result.images) == 1
    with pytest.raises(ValueError, match='Exactly one'):
        decode_action({'tool_calls': message['tool_calls'] * 2}, aliases)
