"""Student and native API select the same bounded images through 25 decisions."""
import base64
import copy
import json
from pathlib import Path

import pytest

from v2s_integration.agent.api_context import APIContext, api_payload, check_budget, BOUNDED_OBSERVATION_POLICY
from v2s_integration.agent.messages import build_messages
from v2s_integration.tests.test_context_policy import environment, image, turn


@pytest.mark.parametrize('protocol', ['chat', 'responses'])
def test_batch_image_expires_but_native_calls_reasoning_and_results_remain(tmp_path, protocol):
    env = environment(tmp_path)
    env.initial_images.append(image(tmp_path, 'S0_B', camera='B'))
    env.current_images = env.initial_images
    env.model_tools = [{'function': {'name': 'reference.inspect_batch'}}]
    context = APIContext(env)
    assert context.observation_policy == BOUNDED_OBSERVATION_POLICY
    previous_sheet_url = None
    for step in range(1, 26):
        name = 'reference.inspect_batch' if step % 2 else 'scene.list_objects'
        images = [image(tmp_path, f'sheet_{step}', color=(step * 7, step * 9, step * 5))] if step % 2 else []
        current = turn(step, tool=name, images=images,
                       feedback=json.dumps({'items': [{'reference_image': f'crop_{step}'}]}))
        current['scene_state'] = copy.deepcopy(env.public_state)
        current['call']['arguments'] = {'items': []} if images else {}
        env.turns.append(current)
        alias = name.replace('.', '_')
        native = {'role': 'assistant', 'content': '', 'reasoning_content': f'native_reasoning_{step}',
                  'tool_calls': [{'id': f'call_{step}', 'type': 'function', 'function': {
                      'name': alias, 'arguments': json.dumps(current['call']['arguments'])}}],
                  '_responses_output': [
                      {'type': 'reasoning', 'encrypted_content': f'opaque_{step}'},
                      {'type': 'function_call', 'call_id': f'call_{step}', 'name': alias,
                       'arguments': json.dumps(current['call']['arguments'])}]}
        context.append(native, current)
        before = copy.deepcopy(context.messages)
        messages = context.request_messages(env)
        assert context.messages == before
        payload = api_payload(messages, [], model='offline', protocol=protocol, cache_key='batch', max_output_tokens=128, replay_reasoning=True)
        check_budget(payload, max_images=5)
        urls = [part['image_url']['url'] for message in messages if isinstance(message.get('content'), list)
                for part in message['content'] if part['type'] == 'image_url']
        assert len(urls) == (5 if images else 4)
        _, pictures, refs, state = build_messages(env)
        assert len(pictures) == len(urls)
        assert [base64.b64decode(url.split(',', 1)[1]) for url in urls] == [Path(r['path']).read_bytes() for r in refs]
        wire = json.dumps(payload)
        if previous_sheet_url is not None:
            assert previous_sheet_url not in wire
        if images:
            previous_sheet_url = 'data:image/png;base64,' + base64.b64encode(Path(images[0]['path']).read_bytes()).decode()
            assert previous_sheet_url in wire
            assert state['context_policy']['images'][-1]['kind'] == 'tool'
        assert 'crop_1' in wire  # Structured observation survives expiration.
        assert ('native_reasoning_1' if protocol == 'chat' else 'opaque_1') in wire
        assert len([m for m in messages if m['role'] == 'tool']) == step
    # A text-budget checkpoint must not resurrect an expired sheet either.
    context.checkpoint(env)
    last = context.request_messages(env)
    assert context.observation_policy == BOUNDED_OBSERVATION_POLICY
    assert len([p for m in last if isinstance(m.get('content'), list)
                for p in m['content'] if p['type'] == 'image_url']) == 5


def test_bounded_image_policy_accepts_three_reference_slots(tmp_path):
    env = environment(tmp_path)
    env.reference_refs.append(image(tmp_path, 'third_reference'))
    env.model_tools = [{'function': {'name': 'reference.inspect_batch'}}]
    ctx = APIContext(env)
    messages = ctx.request_messages(env)
    assert sum(p['type'] == 'image_url' for m in messages if isinstance(m['content'], list)
               for p in m['content']) <= 5
    assert len([p for p in messages[1]['content'] if p['type'] == 'image_url']) == 3
