"""Offline API history regression tests; no model, Blender, or credentials."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from v2s_integration.agent.api_context import APIContext, api_payload, check_budget, state_patch


def apply_patch(value, ops):
    value = copy.deepcopy(value)
    for op in ops:
        if op['path'] == '':
            value = copy.deepcopy(op['value'])
            continue
        keys = [p.replace('~1', '/').replace('~0', '~') for p in op['path'].split('/')[1:]]
        parent = value
        for key in keys[:-1]:
            parent = parent[int(key)] if isinstance(parent, list) else parent[key]
        key = keys[-1]
        if isinstance(parent, list):
            if op['op'] == 'remove':
                parent.pop(int(key))
            elif op['op'] == 'add':
                parent.insert(len(parent) if key == '-' else int(key), copy.deepcopy(op['value']))
            else:
                parent[int(key)] = copy.deepcopy(op['value'])
        elif op['op'] == 'remove':
            del parent[key]
        else:
            parent[key] = copy.deepcopy(op['value'])
    return value


class APIContextTests(unittest.TestCase):
    def setUp(self):
        self.env = SimpleNamespace(system_prompt='system', task_prompt='task', reference_refs=[],
            initial_images=[], current_images=[], public_state={'objects': [{'name': 'cube', 'x': 0}]})
        self.context = APIContext(self.env)
        self.native = {'role': 'assistant', 'content': '', 'tool_calls': [
            {'id': 'call_native_1', 'type': 'function', 'function': {'name': 'inspect', 'arguments': '{}'}}],
            '_responses_output': [{'type': 'reasoning', 'id': 'rs1', 'encrypted_content': 'opaque'},
                                  {'type': 'function_call', 'call_id': 'call_native_1', 'id': 'fc1', 'name': 'inspect', 'arguments': '{}'}]}

    def turn(self, step=1, state=None):
        return {'step': step, 'call': {'name': 'inspect'}, 'feedback': {'text': 'ok', 'status': 'success'},
                'scene_state': copy.deepcopy(self.env.public_state if state is None else state),
                'scene_images': [], 'tool_images': []}

    def payload(self):
        return api_payload(self.context.messages, [], model='test', protocol='responses',
                           cache_key='stable', max_output_tokens=1024, effort='low')

    def test_readonly_keeps_entire_native_prefix(self):
        first = self.payload()
        self.context.append(self.native, self.turn())
        second = self.payload()
        self.assertEqual(first['input'], second['input'][:len(first['input'])])
        self.assertEqual(second['input'][len(first['input']):len(first['input']) + 2], self.native['_responses_output'])
        self.assertEqual(self.context.version, 0)
        self.assertEqual(second['reasoning']['effort'], 'low')
        self.assertEqual(second['input'][-2]['call_id'], 'call_native_1')
        self.native['_responses_output'][0]['encrypted_content'] = 'mutated'
        self.assertIn('opaque', json.dumps(self.context.messages))

    def test_patch_roundtrip_deletion_lists_escaped_keys_and_types(self):
        cases = [({'a/b': {'~': [1, 2, 3]}, 'gone': True}, {'a/b': {'~': [4]}, 'new': None}),
                 ([{'x': 1}], [{'x': 2}, {'y': 3}]), ({'x': False}, {'x': 0}), ([], {'new': []})]
        for before, after in cases:
            self.assertEqual(apply_patch(before, state_patch(before, after)), after)

    def test_failed_tool_partial_edit_is_observed(self):
        changed = {'objects': [{'name': 'cube', 'x': 2}]}
        turn = self.turn(state=changed)
        turn['feedback']['status'] = 'failed'
        self.context.append(self.native, turn)
        data = json.loads(self.context.messages[-1]['content'][0]['text'])
        initial = json.loads(self.context.messages[2]['content'][0]['text'])
        self.assertEqual(apply_patch(initial['public_scene_state'], data['scene_patch']),
                         {'objects': {'cube': changed['objects'][0]}})
        self.assertEqual(self.context.version, 1)

    def test_deleting_first_of_500_objects_emits_one_remove(self):
        names = ['沙袋', *(f'Lamp{i}' for i in range(499))]
        self.env.public_state = {'objects': [{'name': n, 'location': [4.900000095367432, 0, 0]}
                                             for n in names]}
        context = APIContext(self.env)
        snapshot = json.loads(context.messages[2]['content'][0]['text'])['public_scene_state']
        self.assertEqual(snapshot['objects']['Lamp0']['location'][0], 4.9)
        current = {'objects': list(reversed(self.env.public_state['objects'][1:]))}
        context.append(self.native, self.turn(state=current))
        patch = json.loads(context.messages[-1]['content'][0]['text'])['scene_patch']
        self.assertEqual(patch, [{'op': 'remove', 'path': '/objects/沙袋'}])
        self.assertEqual(apply_patch(snapshot, patch), context.scene)
        self.assertEqual(self.env.public_state['objects'][0]['location'][0], 4.900000095367432)

    def test_rounding_rename_and_checkpoint_share_the_wire_state(self):
        raw = {'objects': [{'name': 'A/B~C', 'parent': None, 'location': [0.50000001],
                            'world_location': [0.50000001]},
                           {'name': 'Cam', 'type': 'CAMERA', 'matrix_world': [[0.123456789]]}]}
        self.env.public_state = raw
        context = APIContext(self.env)
        projected = json.loads(context.messages[2]['content'][0]['text'])['public_scene_state']
        self.assertNotIn('world_location', projected['objects']['A/B~C'])
        self.assertEqual(projected['objects']['Cam'], raw['objects'][1])
        current = copy.deepcopy(raw)
        current['objects'][0].update(location=[0.50000002], world_location=[0.50000002])
        turn = self.turn(state=current)
        turn['feedback'].update(text='printed: 4.900000095367432',
                                structured={'scene_delta': {'delta_location': [4.900000095367432]}})
        context.append(self.native, turn)
        feedback = json.loads(context.messages[-2]['content'])
        self.assertEqual(feedback['structured']['scene_delta']['delta_location'], [4.9])
        self.assertEqual(feedback['text'], turn['feedback']['text'])
        delta = json.loads(context.messages[-1]['content'][0]['text'])
        self.assertEqual((delta['scene_patch'], delta['scene_version']), ([], 0))
        current['objects'][0]['name'] = 'D~/E'
        context.append(self.native, self.turn(2, current))
        delta = json.loads(context.messages[-1]['content'][0]['text'])
        self.assertEqual([op['path'] for op in delta['scene_patch']], ['/objects/A~1B~0C', '/objects/D~0~1E'])
        replayed = apply_patch(projected, delta['scene_patch'])
        context.checkpoint(self.env)
        checkpoint = json.loads(context.messages[-1]['content'][0]['text'])
        self.assertEqual(checkpoint['public_scene_state'], replayed)
        self.assertEqual(checkpoint['scene_version'], 1)

    def test_ambiguous_names_preserve_all_rows_and_roundtrip(self):
        state = json.loads(self.context.messages[2]['content'][0]['text'])['public_scene_state']
        rows = [{'name': 'cube'}, {'name': 'cube', 'type': 'LIGHT'}]
        for step, objects in enumerate((rows, [{'type': 'MESH'}], []), 1):
            self.context.append(self.native, self.turn(step, {'objects': objects}))
            delta = json.loads(self.context.messages[-1]['content'][0]['text'])
            state = apply_patch(state, delta['scene_patch'])
            self.assertEqual(state['objects'], objects if objects else {})

    def test_reject_duplicate_append(self):
        self.context.append(self.native, self.turn())
        before = copy.deepcopy(self.context.messages)
        with self.assertRaises(ValueError):
            self.context.append(self.native, self.turn())
        self.assertEqual(before, self.context.messages)

    def test_resolve_all_rejected_native_calls(self):
        native = copy.deepcopy(self.native)
        native['tool_calls'].append({**copy.deepcopy(native['tool_calls'][0]), 'id': 'second'})
        turn = self.turn()
        turn['call'] = None
        turn['feedback']['status'] = 'rejected'
        self.context.append(native, turn)
        self.assertEqual([m['tool_call_id'] for m in self.context.messages if m['role'] == 'tool'], ['call_native_1', 'second'])

    def test_checkpoint_snapshot_and_new_phase(self):
        self.context.append(self.native, self.turn())
        self.context.checkpoint(self.env)
        state = json.loads(self.context.messages[-1]['content'][0]['text'])
        self.assertEqual(state['public_scene_state'], {'objects': {'cube': self.env.public_state['objects'][0]}})
        self.assertEqual(state['checkpoint']['completed_steps'], 1)
        self.assertEqual(self.context.checkpoints, 1)
        self.assertFalse(any(m['role'] == 'tool' for m in self.context.messages))

    def test_final_payload_budget_includes_native_reasoning(self):
        self.native['_responses_output'][0]['encrypted_content'] = 'x' * 10001
        self.context.append(self.native, self.turn())
        metrics = check_budget(self.payload(), max_text_bytes=10000)
        self.assertGreater(metrics['text_bytes'], 10000)
        self.assertIn('warnings', metrics)
        with self.assertRaises(ValueError):
            check_budget(self.payload(), max_wire_bytes=10000)

    def test_identical_image_not_repeated_or_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'image.png'
            path.write_bytes(b'image fixture')
            ref = {'path': str(path), 'label': 'same'}
            self.env.initial_images = [ref]
            context = APIContext(self.env)
            before = copy.deepcopy(context.messages)
            turn = self.turn()
            turn['scene_images'] = [ref]
            context.append(self.native, turn)
            self.assertEqual(context.messages[:len(before)], before)
            self.assertEqual(len(context.messages[-1]['content']), 1)


if __name__ == '__main__':
    unittest.main()


def test_chat_reasoning_policy_changes_only_wire_representation():
    archive = [{'role': 'system', 'content':'sys'},
               {'role':'assistant','content':'', 'reasoning':'private reasoning',
                'reasoning_content':'private reasoning', 'tool_calls':[{'id':'call1'}]}]
    kwargs = dict(messages=archive, tools=[], model='test', protocol='chat', max_output_tokens=10, cache_key='test')
    wire = api_payload(**kwargs)['messages'][1]
    assert wire == {'role':'assistant','content':'','tool_calls':[{'id':'call1'}]}
    assert api_payload(**kwargs, replay_reasoning=True)['messages'] == archive


def test_feedback_retains_parseable_json_and_full_checkpoint_ledger():
    fixture = APIContextTests()
    fixture.setUp()
    large = json.dumps({'items': ['x' * 19000]})
    for n in range(1, 36):
        turn = fixture.turn(n)
        turn['feedback']['text'] = large
        fixture.context.append(fixture.native, turn)
    feedback = json.loads(fixture.context.messages[-2]['content'])
    assert json.loads(feedback['text']) == json.loads(large)
    fixture.context.checkpoint(fixture.env)
    snapshot = json.loads(fixture.context.messages[-1]['content'][0]['text'])
    assert len(snapshot['checkpoint']['prior_actions']) == 35


def test_image_encoding_controls_apply_to_both_protocols():
    import base64
    import io
    from PIL import Image
    raw = io.BytesIO()
    Image.new('RGB', (3, 2), (255, 0, 0)).save(raw, 'PNG')
    archive = [{'role':'system','content':'s'}, {'role':'user','content':[{'type':'image_url','image_url':{
        'detail':'high', 'url':'data:image/png;base64,'+base64.b64encode(raw.getvalue()).decode()}}]}]
    for protocol in ('chat','responses'):
        payload = api_payload(archive, [], model='test', protocol=protocol, cache_key='test',
                              max_output_tokens=20, image_format='jpeg', stream=False)
        assert not payload['stream'] and 'stream_options' not in payload
        if protocol == 'chat':
            url = payload['messages'][1]['content'][0]['image_url']['url']
        else:
            url = payload['input'][0]['content'][0]['image_url']
        assert url.startswith('data:image/jpeg;base64,')
        with Image.open(io.BytesIO(base64.b64decode(url.split(',')[1]))) as im:
            assert im.format == 'JPEG' and im.size == (3,2)
    assert archive[1]['content'][0]['image_url']['url'].startswith('data:image/png;')


def test_complete_scene_listing_points_to_equivalent_scene_without_discarding_other_keys():
    fixture = APIContextTests()
    fixture.setUp()
    turn = fixture.turn()
    turn['feedback'].update(tool_name='scene.list_objects', text='Code executed successfully: '+json.dumps(turn['scene_state']))
    fixture.context.append(fixture.native, turn)
    summary = json.loads(json.loads(fixture.context.messages[-2]['content'])['text'])
    assert summary['object_count'] == len(turn['scene_state']['objects'])
    assert 'objects_source' in summary
    assert 'cube' in fixture.context.messages[2]['content'][0]['text']
