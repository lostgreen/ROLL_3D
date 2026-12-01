"""Native API history with a versioned observation policy.

The archive is append-only. The bounded wire view substitutes historical images
and attaches selected current observations; native assistant/tool exchanges stay intact.
"""
import base64
import copy
import hashlib
import io
import json
from pathlib import Path
from v2s_integration.agent.observation_format import format_feedback, format_public_scene_state
from v2s_integration.agent.tool_names import api_tool_name, format_api_tool_names
from v2s_integration.envs.render_slots import sync_public_render_slots


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


SCENE_STATE_FORMAT = 'named_objects_round4_v1'


def _scene_for_api(raw_state):
    """Round public geometry before diffing. Key only the scene's object list."""
    state = format_public_scene_state(raw_state)
    objects = state.get('objects')
    if isinstance(objects, list):
        by_name = {}
        for obj in objects:
            name = obj.get('name') if isinstance(obj, dict) else None
            if not isinstance(name, str) or not name or name in by_name:
                # Ambiguous names (e.g. linked assets) must not discard a row.
                return state
            by_name[name] = obj
        state['objects'] = by_name
    return state


def state_patch(before, after, path=''):
    """Deterministic RFC 6902 subset; also captures partial edits on tool failure."""
    if type(before) is not type(after):
        return [{'op': 'replace', 'path': path, 'value': copy.deepcopy(after)}]
    if isinstance(before, dict):
        escape = lambda key: key.replace('~', '~0').replace('/', '~1')
        result = [{'op': 'remove', 'path': path + '/' + escape(k)}
                  for k in sorted(before.keys() - after.keys())]
        for key in sorted(after):
            child = path + '/' + escape(key)
            if key not in before:
                result.append({'op': 'add', 'path': child, 'value': copy.deepcopy(after[key])})
            else:
                result.extend(state_patch(before[key], after[key], child))
        return result
    if isinstance(before, list):
        common = min(len(before), len(after))
        result = []
        for index in range(common):
            result.extend(state_patch(before[index], after[index], path + '/' + str(index)))
        for index in range(len(before) - 1, common - 1, -1):
            result.append({'op': 'remove', 'path': path + '/' + str(index)})
        for item in after[common:]:
            result.append({'op': 'add', 'path': path + '/-', 'value': copy.deepcopy(item)})
        return result
    return [] if before == after else [{'op': 'replace', 'path': path, 'value': copy.deepcopy(after)}]


def image_content(text, refs, seen=None):
    parts = [{'type': 'text', 'text': text}]
    for ref in refs:
        raw = Path(ref['path']).read_bytes()
        identity = hashlib.sha256(raw).hexdigest()
        if seen is not None:
            if identity in seen:
                continue
            seen.add(identity)
        parts.extend([{'type': 'text', 'text': ref.get('label', 'Observation')},
                      {'type': 'image_url', 'image_url': {
                          'url': 'data:image/png;base64,' + base64.b64encode(raw).decode(),
                          'detail': 'high'}}])
    return parts


CONTEXT_RULES = '''API context protocol: the initial public_scene_state is a snapshot.
Later scene_patch entries are JSON Patch operations applied in order to that snapshot.
An unchanged scene_version means the public observation is unchanged. Previously shown images remain
in history; no new image means reuse the previous observation. Tool errors can still
partially change the scene; trust scene_patch. Issue exactly one native function
call per decision. Do not encode tool calls in XML or Markdown.'''

APPEND_ONLY_POLICY = 'append_only_snapshot_delta_v1'
BOUNDED_OBSERVATION_POLICY = 'latest_render_and_transient_tool_v1'
BOUNDED_CONTEXT_RULES = '''API context protocol: the initial public_scene_state is a snapshot.
Later scene_patch entries are JSON Patch operations applied in order to that snapshot.
An unchanged scene_version means the public observation is unchanged. Historical observation images are
replaced by placeholders; the latest selected renders are attached at the end. A tool
inspection image is visible only for the immediately next decision; its structured
result and crop IDs remain in history. Tool errors can partially change the scene;
trust scene_patch. Issue exactly one native function call per decision. Do not encode tool calls in XML or Markdown.'''


class APIContext:
    def __init__(self, env, *, system_prompt=None):
        names = {t['function']['name'] for t in getattr(env, 'model_tools', [])}
        self.image_inspection = 'image.inspect_batch' in names
        has_batch_tool = self.image_inspection or 'reference.inspect_batch' in names
        default = BOUNDED_OBSERVATION_POLICY if has_batch_tool else APPEND_ONLY_POLICY
        self.observation_policy = getattr(env, 'task', {}).get('api_observation_policy', default)
        if self.observation_policy not in {APPEND_ONLY_POLICY, BOUNDED_OBSERVATION_POLICY}:
            raise ValueError('Unsupported API observation policy')
        rules = BOUNDED_CONTEXT_RULES if self.observation_policy == BOUNDED_OBSERVATION_POLICY else CONTEXT_RULES
        rules += ('\nIn the public snapshot and patches, objects are keyed by exact Blender name '
                  '(a list if names are missing or ambiguous). Geometry is shown to four decimal places; '
                  'camera matrices retain their original precision.')
        if self.image_inspection:
            rules += ('\nUse image.inspect_batch for reference IDs and currently shown render IDs. '
                      'render:latest selects the most recent public render.')
        elif 'reference.inspect_batch' in names:
            rules += '\nUse one reference.inspect_batch call for several reference regions.'
        aliases = {api_tool_name(name): name for name in names}
        self.system = format_api_tool_names((system_prompt or env.system_prompt) + '\n' + rules, aliases)
        self.reference = {'role': 'user', 'content': image_content(env.task_prompt, env.reference_refs)}
        self.seen_images = set()
        self.scene = _scene_for_api(env.public_state)
        self.version = self.steps = self.checkpoints = 0
        self.events = []
        self.messages = [{'role': 'system', 'content': self.system}, copy.deepcopy(self.reference),
                         self._snapshot(env.initial_images)]
        if getattr(env, 'backend_repair_notice', None):
            self.messages.append({'role': 'user', 'content': env.backend_repair_notice})

    def request_messages(self, env):
        """Select public observations within the configured image capacity.

        Preserve the native archive and every tool exchange. Only user observation
        images change in this explicit wire policy, so old image prefixes are not
        claimed to remain cache-identical.
        """
        if self.observation_policy == APPEND_ONLY_POLICY:
            if self.image_inspection:
                sync_public_render_slots(env)
            return self.messages
        from v2s_integration.agent.context_policy import observation_label, select_observations
        if self.steps != len(env.turns):
            raise ValueError('API history and environment decisions differ')
        _, sources, selected, manifest = select_observations(env)
        if self.image_inspection:
            sync_public_render_slots(env, sources, selected)
        messages = copy.deepcopy(self.messages)
        for message in messages[2:]:
            if message['role'] != 'user' or not isinstance(message['content'], list):
                continue
            message['content'] = [
                {'type': 'text', 'text': '[Historical observation image omitted; see current selected observations.]'}
                if part['type'] == 'image_url' else part for part in message['content']]
        refs = []
        for source in sources.values():
            if source['source_id'] in selected:
                refs.append({**source['ref'], 'label': observation_label(source)})
        messages.append({'role': 'user', 'content': image_content('Current selected observations', refs)})
        self.observation_manifest = manifest
        return messages

    def _snapshot(self, refs, summary=None):
        state = {'scene_version': self.version, 'scene_state_format': SCENE_STATE_FORMAT,
                 'public_scene_state': self.scene}
        if summary is not None:
            state['checkpoint'] = {'completed_steps': self.steps, 'prior_actions': summary,
                                   'reason': 'explicit_context_budget_boundary'}
        return {'role': 'user', 'content': image_content(canonical(state), refs, self.seen_images)}

    def append(self, original, turn, *, discarded_reply=False):
        if turn['step'] != self.steps + 1:
            raise ValueError('Append exactly once, in execution order')
        replay = {k: copy.deepcopy(original[k]) for k in (
            'role', 'content', 'tool_calls', 'reasoning', 'reasoning_content',
            'reasoning_summary', '_responses_output') if k in original}
        feedback = format_feedback(turn['feedback'])
        # The following snapshot/delta already reports exactly this object list. Other
        # tool output stays whole, including JSON and stdout with multiple sections.
        if feedback.get('tool_name') == 'scene.list_objects':
            body = feedback.get('text', '').removeprefix('Code executed successfully:').strip()
            try:
                listed = json.loads(body)
            except ValueError:
                listed = None
            if isinstance(listed, dict) and isinstance(listed.get('objects'), list) and listed == turn['scene_state']:
                feedback['text'] = canonical({'object_count': len(listed['objects']),
                    'objects_source': 'Current public scene state (initial snapshot + subsequent scene_patch updates).'})

        calls = [] if discarded_reply else (original.get('tool_calls') or [])
        if len(calls) > 1 and turn.get('call') is not None:
            raise ValueError('Multiple calls must all be rejected before recording feedback')
        ids = [c['id'] for c in calls]
        if len(set(ids)) != len(ids) or any(not i for i in ids):
            raise ValueError('Native tool call IDs must be unique and nonempty')
        block = [] if discarded_reply else [replay]
        if discarded_reply:
            feedback.update(text='The preceding reply was truncated. No tool was executed. '
                                 'Provide a shorter complete native function call.', error_type='output_truncated')
        if calls:
            # Resolve every native call, including rejected multi-call responses.
            for call in calls:
                result = {**feedback, 'call_id': call['id']}
                block.append({'role': 'tool', 'tool_call_id': call['id'], 'content': canonical(result)})
        else:
            block.append({'role': 'user', 'content': 'Environment notice: ' + canonical(feedback)})
        scene = _scene_for_api(turn['scene_state'])
        changes = state_patch(self.scene, scene)
        version = self.version + bool(changes)
        observation = {'scene_version': version, 'base_scene_version': self.version,
                       'scene_patch': changes}
        seen = set(self.seen_images)
        block.append({'role': 'user', 'content': image_content(canonical(observation),
                      turn['tool_images'] + turn['scene_images'], seen)})
        self.messages.extend(block)
        self.events.append({'step': turn['step'], 'tool': feedback.get('tool_name'),
                            'status': feedback.get('status'), 'error_type': feedback.get('error_type')})
        self.scene, self.version = scene, version
        self.steps, self.seen_images = turn['step'], seen

    def checkpoint(self, env):
        """Explicit lossy boundary: current snapshot + complete action ledger.

        Called only after an entire tool exchange. The caller records the boundary;
        a snapshot that still exceeds the budget is rejected, never silently sent.
        """
        self.seen_images = set()
        self.messages = [{'role': 'system', 'content': self.system}, copy.deepcopy(self.reference),
                         self._snapshot(env.current_images, self.events)]
        if getattr(env, 'backend_repair_notice', None):
            self.messages.append({'role': 'user', 'content': env.backend_repair_notice})
        self.checkpoints += 1


def api_payload(messages, tools, *, model, protocol, max_output_tokens, cache_key,
                effort=None, parameters=None, replay_reasoning=False, image_format='png', stream=True):
    """Encode native replay without reconstructing or renumbering returned items."""
    messages = copy.deepcopy(messages)
    if image_format not in ('png', 'jpeg'):
        raise ValueError('image_format must be png or jpeg')
    if image_format == 'jpeg':
        from PIL import Image
        for message in messages:
            parts = message.get('content')
            for part in parts if isinstance(parts, list) else ():
                if part.get('type') == 'image_url' and part['image_url']['url'].startswith('data:image/png;base64,'):
                    buf = io.BytesIO()
                    raw = base64.b64decode(part['image_url']['url'].split(',', 1)[1])
                    with Image.open(io.BytesIO(raw)) as image:
                        image.convert('RGB').save(buf, format='JPEG', quality=90, optimize=True)
                    part['image_url']['url'] = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()
    if protocol == 'responses':
        items = []
        for message in messages[1:]:
            role = message['role']
            if role == 'assistant':
                if '_responses_output' not in message:
                    raise ValueError('Responses replay requires original native output items')
                items.extend(copy.deepcopy(message['_responses_output']))
            elif role == 'tool':
                items.append({'type': 'function_call_output', 'call_id': message['tool_call_id'],
                              'output': message['content']})
            else:
                content = message['content']
                if isinstance(content, str):
                    content = [{'type': 'text', 'text': content}]
                parts = []
                for part in content:
                    if part['type'] == 'text':
                        parts.append({'type': 'input_text', 'text': part['text']})
                    elif part['type'] == 'image_url':
                        parts.append({'type': 'input_image', 'image_url': part['image_url']['url'],
                                      'detail': part['image_url']['detail']})
                    else:
                        raise ValueError('Unsupported input content')
                items.append({'role': role, 'content': parts})
        payload = {'model': model, 'instructions': messages[0]['content'], 'input': items,
                   'tools': [{'type': 'function', **t['function'], 'strict': False} for t in tools],
                   'max_output_tokens': max_output_tokens, 'store': False,
                   'include': ['reasoning.encrypted_content']}
        if effort is not None:
            payload['reasoning'] = {'effort': effort, 'summary': 'auto'}
    elif protocol == 'chat':
        for message in messages:
            message.pop('_responses_output', None)
            message.pop('reasoning_summary', None)
            if not replay_reasoning:
                message.pop('reasoning_content', None)
                message.pop('reasoning', None)
        payload = {'model': model, 'messages': messages, 'tools': copy.deepcopy(tools),
                   'max_tokens': max_output_tokens}
        if stream:
            payload['stream_options'] = {'include_usage': True}
        if effort is not None:
            payload['reasoning_effort'] = effort
    else:
        raise ValueError('Unsupported API protocol')
    payload.update(tool_choice='auto', parallel_tool_calls=False, stream=stream, prompt_cache_key=cache_key)
    if parameters:
        if payload.keys() & parameters.keys():
            raise ValueError('Provider extras cannot overwrite core request fields')
        payload.update(copy.deepcopy(parameters))
    return payload


def check_budget(payload, *, max_text_bytes=None, max_wire_bytes=None, max_images=None):
    """Final-payload guard, not a claim of exact provider tokenization.

    Counts opaque reasoning and tool schemas after native conversion, and images
    separately after base64 expansion. Server usage remains the token authority.
    """
    reduced = copy.deepcopy(payload)
    images = 0

    def strip(value):
        nonlocal images
        if isinstance(value, dict):
            if value.get('type') == 'input_image':
                images += 1
                value['image_url'] = '<image>'
            elif value.get('type') == 'image_url':
                images += 1
                value['image_url']['url'] = '<image>'
            else:
                for child in value.values():
                    strip(child)
        elif isinstance(value, list):
            for child in value:
                strip(child)
    strip(reduced)
    metrics = {'text_bytes': len(canonical(reduced).encode()),
               'wire_bytes': len(json.dumps(payload, ensure_ascii=False).encode()), 'images': images}
    if max_text_bytes is not None and metrics['text_bytes'] > max_text_bytes:
        metrics['warnings'] = ['text_bytes_above_configured_threshold']
    if ((max_wire_bytes is not None and metrics['wire_bytes'] > max_wire_bytes)
            or (max_images is not None and images > max_images)):
        raise ValueError('Final API payload exceeds budget: ' + canonical(metrics))
    return metrics
