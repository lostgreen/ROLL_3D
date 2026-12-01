"""Bounded native API reconstruction with an auditable observation policy.

Run against a versioned source snapshot with ``python -m v2s_integration.rollout.api``.
Credentials are read from an external file and never included in request artifacts.
"""
import argparse
import copy
import json
from pathlib import Path
import time

from v2s_integration.agent.api_context import APIContext, SCENE_STATE_FORMAT, api_payload, check_budget, digest
from v2s_integration.agent.tool_names import api_tool_name, format_api_tool_names
from v2s_integration.agent.api_transport import dump, invoke


def native_system(text):
    if 'INTERACTION\n' in text and 'When several construction methods' in text:
        start, rest = text.split('INTERACTION\n', 1)
        return start + 'INTERACTION\nUse native function calls.\n' + rest[rest.index('When several construction methods'):]
    return text


def tools_for_api(model_tools):
    tools, aliases = copy.deepcopy(model_tools), {}
    for tool in tools:
        function = tool['function']
        original = function['name']
        alias = api_tool_name(original)
        if alias in aliases or len(alias) > 64:
            raise ValueError('Ambiguous or overlong tool alias')
        aliases[alias] = original
        function['name'] = alias
    for tool in tools:
        fn = tool['function']
        fn['description'] = format_api_tool_names(fn['description'].split(' Example syntax')[0], aliases)
    return tools, aliases


def decode_action(message, aliases):
    calls = message.get('tool_calls') or []
    if len(calls) != 1:
        raise ValueError('Exactly one native tool call is required; no action was executed')
    call = calls[0]
    if call.get('type') != 'function' or not call.get('id'):
        raise ValueError('Invalid native call identity; no action was executed')
    function = call['function']
    name = aliases[function['name']]
    args = json.loads(function['arguments'])
    if not isinstance(args, dict):
        raise ValueError('Tool arguments must be a JSON object; no action was executed')
    return '<tool_call>' + json.dumps({'name': name, 'arguments': args}, ensure_ascii=False) + '</tool_call>'


def execute_reply(env, context, aliases, message, record):
    """Apply one provider decision. A truncated output consumes one invalid-action step."""
    incomplete = record['finish_reason'] == 'length'
    if incomplete:
        action = 'Output truncated before a complete native action'
    else:
        try:
            action = decode_action(message, aliases)
        except (ValueError, KeyError, TypeError) as exc:
            action = 'Invalid native API action: ' + str(exc)
    _, _, done, truncated, info = env.step(action)
    turn = env.turns[-1]
    turn['scene_state'] = copy.deepcopy(env.public_state)
    context.append(message, turn, discarded_reply=incomplete)
    record.update(tool=turn['feedback'].get('tool_name'), tool_status=turn['feedback']['status'],
                  error='output_truncated' if incomplete else turn['feedback'].get('error_type'),
                  scene_version=context.version, scene_hash=digest(env.public_state))
    return done, truncated, info


def collect(env, *, output, model, protocol, base_url, key, effort=None,
            parameters=None, max_text_bytes=None, max_wire_bytes=None, max_images=None,
            replay_reasoning=False, retry_transient=3, timeout=240, image_format='png', stream=True):
    """The environment owns execution; provider-specific history stays in this layer."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    status = {'status': 'running', 'model': model, 'protocol': protocol, 'effort': effort,
              'scene_state_format': SCENE_STATE_FORMAT, 'steps': 0}
    if max_images is not None:
        env.max_images = max_images
    capacity = getattr(env, 'max_images', None)
    budget_options = dict(max_text_bytes=max_text_bytes, max_wire_bytes=max_wire_bytes, max_images=capacity)
    status.update(replay_chat_reasoning=replay_reasoning, retry_transient=retry_transient, timeout=timeout,
                  image_format=image_format, stream=stream, **budget_options)
    cache_key = 'v2s-' + digest(str(output.resolve()))[:32]
    started = time.monotonic()
    try:
        env.reset(seed=0)
        context = APIContext(env, system_prompt=native_system(env.system_prompt))
        status['context_policy'] = context.observation_policy
        tools, aliases = tools_for_api(env.model_tools)
        wall_limit = getattr(env, 'task', {}).get('budget', {}).get('max_wall_seconds')
        deadline = started + wall_limit if wall_limit is not None else None
        for step in range(1, env.max_steps + 1):
            payload = api_payload(context.request_messages(env), tools, model=model, protocol=protocol,
                max_output_tokens=env.max_output_tokens, cache_key=cache_key, effort=effort, parameters=parameters,
                image_format=image_format, replay_reasoning=replay_reasoning, stream=stream)
            budget = check_budget(payload, **budget_options)
            status.update(phase='api', current_step=step)
            dump(output / 'status.json', status)
            message, record = invoke(base_url, key, payload, output / f'api_{step:03d}',
                                     timeout=timeout, retry_transient=retry_transient, deadline=deadline)
            record.update(step=step, budget=budget, checkpointed=False, checkpoints=context.checkpoints)
            records.append(record)
            status.update(phase='tool')
            dump(output / 'status.json', status)
            done, truncated, info = execute_reply(env, context, aliases, message, record)
            dump(output / f'api_{step:03d}' / 'metadata.json', record)
            status.update(steps=step)
            if done or truncated:
                status.update(status='finished' if done else 'stopped', termination_reason=info['termination_reason'])
                break
        if status['status'] == 'running':
            status.update(status='stopped', termination_reason='max_steps')
    except Exception as exc:
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc).replace(key, '<REDACTED>')[:400])
    finally:
        if not env.closed:
            env.finish_episode('api_collector_end')
        env.close()
        status.update(records=records, elapsed_seconds=time.monotonic() - started)
        dump(output / 'summary.json', status)
        dump(output / 'status.json', status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--protocol', choices=['responses', 'chat'], required=True)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--key-file', required=True)
    parser.add_argument('--effort')
    parser.add_argument('--parameters', default='{}', help='Provider extras, e.g. thinking.type; never credentials')
    parser.add_argument('--max-steps', type=int, default=12)
    parser.add_argument('--max-output-tokens', type=int, default=4096)
    parser.add_argument('--max-text-bytes', type=int, help='Record a warning above this serialized text size')
    parser.add_argument('--max-wire-bytes', type=int, help='Explicit HTTP payload size limit, in bytes')
    parser.add_argument('--max-images', type=int, help='Override the task image capacity')
    parser.add_argument('--allow-initial-geometry', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--replay-reasoning', choices=['true', 'false'], default='false',
                        help='Replay historical Chat reasoning; enable for providers requiring it on tool calls')
    parser.add_argument('--retry-transient', type=int, default=3, help='Additional HTTP attempts per decision')
    parser.add_argument('--timeout', type=float, default=240, help='Request timeout in seconds')
    parser.add_argument('--image-format', choices=['png', 'jpeg'], default='png')
    parser.add_argument('--stream', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    from v2s_integration.envs.reconstruction import ReconstructionEnv
    env = ReconstructionEnv(args.task, Path(args.output).parent / (Path(args.output).name + '_environment'),
                            max_steps=args.max_steps, max_output_tokens=args.max_output_tokens,
                            allow_initial_geometry=args.allow_initial_geometry, max_images=args.max_images)
    key = Path(args.key_file).read_text().strip()
    if not key:
        raise ValueError('Empty API credential')
    result = collect(env, output=args.output, model=args.model, protocol=args.protocol,
        base_url=args.base_url, key=key, effort=args.effort, parameters=json.loads(args.parameters),
        max_text_bytes=args.max_text_bytes, max_wire_bytes=args.max_wire_bytes, max_images=args.max_images,
        replay_reasoning=args.replay_reasoning == 'true', retry_transient=args.retry_transient, timeout=args.timeout,
        image_format=args.image_format, stream=args.stream)
    print(json.dumps({k: result.get(k) for k in ('status', 'steps', 'termination_reason', 'error')}))
    return int(result['status'] == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())
