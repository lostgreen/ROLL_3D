"""Expose the frozen Teacher5 Blender environment over MCP's stdio transport."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys


VERSIONS = ('2025-11-25', '2025-06-18', '2025-03-26', '2024-11-05')


def image_or_text(part, *, anthropic=False):
    if part['type'] == 'text':
        return {'type': 'text', 'text': part['text']}
    if part['type'] != 'image_url':
        raise ValueError('Unexpected Teacher5 observation block')
    header, data = part['image_url']['url'].split(',', 1)
    if not header.startswith('data:image/') or not header.endswith(';base64'):
        raise ValueError('Expected embedded public image')
    mime = header[5:-7]
    if anthropic:
        return {'type': 'image', 'source': {'type': 'base64', 'media_type': mime, 'data': data}}
    return {'type': 'image', 'mimeType': mime, 'data': data}


def initial_message(messages):
    blocks = []
    for message in messages:
        if message['role'] != 'user':
            continue
        parts = message['content']
        if isinstance(parts, str):
            parts = [{'type': 'text', 'text': parts}]
        blocks.extend(image_or_text(part, anthropic=True) for part in parts)
    return {'role': 'user', 'content': blocks}


class SceneTools:
    def __init__(self, env, context, tools, aliases, runner, output):
        self.env = env
        self.context = context
        self.aliases = aliases
        self.runner = runner
        self.output = output
        self.stopped = None
        self.tools = [dict(name=f['name'], description=f['description'], inputSchema=f['parameters'])
                      for f in (tool['function'] for tool in tools)]

    def dispatch(self, method, params):
        if method == 'initialize':
            offered = params.get('protocolVersion')
            return {'protocolVersion': offered if offered in VERSIONS else VERSIONS[0],
                    'capabilities': {'tools': {}}, 'serverInfo': {'name': 'roll3d', 'version': '1'}}
        if method == 'ping':
            return {}
        if method == 'tools/list':
            return {'tools': self.tools}
        if method != 'tools/call':
            raise NotImplementedError(method)
        if self.stopped:
            return {'isError': True, 'content': [{'type': 'text', 'text': 'Scene episode ended: '+self.stopped}]}
        name = params['name']
        args = params.get('arguments', {})
        if name not in self.aliases or not isinstance(args, dict):
            raise ValueError('Unknown scene tool or invalid arguments')
        step = self.env.step_count + 1
        message = {'role': 'assistant', 'tool_calls': [{'id': f'blender_{step}', 'type': 'function',
                   'function': {'name': name, 'arguments': json.dumps(args, ensure_ascii=False)}}]}
        from v2s_integration.rollout.api import decode_action
        self.runner.code_io_audit(message)
        _, _, done, truncated, info = self.env.step(decode_action(message, self.aliases))
        turn = self.env.turns[-1]
        self.context.append(message, turn)
        feedback, observation = self.context.messages[-2:]
        content = [{'type': 'text', 'text': feedback['content']}]
        content.extend(image_or_text(part) for part in observation['content'])
        if done or truncated:
            self.stopped = info.get('termination_reason') or 'terminal'
            content.append({'type': 'text', 'text': 'Scene episode ended: '+self.stopped})
        self.env.save_scene(self.output / 'scene.blend')
        self.runner.dump(self.output / 'mcp_progress.json', dict(scene_step=step, tool=name,
                         feedback=turn['feedback']['status'], terminal=self.stopped,
                         scene_version=self.context.version, episode=str(self.env.episode)))
        return {'isError': turn['feedback']['status'] in {'failed', 'error', 'rejected'}, 'content': content}


def serve(scene, stdin, stdout):
    for line in stdin:
        try:
            request = json.loads(line)
        except ValueError:
            result = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'Parse error'}}
        else:
            if 'id' not in request:
                continue
            result = {'jsonrpc': '2.0', 'id': request['id']}
            try:
                result['result'] = scene.dispatch(request['method'], request.get('params', {}))
            except NotImplementedError:
                result['error'] = {'code': -32601, 'message': 'Method not found'}
            except (ValueError, KeyError, TypeError) as exc:
                result['error'] = {'code': -32602, 'message': str(exc)[:240]}
        stdout.write(json.dumps(result, ensure_ascii=False, separators=(',', ':'))+'\n')
        stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-dir', required=True, type=Path)
    ap.add_argument('--config', required=True, type=Path)
    ap.add_argument('--scene', required=True)
    ap.add_argument('--episode-output', required=True, type=Path)
    ap.add_argument('--initial-message', type=Path, default=Path('/output/initial_message.json'))
    ap.add_argument('--prepare-only', action='store_true')
    args = ap.parse_args()
    # Keep native library/subprocess banners off the JSON-RPC pipe as well.
    wire = os.fdopen(os.dup(1), 'w', encoding='utf-8', buffering=1)
    os.dup2(2, 1)
    with wire, contextlib.redirect_stdout(sys.stderr):
        sys.path.insert(0, str(args.base_dir))
        import base_runner
        cfg = json.loads(args.config.read_text())
        args.episode_output.mkdir(parents=True, exist_ok=True)
        env, context, tools, aliases = base_runner.setup(cfg, args.scene, args.episode_output)
        try:
            first = initial_message(context.messages)
            base_runner.public_payload_audit(first)
            base_runner.dump(args.initial_message, first)
            if not args.prepare_only:
                env.save_scene(args.episode_output / 'scene.blend')
                serve(SceneTools(env, context, tools, aliases, base_runner, args.episode_output), sys.stdin, wire)
        finally:
            env.close()


if __name__ == '__main__':
    main()
