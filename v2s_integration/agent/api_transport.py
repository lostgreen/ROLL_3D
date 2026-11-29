"""Audited native Chat/Responses transport. Retries occur before tool execution."""
import gzip
import hashlib
import json
import http.client
import errno
import math
import socket
import ssl
from email.utils import parsedate_to_datetime
from pathlib import Path
import time
import urllib.error
import urllib.request


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def transient(exc):
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or 500 <= exc.code < 600
    if isinstance(exc, urllib.error.URLError):
        return transient(exc.reason)
    if isinstance(exc, socket.gaierror):
        return exc.errno == socket.EAI_AGAIN
    return (isinstance(exc, (TimeoutError, ConnectionError, http.client.IncompleteRead, ssl.SSLEOFError))
            or isinstance(exc, OSError) and exc.errno in {errno.ENETUNREACH, errno.EHOSTUNREACH})


def retry_delay(exc, index):
    delay = 2 ** index
    headers = getattr(exc, 'headers', None)
    value = headers.get('Retry-After') if headers else None
    if value:
        try:
            seconds = float(value)
            return max(delay, seconds) if math.isfinite(seconds) else delay
        except ValueError:
            try:
                return max(delay, parsedate_to_datetime(value).timestamp() - time.time())
            except (TypeError, ValueError, OverflowError):
                pass
    return delay


def invoke(base_url, key, payload, folder, timeout=240, retry_transient=3, deadline=None):
    """Store the request once and preserve failures (including unknown billed usage) per attempt.

    deadline is an optional absolute monotonic run deadline across requests and backoff.
    """
    if type(retry_transient) is not int or retry_transient < 0 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('retry_transient must be nonnegative and timeout positive')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    wire = json.dumps(payload, ensure_ascii=False).encode()
    with gzip.open(folder / 'request.json.gz', 'wb') as handle:
        handle.write(wire)
    request_hash = hashlib.sha256(wire).hexdigest()
    responses = 'input' in payload
    request = urllib.request.Request(base_url.rstrip('/') + ('/v1/responses' if responses else '/v1/chat/completions'),
        data=wire, headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    start = time.monotonic()
    for index in range(retry_transient + 1):
        allowance = timeout if deadline is None else min(timeout, deadline - time.monotonic())
        if allowance <= 0:
            raise TimeoutError('Rollout deadline before request attempt')
        attempt = folder / f'attempt_{index + 1:02d}'
        attempt.mkdir()
        receipt = {'started_at': time.time(), 'request_sha256': request_hash, 'attempt': index + 1}
        dump(attempt / 'attempt.json', receipt)
        if index == 0:
            dump(folder / 'attempt.json', receipt)
        try:
            message, record = read_reply(request, allowance, responses, payload.get('stream', True), attempt, folder)
        except Exception as exc:
            safe = str(exc).replace(key, '<REDACTED>')[:400]
            failure = {'type': type(exc).__name__, 'message': safe, 'http_status': getattr(exc, 'code', None),
                       'usage_known': False, 'attempt': index + 1, 'automatic_retries': index,
                       'seconds': time.time() - receipt['started_at']}
            if isinstance(exc, urllib.error.HTTPError):
                body = exc.read().decode(errors='replace').replace(key, '<REDACTED>')
                (attempt / 'http_error.txt').write_text(body)
                exc.close()
            retry = transient(exc) and index < retry_transient
            if retry:
                delay = retry_delay(exc, index)
                retry = deadline is None or time.monotonic() + delay < deadline
                if retry:
                    failure['retry_after_seconds'] = delay
            dump(attempt / 'failure.json', failure)
            if not retry:
                if (attempt / 'http_error.txt').exists():
                    (folder / 'http_error.txt').hardlink_to(attempt / 'http_error.txt')
                dump(folder / 'failure.json', failure)
                raise RuntimeError(safe) from None
            time.sleep(delay)
            continue
        if (attempt / 'response.sse').exists():
            (folder / 'response.sse').hardlink_to(attempt / 'response.sse')
        record.update(seconds=round(time.monotonic() - start, 3), request_sha256=request_hash,
                      attempts=index + 1, unknown_usage_attempts=index)
        dump(folder / 'metadata.json', record)
        return message, record


def read_reply(request, timeout, responses, streaming, attempt, folder):
    started = time.monotonic()
    first_event = first_delta = None
    native = None
    usage, calls = {}, {}
    message = {'role': 'assistant', 'content': ''}
    finish = response_model = identifier = None
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if not streaming:
            native = json.load(response)
            if native.get('error'):
                raise RuntimeError(str(native['error'])[:400])
            if not responses:
                choice = native['choices'][0]
                message = choice['message']
                if message.get('role') != 'assistant':
                    raise ValueError('Invalid assistant response role')
                usage = native.get('usage') or {}
                response_model, identifier = native.get('model'), native.get('id')
                finish = choice.get('finish_reason')
        else:
            with (attempt / 'response.sse').open('wb') as frames:
                for line in response:
                    frames.write(line)
                    frames.flush()
                    if not line.startswith(b'data:'):
                        continue
                    data = line[5:].strip()
                    if not data or data == b'[DONE]':
                        continue
                    event = json.loads(data)
                    now = time.monotonic() - started
                    if first_event is None:
                        first_event = now
                    if event.get('error'):
                        raise RuntimeError(str(event['error'])[:400])
                    if responses:
                        kind = event.get('type', '')
                        if kind.endswith('.delta') and event.get('delta') and first_delta is None:
                            first_delta = now
                        if kind in ('response.completed', 'response.incomplete'):
                            native = event['response']
                            break
                        if kind in ('response.failed', 'error'):
                            raise RuntimeError(str((event.get('response') or {}).get('error', event))[:400])
                    else:
                        usage.update(event.get('usage') or {})
                        identifier = event.get('id', identifier)
                        response_model = event.get('model', response_model)
                        for choice in event.get('choices') or []:
                            if choice.get('index', 0) != 0:
                                continue
                            finish = choice.get('finish_reason') or finish
                            delta = choice.get('delta') or {}
                            if any(delta.get(k) for k in ('content', 'reasoning_content', 'reasoning', 'tool_calls')) and first_delta is None:
                                first_delta = now
                            for k in ('content', 'reasoning_content', 'reasoning'):
                                if isinstance(delta.get(k), str):
                                    message[k] = message.get(k, '') + delta[k]
                            for call in delta.get('tool_calls') or []:
                                item = calls.setdefault(call['index'], {'id': '', 'type': 'function',
                                                        'function': {'name': '', 'arguments': ''}})
                                if call.get('id'):
                                    if item['id'] and item['id'] != call['id']:
                                        raise ValueError('Native call ID changed inside stream')
                                    item['id'] = call['id']
                                for k, v in (call.get('function') or {}).items():
                                    if k in ('name', 'arguments') and v:
                                        if k != 'name' or item['function'][k] != v:
                                            item['function'][k] += v
    if responses:
        if native is None:
            raise ConnectionError('Responses stream incomplete')
        message['_responses_output'] = native.get('output', [])
        native_calls = []
        for item in message['_responses_output']:
            if item['type'] == 'function_call':
                native_calls.append({'id': item['call_id'], 'type': 'function',
                                     'function': {'name': item['name'], 'arguments': item['arguments']}})
            if item['type'] == 'message':
                message['content'] += ''.join(p.get('text', '') for p in item.get('content', []))
        if native_calls:
            message['tool_calls'] = native_calls
        usage = native.get('usage') or {}
        response_model, identifier = native.get('model'), native.get('id')
        finish = 'tool_calls' if native_calls else 'stop'
        if native.get('status') == 'incomplete':
            finish = (native.get('incomplete_details') or {}).get('reason') or 'length'
            if finish == 'max_output_tokens':
                finish = 'length'
        elif native.get('status') != 'completed':
            raise ValueError('Unexpected terminal Responses status ' + str(native.get('status')))
    else:
        if finish is None:
            raise ConnectionError('Chat stream incomplete')
        if calls:
            message['tool_calls'] = [calls[k] for k in sorted(calls)]
    dump(folder / 'response.json', native if native is not None else {'id': identifier, 'model': response_model,
         'choices': [{'message': message, 'finish_reason': finish}], 'usage': usage})
    dump(folder / 'assistant.json', message)
    incoming = usage.get('input_tokens', usage.get('prompt_tokens'))
    outgoing = usage.get('output_tokens', usage.get('completion_tokens'))
    details = usage.get('input_tokens_details') or usage.get('prompt_tokens_details') or {}
    cached = details.get('cached_tokens')
    record = {'http_status': 200, 'response_model': response_model, 'finish_reason': finish,
              'seconds': round(time.monotonic() - started, 3),
              'first_event_seconds': first_event, 'first_content_delta_seconds': first_delta,
              'input_tokens': incoming, 'cached_tokens': cached, 'output_tokens': outgoing,
              'reasoning_tokens': (usage.get('output_tokens_details') or usage.get('completion_tokens_details') or {}).get('reasoning_tokens'),
              'usage': usage}
    return message, record
