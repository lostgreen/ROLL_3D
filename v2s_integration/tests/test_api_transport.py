import io
import json
from pathlib import Path
import tempfile
import unittest
from urllib.error import HTTPError
from unittest.mock import patch
from v2s_integration.agent.api_transport import invoke


def stream(events):
    return io.BytesIO(b''.join(b'data: ' + json.dumps(e).encode() + b'\n\n' for e in events))


class TransportTests(unittest.TestCase):
    def test_chat_assembles_arguments_and_usage_after_finish(self):
        events = [
            {'model': 'cheap', 'choices': [{'delta': {'tool_calls': [{'index': 0, 'id': 'id1', 'function': {'name': 'inspect', 'arguments': '{'}}]}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'arguments': '}'}}]}, 'finish_reason': 'tool_calls'}]},
            {'choices': [], 'usage': {'prompt_tokens': 2048, 'completion_tokens': 8, 'prompt_tokens_details': {'cached_tokens': 1024}}},
        ]
        with tempfile.TemporaryDirectory() as directory, patch('urllib.request.urlopen', return_value=stream(events)):
            message, metrics = invoke('http://fixture', 'private-key', {'messages': [], 'stream': True}, Path(directory) / 'call')
            self.assertEqual(message['tool_calls'][0]['function']['arguments'], '{}')
            self.assertEqual(metrics['cached_tokens'], 1024)
            self.assertIsNotNone(metrics['first_content_delta_seconds'])
            self.assertNotIn('private-key', (Path(directory) / 'call/metadata.json').read_text())

    def test_responses_preserves_opaque_output_and_distinguishes_event_latency(self):
        output = [{'type': 'reasoning', 'id': 'r', 'encrypted_content': 'opaque'},
                  {'type': 'function_call', 'call_id': 'c', 'id': 'f', 'name': 'inspect', 'arguments': '{}'}]
        events = [{'type': 'response.created'}, {'type': 'response.function_call_arguments.delta', 'delta': '{}'},
                  {'type': 'response.completed', 'response': {'model': 'astra', 'output': output, 'status': 'completed',
                   'usage': {'input_tokens': 4096, 'output_tokens': 10, 'input_tokens_details': {'cached_tokens': 3072}}}}]
        with tempfile.TemporaryDirectory() as directory, patch('urllib.request.urlopen', return_value=stream(events)):
            message, metrics = invoke('http://fixture', 'private-key', {'input': [], 'stream': True}, Path(directory) / 'call')
            self.assertEqual(message['_responses_output'], output)
            self.assertEqual(metrics['cached_tokens'], 3072)
            self.assertLessEqual(metrics['first_event_seconds'], metrics['first_content_delta_seconds'])

    def test_disable_retry_on_incomplete_stream(self):
        with tempfile.TemporaryDirectory() as directory, patch('urllib.request.urlopen', return_value=stream([{'type': 'response.created'}])) as request:
            path = Path(directory) / 'call'
            with self.assertRaises(RuntimeError):
                invoke('http://fixture', 'private-key', {'input': [], 'stream': True}, path, retry_transient=0)
            request.assert_called_once()
            self.assertFalse((path / 'metadata.json').exists())
            self.assertFalse(json.loads((path / 'failure.json').read_text())['usage_known'])


if __name__ == '__main__':
    unittest.main()


def test_retries_rate_limit_and_connection_reset_before_accepting_one_nonstream_reply(tmp_path):
    response = {'choices': [{'message': {'role': 'assistant', 'content': 'ok'}, 'finish_reason': 'stop'}]}
    throttle = HTTPError('http://fixture', 429, 'rate limit', {'Retry-After': '3'}, io.BytesIO(b'rate limit'))
    root = tmp_path / 'decision'
    with patch('urllib.request.urlopen', side_effect=[throttle, ConnectionResetError(), io.BytesIO(json.dumps(response).encode())]) as send, patch('time.sleep') as sleep:
        msg, record = invoke('http://fixture', 'key', {'messages': [], 'stream': False}, root)
    assert msg['content'] == 'ok' and record['unknown_usage_attempts'] == 2
    assert len({call.args[0].data for call in send.call_args_list}) == 1
    assert [call.args[0] for call in sleep.call_args_list] == [3, 2]
    assert (root / 'attempt_01/http_error.txt').read_text() == 'rate limit'
    assert (root / 'attempt_02/failure.json').exists() and not (root / 'failure.json').exists()


def test_schema_rejection_is_not_retried(tmp_path):
    import pytest
    error = HTTPError('http://fixture', 400, 'invalid schema', {}, io.BytesIO(b'bad schema'))
    with patch('urllib.request.urlopen', side_effect=error) as send, pytest.raises(RuntimeError):
        invoke('http://fixture', 'key', {'messages': []}, tmp_path / 'call')
    assert send.call_count == 1


def test_retry_exhaustion_records_every_attempt_with_one_request_archive(tmp_path):
    import pytest
    errors = [HTTPError('http://fixture', 503, 'unavailable', {}, io.BytesIO(b'try later')) for _ in range(4)]
    path = tmp_path / 'call'
    with patch('urllib.request.urlopen', side_effect=errors) as send, patch('time.sleep') as sleep, pytest.raises(RuntimeError):
        invoke('http://fixture', 'key', {'messages': []}, path, timeout=17)
    assert send.call_count == 4 and send.call_args.kwargs['timeout'] == 17
    assert [call.args[0] for call in sleep.call_args_list] == [1,2,4]
    assert len(list(path.glob('attempt_*/failure.json'))) == 4
    assert list(path.rglob('request.json.gz')) == [path/'request.json.gz']
    assert (path/'http_error.txt').read_bytes() == b'try later'
