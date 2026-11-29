"""Messages/Chat wire conversion for the same DS backend and native Claude Code tools.

Used only on gateways with Chat Completions but no model binding for Messages.
The outer broker owns the credentials, response-model check and per-task counter.
"""
import json


def text_content(value):
    if isinstance(value, str):
        return value
    if any(block['type'] != 'text' for block in value):
        raise ValueError('Expected only text blocks')
    return '\n'.join(block['text'] for block in value)


def visible(block):
    if block['type'] == 'text':
        return {'type': 'text', 'text': block['text']}
    if block['type'] == 'image' and block['source']['type'] == 'base64':
        source = block['source']
        return {'type': 'image_url', 'image_url': {'url': 'data:'+source['media_type']+';base64,'+source['data']}}
    raise ValueError('Unsupported input block: ' + block['type'])


def to_chat(request, model):
    messages = []
    if request.get('system'):
        messages.append({'role': 'system', 'content': text_content(request['system'])})
    for turn in request['messages']:
        blocks = turn['content']
        if isinstance(blocks, str):
            blocks = [{'type': 'text', 'text': blocks}]
        if turn['role'] == 'assistant':
            calls, thoughts, text = [], [], []
            for block in blocks:
                kind = block['type']
                if kind == 'tool_use':
                    calls.append({'id': block['id'], 'type': 'function', 'function': {'name': block['name'],
                                  'arguments': json.dumps(block['input'], ensure_ascii=False)}})
                elif kind == 'thinking':
                    thoughts.append(block['thinking'])
                elif kind == 'text':
                    text.append(block['text'])
                else:
                    raise ValueError('Unsupported assistant block: '+kind)
            message = {'role': 'assistant', 'content': ''.join(text)}
            if calls:
                message['tool_calls'] = calls
            if thoughts:
                message['reasoning_content'] = ''.join(thoughts)
            messages.append(message)
        elif turn['role'] == 'user':
            attached = []
            for block in blocks:
                if block['type'] != 'tool_result':
                    attached.append(visible(block))
                    continue
                content = block.get('content', '')
                if isinstance(content, str):
                    content = [{'type':'text','text':content}]
                parts = [visible(x) for x in content]
                # Chat backends expect textual tool results. Preserve any images as
                # a following multimodal user message, explicitly tied to the tool id.
                text = '\n'.join(p['text'] for p in parts if p['type']=='text')
                if block.get('is_error'):
                    text = '[tool error]\n'+text
                messages.append({'role':'tool', 'tool_call_id':block['tool_use_id'], 'content':text})
                images = [p for p in parts if p['type']=='image_url']
                if images:
                    attached.extend([{'type':'text','text':'Images from tool call '+block['tool_use_id']}, *images])
            if attached:
                messages.append({'role':'user','content':attached})
        else:
            raise ValueError('Unsupported role')
    payload = dict(model=model, messages=messages, stream=False, max_tokens=32768,
                   thinking={'type':'enabled'}, reasoning_effort='high')
    tools = []
    for t in request.get('tools', []):
        if 'input_schema' not in t:
            raise ValueError('Only client-side tools with input schemas are supported')
        tools.append({'type': 'function','function': {'name':t['name'], 'description':t.get('description',''),
                                                      'parameters':t['input_schema']}})
    if tools:
        payload['tools'] = tools
    choice = request.get('tool_choice', {})
    if choice:
        mode = choice['type']
        if mode == 'tool':
            payload['tool_choice'] = {'type':'function', 'function':{'name':choice['name']}}
        else:
            payload['tool_choice'] = {'any':'required','auto':'auto','none':'none'}[mode]
        if choice.get('disable_parallel_tool_use'):
            payload['parallel_tool_calls'] = False
    if request.get('stop_sequences'):
        payload['stop'] = request['stop_sequences']
    return payload


def to_messages(response):
    choice = response['choices'][0]
    msg = choice['message']
    blocks = []
    if msg.get('reasoning_content'):
        blocks.append({'type':'thinking','thinking':msg['reasoning_content']})
    if msg.get('content'):
        blocks.append({'type':'text','text':text_content(msg['content'])})
    for call in msg.get('tool_calls') or []:
        blocks.append({'type':'tool_use','id':call['id'],'name':call['function']['name'],
                       'input':json.loads(call['function']['arguments'])})
    usage = response.get('usage') or {}
    return dict(type='message', id=response['id'], role='assistant', model=response['model'], content=blocks,
                stop_reason={'stop':'end_turn','tool_calls':'tool_use','length':'max_tokens'}[choice['finish_reason']],
                stop_sequence=None,usage={'input_tokens':usage.get('prompt_tokens',0),
                                          'output_tokens':usage.get('completion_tokens',0)})


def as_events(message):
    initial = dict(message, content=[], stop_reason=None, usage=dict(message['usage'],output_tokens=0))
    yield {'type':'message_start','message':initial}
    for i, block in enumerate(message['content']):
        kind = block['type']
        if kind == 'tool_use':
            start = dict(block,input={})
            delta = {'type':'input_json_delta','partial_json':json.dumps(block['input'],ensure_ascii=False)}
        else:
            start = dict(block, **{kind:''})
            delta = {'type':kind+'_delta',kind:block[kind]}
        yield {'type':'content_block_start','index':i,'content_block':start}
        yield {'type':'content_block_delta','index':i,'delta':delta}
        yield {'type':'content_block_stop','index':i}
    yield {'type':'message_delta','delta':{'stop_reason':message['stop_reason'],'stop_sequence':None},
           'usage':{'output_tokens':message['usage']['output_tokens']}}
    yield {'type':'message_stop'}
