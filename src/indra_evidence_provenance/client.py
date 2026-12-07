"""OpenAI-compatible requests; no GPU or scientific-library dependencies."""
import copy
import json
import os
import urllib.request
from urllib.parse import urlsplit
from . import policy, prompts

def api(base, route, payload=None, timeout=180, text=False, api_key_env=None):
    headers = {'Content-Type': 'application/json'}
    if api_key_env:
        key = os.environ.get(api_key_env)
        if not key:
            raise ValueError(f'Missing API key environment variable: {api_key_env}')
        headers['Authorization'] = 'Bearer ' + key
    request = urllib.request.Request(base.rstrip('/') + route,
        data=json.dumps(payload).encode() if payload is not None else None, headers=headers)
    handlers = [urllib.request.ProxyHandler({})] if urlsplit(base).hostname in (
        'localhost', '127.0.0.1', '::1') else []
    with urllib.request.build_opener(*handlers).open(request, timeout=timeout) as response:
        body = response.read().decode()
    return body if text else json.loads(body)


def server_version(base, api_key_env=None):
    try:
        return api(base.rstrip('/').removesuffix('/v1'), '/version',
                   timeout=10, api_key_env=api_key_env)
    except (OSError, ValueError):
        return None

INSTRUCTION = (
    'Return exactly one classification for evidence_index 0 in the requested JSON schema. '
    'The JSON reasoning field must be a concise final justification of at most 240 characters. '
    'Do not put deliberation or additional classifications in the final JSON.'
)

def schema(size=1):
    result = copy.deepcopy(policy.SCHEMA)
    arr = result['properties']['classifications']
    arr.update(minItems=size, maxItems=size)
    arr['items']['properties']['evidence_index'] = {'type': 'integer', 'enum': list(range(size))}
    arr['items']['properties']['reasoning']['maxLength'] = 240
    return result


def parse(response, statement):
    choices = response.get('choices')
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError('Expected one completion choice')
    choice = choices[0]
    if choice.get('finish_reason') != 'stop':
        raise ValueError(f'Incomplete completion: finish_reason={choice.get("finish_reason")}')
    content = choice['message'].get('content')
    if not isinstance(content, str) or not content.strip():
        raise ValueError('Missing final JSON content; reasoning alone is not a classification')
    # Existing parser validates full schema, exact indices and post-override taxonomy.
    raw, rows, overrides = policy.parse_response({'message': {'content': content}}, statement)
    if any(len(row['reasoning']) > 240 for row in raw):
        raise ValueError('Final JSON rationale exceeds 240 characters')
    return raw, rows, overrides


def payload_for(statement, config, feedback=None, generation=0):
    items = statement.get('batch_items')
    size = len(statement['evidences'])
    instruction = INSTRUCTION
    if items is not None:
        user = prompts.build_batch_user_prompt(items)
        instruction = (
            f'Return exactly {size} classifications, one for each evidence_index from 0 to {size - 1}. '
            'Each JSON reasoning field must be a concise final justification of at most 240 characters. '
            'Classify each evidence independently using its own statement and paper context. '
            'Do not put deliberation or additional classifications in the final JSON.'
        )
    else:
        user = prompts.build_user_prompt(statement['statement_english'], statement['evidences'])
    if feedback:
        user += '\nPrevious attempt failed validation: ' + feedback[:600] + '. Correct that error.'
    payload = {'model': config['model'], 'stream': False,
            'messages': [{'role': 'system', 'content': config.get('system_prompt', prompts.SYSTEM_PROMPT) + '\n\n' + instruction},
                         {'role': 'user', 'content': user}],
            'response_format': {'type': 'json_schema', 'json_schema': {
                'name': 'pten_batch_v7' if items is not None else 'pten_single_evidence_v7',
                'strict': True, 'schema': schema(size)}},

            'temperature': 0.1, 'top_p': 1.0, 'seed': 42 + generation,
            'max_tokens': config['max_tokens']}
    effort = config.get('reasoning_effort')
    if effort is not None:
        payload['reasoning_effort'] = effort
    if config.get('chat_template_kwargs'):
        payload.pop('reasoning_effort', None)
        payload['chat_template_kwargs'] = config['chat_template_kwargs']
    return payload
