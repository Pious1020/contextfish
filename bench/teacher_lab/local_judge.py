"""Batched real CICL GPU teacher; no deterministic simulated-judge fallback."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time

BASE = 'Qwen/Qwen3.5-9B'
BASE_REVISION = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'
ADAPTER = 'XinyuGuan/CICL'
ADAPTER_REVISION = 'f9c9ecf6c114a368fc89c6a56ba2b631177a282d'
SYSTEM = 'You are a precise context utility judge. Return only the requested JSON object.'


def parse_response(text):
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if not match:
        raise ValueError('No JSON judgment')
    result = json.loads(match.group())
    for key in ('no_context_action', 'with_context_action', 'reason'):
        if not isinstance(result[key], str):
            raise ValueError('Invalid string field: ' + key)
    for key in ('action_shift', 'necessity', 'expected_outcome_uplift', 'negative_transfer_risk', 'confidence'):
        if isinstance(result[key], bool) or not isinstance(result[key], (int, float)) or not 0 <= result[key] <= 1:
            raise ValueError('Invalid scalar: ' + key)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--comparisons', type=Path, required=True)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-input-tokens', type=int, default=8192)
    parser.add_argument('--resume-from', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.upstream / 'cicl'))
    from cicl_agent.causal.llm_judge import CodeRetrievalPromptTemplate
    from cicl_agent.causal.judgment import CounterfactualContextJudgment, judgment_to_score
    from cicl_agent.core.schema import Task, ContextUnit
    from bench.teacher_lab.compare import admit, ranking_rows
    from huggingface_hub import snapshot_download
    import torch
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5 import Qwen3_5ForConditionalGeneration
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    started = time.monotonic()
    manifest = {'base': BASE, 'base_revision': BASE_REVISION, 'adapter': ADAPTER,
                'adapter_revision': ADAPTER_REVISION, 'batch_size': args.batch_size,
                'dtype': 'bfloat16', 'attention': 'sdpa', 'device': torch.cuda.get_device_name(0),
                'supervision': 'Model-predicted preference; NOT observed causal utility',
                'candidate_prompt': 'upstream CodeRetrievalPromptTemplate(max_context_chars=6000)',
                'system_prompt': SYSTEM, 'visible_context_encoded': False,
                'thinking': False, 'sampling': False, 'max_new_tokens': 384,
                'max_input_tokens': args.max_input_tokens, 'status': 'downloading'}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    base_path = snapshot_download(BASE, revision=BASE_REVISION, max_workers=8,
                                  allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt'])
    adapter_path = snapshot_download(ADAPTER, revision=ADAPTER_REVISION, max_workers=8,
                                     allow_patterns=['*.json', '*.safetensors', '*.jinja'])
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=False)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        base_path, dtype=torch.bfloat16, trust_remote_code=False, attn_implementation='sdpa', device_map={'': 0})
    model = PeftModel.from_pretrained(base, adapter_path, is_trainable=False).eval()
    model.config.use_cache = True
    manifest.update(status='inferencing', load_seconds=time.monotonic() - started,
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    total_parameters=sum(p.numel() for p in model.parameters()))
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    cases, prompts, joins = [], {}, []
    template = CodeRetrievalPromptTemplate()
    for line in (args.comparisons / 'candidates.jsonl').read_text().splitlines():
        case = json.loads(line)
        cases.append(case)
        checkpoint = case['checkpoint']
        task = Task(checkpoint['task_id'], checkpoint['task_id'], checkpoint['task'] + '\nCurrent search: ' + checkpoint['query'])
        for candidate in case['candidates']:
            unit = ContextUnit(candidate['id'], task.instance_id, 'file', candidate['body'], candidate['path'], token_cost=candidate['tokens'])
            prompt = template.render(task, unit)
            digest = sha256(prompt.encode()).hexdigest()
            prompts.setdefault(digest, prompt)
            joins.append({'checkpoint_id': checkpoint['id'], 'candidate_id': candidate['id'], 'prompt_sha256': digest})
    (args.output / 'joins.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in joins))
    # Group similar lengths to reduce padded GPU work without changing prompts.
    excluded = []
    lengths = {key: len(tokenizer.encode(tokenizer.apply_chat_template(
        [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}],
        add_generation_prompt=True, tokenize=False, enable_thinking=False), add_special_tokens=False))
        for key, prompt in prompts.items()}
    items = sorted([(key, prompt) for key, prompt in prompts.items()
                    if lengths[key] <= args.max_input_tokens], key=lambda item: lengths[item[0]])
    for key in prompts:
        if lengths[key] > args.max_input_tokens:
            excluded.append({'prompt_sha256': key, 'reason': 'input_exceeds_limit', 'tokens': lengths[key]})
    (args.output / 'exclusions.json').write_text(json.dumps(excluded, indent=2))
    responses = {}
    failures = 0
    if args.resume_from:
        previous = json.loads((args.resume_from / 'manifest.json').read_text())
        for key in ('base', 'base_revision', 'adapter', 'adapter_revision', 'system_prompt',
                    'candidate_prompt', 'thinking', 'sampling', 'max_new_tokens'):
            if previous[key] != manifest[key]:
                raise ValueError('Resume changes model/prompt protocol: ' + key)
        resume_file = args.resume_from / 'judgments.jsonl'
        for line in resume_file.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # Only a partially written trailing record is omitted.
            key = row['prompt_sha256']
            if key not in prompts or row['prompt'] != prompts[key] or sha256(row['prompt'].encode()).hexdigest() != key:
                raise ValueError('Resumed prompt does not match current input')
            if row['status'] == 'ok':
                parse_response(row['response'])
                responses[key] = row
        manifest.update(resumed_judgments=len(responses), resume_from=str(args.resume_from),
                        resume_sha256=sha256(resume_file.read_bytes()).hexdigest())
        (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        items = [(key, prompt) for key, prompt in items if key not in responses]
    with (args.output / 'judgments.jsonl').open('w') as output:
        for row in responses.values():
            output.write(json.dumps(row) + '\n')
        output.flush()
        for offset in range(0, len(items), args.batch_size):
            batch = items[offset:offset + args.batch_size]
            chats = [tokenizer.apply_chat_template(
                [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}],
                add_generation_prompt=True, tokenize=False, enable_thinking=False) for _, prompt in batch]
            enc = tokenizer(chats, return_tensors='pt', padding=True, add_special_tokens=False)
            if enc.input_ids.shape[1] > args.max_input_tokens:
                raise RuntimeError('Input exceeds limit; refusing silent context truncation')
            enc = enc.to('cuda')
            torch.cuda.synchronize()
            tick = time.monotonic()
            with torch.inference_mode():
                generated = model.generate(**enc, max_new_tokens=384, do_sample=False,
                                           pad_token_id=tokenizer.pad_token_id,
                                           eos_token_id=tokenizer.eos_token_id)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - tick
            for index, (digest, prompt) in enumerate(batch):
                new_ids = generated[index, enc.input_ids.shape[1]:]
                text = tokenizer.decode(new_ids, skip_special_tokens=True)
                row = {'prompt_sha256': digest, 'prompt': prompt, 'response': text,
                       'input_tokens': int(enc.attention_mask[index].sum()),
                       'generated_nonpad_tokens': int((new_ids != tokenizer.pad_token_id).sum()),
                       'batch_seconds': elapsed, 'batch_size': len(batch),
                       'peak_gpu_bytes': torch.cuda.max_memory_allocated()}
                try:
                    row.update(status='ok', judgment=parse_response(text))
                except (ValueError, KeyError, TypeError) as error:
                    row.update(status='parse_failed', error=str(error))
                    failures += 1
                responses[digest] = row
                output.write(json.dumps(row) + '\n')
            output.flush()
            print(json.dumps({'unique_completed': min(offset + len(batch), len(items)),
                              'unique_total': len(items), 'parse_failures': failures,
                              'batch_seconds': elapsed, 'gpu_gib': torch.cuda.memory_allocated() / 2**30}), flush=True)
    lookup = {(r['checkpoint_id'], r['candidate_id']): r['prompt_sha256'] for r in joins}
    with (args.output / 'teachers.jsonl').open('w') as output:
        for case in cases:
            checkpoint, scores = case['checkpoint'], {}
            for candidate in case['candidates']:
                response = responses.get(lookup[checkpoint['id'], candidate['id']])
                if response is None or response['status'] != 'ok':
                    continue
                judgment = CounterfactualContextJudgment.from_dict(
                    dict(response['judgment'], task_id=checkpoint['id'], context_id=candidate['id']))
                unit = ContextUnit(candidate['id'], checkpoint['task_id'], 'file', candidate['body'], candidate['path'], token_cost=candidate['tokens'])
                scores[candidate['id']] = judgment_to_score(judgment, unit).final_score
            ranking = ranking_rows(case['candidates'], scores)
            # Ranking is genuine judge output; negative values abstain.
            ids = [r['candidate_id'] for r in ranking if r['score'] > 0]
            output.write(json.dumps({'checkpoint_id': checkpoint['id'], 'method': 'cicl-qwen35-9b-lora',
                                     'ranking': ranking, **admit(ids, case['candidates'], 1500),
                                     'supervision': manifest['supervision']}) + '\n')
    manifest.update(status='complete', unique_prompts=len(responses), newly_scheduled_prompts=len(items), candidate_exposures=len(joins),
                    parse_failures=failures, input_exclusions=len(excluded), total_seconds=time.monotonic() - started,
                    peak_gpu_bytes=torch.cuda.max_memory_allocated())
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
