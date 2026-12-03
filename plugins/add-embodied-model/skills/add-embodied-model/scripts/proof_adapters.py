from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from evidence import CheckContext, file_hash, safe_artifact
from schema import CheckSpec, is_path_within, normalize_model_slug, read_json

BUILD_COMPONENTS = {'data': ('dataloader',), 'train': ('model', 'dataloader', 'trainer'),
                    'eval': ('model', 'factory', 'payload_builder'),
                    'all': ('model', 'dataloader', 'trainer', 'factory', 'payload_builder')}
EVAL_LAYERS = ('mock', 'random_init_link_smoke', 'checkpoint_smoke', 'task_success')
# Semantic checklist from vla-model-eval-adapter. Values belong to the adapter/config, not this plugin.
PARITY_FIELDS = ('state_action_layout', 'normalization', 'relative_action', 'action_horizon',
                 'execution_horizon', 'episode_horizon', 'control_frequency', 'embodiment_projector',
                 'image_preprocessing_views', 'prompt', 'sampling_steps', 'dtype', 'episode_init_protocol')
NATIVE_RUNNERS = {'libero': 'libero_runner.py', 'calvin': 'calvin_runner.py'}


def _require_dict(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be a JSON object')
    return value


def _identity(proof: dict[str, Any], context: CheckContext) -> None:
    expected = {'schema_version': 1, 'task_id': context.task.task_id, 'check_id': context.check_id,
                'attempt': context.attempt, 'model_slug': context.task.model_slug}
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('proof envelope identity does not match current task/check/attempt/model')


def validate_build_proof(context: CheckContext) -> tuple[str, str, dict[str, Any]]:
    path = context.attempt_dir / 'artifacts/target/build-proof.json'
    if not path.is_file():
        return 'inconclusive', 'static-only: target exit 0 did not supply build-proof.json', {}
    proof = _require_dict(read_json(path), 'build-proof.json')
    _identity(proof, context)
    if proof.get('scope') != context.task.scope:
        raise ValueError('build proof scope mismatch')
    components = _require_dict(proof.get('components'), 'build-proof components')
    for name in BUILD_COMPONENTS[context.task.scope]:
        component = _require_dict(components.get(name), f'build-proof component {name}')
        if component.get('built') is not True or not isinstance(component.get('type'), str) or not component['type']:
            raise ValueError(f'missing actual target build evidence for {name}')
        raw_source = component.get('source')
        if not isinstance(raw_source, str) or not raw_source:
            raise ValueError(f'build source identity mismatch for {name}')
        source = Path(context.task.transplant_path) / raw_source
        if not is_path_within(source, context.task.transplant_path) or not source.is_file() or file_hash(source) != component.get('source_hash'):
            raise ValueError(f'build source identity mismatch for {name}')
    return 'pass', 'static contract and declared target runtime builds passed (local adapter evidence)', proof


def _positive(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def validate_eval_proof(context: CheckContext, spec: CheckSpec, results_relative: str) -> tuple[str, str, dict[str, Any]]:
    root = context.attempt_dir / 'artifacts/target'
    results = safe_artifact(root, results_relative)
    try:
        records = [json.loads(line) for line in results.read_text().splitlines() if line.strip()]
    except (ValueError, OSError) as exc:
        raise ValueError('invalid native eval JSONL: ' + str(exc)) from exc
    if not records or any(not isinstance(record, dict) for record in records):
        raise ValueError('eval results contain no native rollout records')
    proof_path = root / 'eval-proof.json'
    if not proof_path.is_file():
        return 'inconclusive', 'native records lack eval-proof.json identity/config/new-run evidence', {'records': len(records)}
    proof = _require_dict(read_json(proof_path), 'eval-proof.json')
    _identity(proof, context)
    benchmark = spec.eval_benchmark
    if benchmark not in NATIVE_RUNNERS:
        return 'inconclusive', 'selected benchmark has no verified native record adapter', proof
    if proof.get('benchmark') != benchmark:
        raise ValueError('eval benchmark identity mismatch')
    source = Path(context.task.transplant_path) / context.task.landing_dir / 'eval/orchestrator/runners' / NATIVE_RUNNERS[benchmark]
    if not source.is_file() or file_hash(source) != proof.get('native_source_hash'):
        raise ValueError('selected-framework native runner source identity missing or changed')
    if file_hash(results) != proof.get('results_hash'):
        raise ValueError('eval envelope does not bind actual native results')
    summary_rel = proof.get('summary_path', 'summary.json')
    if not isinstance(summary_rel, str) or not summary_rel:
        raise ValueError('eval summary_path must be a non-empty relative path')
    summary = _require_dict(read_json(safe_artifact(root, summary_rel)), 'eval summary.json')
    if (summary.get('new_records') != len(records) or not _positive(summary.get('new_records')) or
            not _positive(summary.get('elapsed_sec')) or not _positive(proof.get('policy_calls'))):
        raise ValueError('cached eval or no new rollout/policy calls')
    layer = proof.get('layer')
    if layer not in EVAL_LAYERS or EVAL_LAYERS.index(layer) < EVAL_LAYERS.index(spec.eval_layer):
        raise ValueError('eval smoke layer is below the frozen goal')
    random_init = proof.get('random_init')
    if not isinstance(random_init, bool) or (random_init and layer in ('checkpoint_smoke', 'task_success')):
        raise ValueError('random-init cannot claim checkpoint smoke or task success')
    checkpoint = context.task.ckpt
    if layer in ('checkpoint_smoke', 'task_success') and not checkpoint:
        return 'inconclusive', 'checkpoint smoke requires a declared real checkpoint identity', proof
    seen = set()
    for record in records:
        if record.get('benchmark') != benchmark or normalize_model_slug(str(record.get('model_name', ''))) != context.task.model_slug:
            raise ValueError('native record has wrong benchmark/model identity')
        if random_init:
            if record.get('checkpoint') not in ('', None):
                raise ValueError('random-init native record must not claim a checkpoint')
        elif checkpoint and record.get('checkpoint') != checkpoint:
            raise ValueError('native record has wrong checkpoint identity')
        elif not checkpoint and record.get('checkpoint') not in ('', None):
            raise ValueError('native record claims an undeclared checkpoint')
        episode = record.get('episode_id')
        if not isinstance(episode, str) or not episode or episode in seen:
            raise ValueError('native record episode identity is missing or duplicated')
        seen.add(episode)
        if (not _positive(record.get('steps')) or not _positive(record.get('episode_time_sec')) or
                not _positive(record.get('avg_inference_latency_ms')) or record.get('runtime') != 'sim' or
                record.get('success') not in (0, 1) or not isinstance(record.get('server_metadata'), dict) or
                record.get('error_type') or record.get('error_message')):
            raise ValueError('native record lacks executed rollout/inference evidence or contains an infrastructure error')
        if 'failure_reason' not in record:
            raise ValueError('native record lacks failure reason field')
    configs = proof.get('configs')
    if not isinstance(configs, dict) or any(key not in configs for key in ('official', 'effective', 'checkpoint')) or not proof.get('official_source'):
        return 'inconclusive', 'official/effective/checkpoint configuration provenance is unverified', proof
    values = {}
    for key in ('official', 'effective', 'checkpoint'):
        if not isinstance(configs[key], str) or not configs[key]:
            raise ValueError(f'eval config path for {key} must be a non-empty string')
        values[key] = _require_dict(read_json(safe_artifact(root, configs[key])), f'eval {key} config')
    if any(any(field not in value or value[field] is None for field in PARITY_FIELDS) for value in values.values()):
        return 'inconclusive', 'official configuration parity checklist is incomplete', proof
    provenance = proof['official_source']
    if not isinstance(provenance, dict) or not provenance.get('url') or not isinstance(provenance.get('artifact'), str) or not provenance.get('artifact'):
        return 'inconclusive', 'official source/config evidence is missing', proof
    official_artifact = safe_artifact(root, provenance['artifact'])
    if not official_artifact.is_file() or file_hash(official_artifact) != provenance.get('hash'):
        raise ValueError('official source artifact identity mismatch')
    if layer != 'mock' and not str(provenance['url']).startswith('https://'):
        return 'inconclusive', 'real eval lacks an official HTTPS source identifier', proof
    for field in PARITY_FIELDS:
        if values['official'][field] != values['effective'][field] or values['official'][field] != values['checkpoint'][field]:
            raise ValueError('official/effective/checkpoint config mismatch: ' + field)
    if layer == 'task_success':
        # No invented success threshold or episode count. Require the adapter's official protocol proof.
        if proof.get('official_protocol_completed') is not True or proof.get('domain_checkpoint_verified') is not True:
            return 'inconclusive', 'task-success lacks official protocol and domain checkpoint evidence', proof
    return 'pass', f'{benchmark} {layer} evidence verified locally; not independent/native-host acceptance', proof
