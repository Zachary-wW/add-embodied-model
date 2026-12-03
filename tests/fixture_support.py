"""Temporary CPU fixtures. These are not real LoongForge/model acceptance evidence."""
from __future__ import annotations

import json
from pathlib import Path

REGISTRY = 'loongforge/embodied/model/registry.py'
RUNTIME = 'loongforge/embodied/fixture_runtime.py'


def enhance_target_fixture(files: dict[str, str]) -> dict[str, str]:
    files = dict(files)
    if REGISTRY not in files:
        return files
    for package in ('loongforge', 'loongforge/embodied', 'loongforge/embodied/model'):
        files.setdefault(package + '/__init__.py', '')
    files[REGISTRY] += "\ndef register_model(name):\n    def register(cls):\n        MODEL_REGISTRY[name] = cls\n        return cls\n    return register\n"
    files[RUNTIME] = "class DataLoader:\n    def __iter__(self):\n        return iter([[1.0]])\n\nclass Trainer:\n    def __init__(self, model, data):\n        self.model, self.data = model, data\n\nclass Factory:\n    pass\n\nclass PayloadBuilder:\n    pass\n"
    return files


def write_build_driver(path: Path) -> Path:
    path.write_text('''import hashlib, importlib, json, os, sys
from pathlib import Path
from loongforge.embodied.fixture_runtime import DataLoader, Trainer, Factory, PayloadBuilder
slug = os.environ['ADD_EMBODIED_MODEL_MODEL_SLUG']
module = importlib.import_module('loongforge.embodied.model.' + slug + '.modeling_' + slug)
from loongforge.embodied.model.registry import MODEL_REGISTRY
model = MODEL_REGISTRY[slug]()
data = DataLoader()
assert next(iter(data)) == [1.0]
objects = {'model': model, 'dataloader': data, 'trainer': Trainer(model, data), 'factory': Factory(), 'payload_builder': PayloadBuilder()}
components = {}
for name, obj in objects.items():
    source = Path(sys.modules[type(obj).__module__].__file__)
    components[name] = {'built': True, 'type': type(obj).__qualname__, 'source': str(source.relative_to(Path.cwd())), 'source_hash': 'sha256:' + hashlib.sha256(source.read_bytes()).hexdigest()}
proof = {'schema_version': 1, 'task_id': os.environ['ADD_EMBODIED_MODEL_TASK_ID'], 'check_id': os.environ['ADD_EMBODIED_MODEL_CHECK_ID'], 'attempt': int(os.environ['ADD_EMBODIED_MODEL_ATTEMPT']), 'model_slug': slug, 'scope': os.environ['ADD_EMBODIED_MODEL_SCOPE'], 'components': components, 'evidence_kind': 'cpu_fixture'}
Path(sys.argv[1], 'build-proof.json').write_text(json.dumps(proof))
''')
    return path


def complete_steps(payload: dict) -> dict:
    """Build a declared five-step CPU fixture, retaining deliberate metric differences."""
    payload = json.loads(json.dumps(payload))
    steps = payload.get('steps', {})
    if not steps:
        return payload
    last = steps[str(max(map(int, steps)))]
    for step in range(1, 6):
        values = steps.setdefault(str(step), dict(last))
        if 'loss' in values:
            values.setdefault('action_loss', values['loss'])
            values.setdefault('grad_norm', 0.5)
    return payload
