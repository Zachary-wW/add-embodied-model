# `add-embodied-model`

Multi-harness plugin (**Claude Code**, **Codex**, and **Pi**) for porting, verifying, and precision-aligning upstream embodied VLA models into [`baidu-baige/LoongForge`](https://github.com/baidu-baige/LoongForge), with read-only `base_paths` guards, dual-environment isolation, and bounded precision alignment.

- **Repository**: `https://github.com/Zachary-wW/add-embodied-model`
- **Design Proposal**: [`docs/add-embodied-model-proposal.md`](docs/add-embodied-model-proposal.md)

## What Is Included

- **Entry skill** (`plugins/add-embodied-model/skills/add-embodied-model/SKILL.md`): four-stage closed loop — **Prepare -> Adapt -> Validate & Align (max 10 rounds) -> Report**.
- **Directly maintained embodied skills** (authoritative methodology & criteria):
  - `plugins/add-embodied-model/skills/model-adaptation/`
  - `plugins/add-embodied-model/skills/precision-alignment/`
  - `plugins/add-embodied-model/skills/vla-model-eval-adapter/`
- **Two zero-noise hooks + Pi extension**:
  - `plugins/add-embodied-model/hooks/session-start.py`: restores a compact active-task summary on session start/compaction (silent when no task is active or `ADD_EMBODIED_MODEL_SESSION_HOOK=off`).
  - `plugins/add-embodied-model/hooks/guard-base-readonly.py`: hard-blocks `Edit`/`Write` targeting any path inside read-only `base_paths` (including symlinks and `..` traversal); ignores `Bash`.
  - `plugins/add-embodied-model/pi/index.ts`: Pi extension wiring `before_agent_start` and `tool_call` (`edit`/`write`) to the same hooks.
- **Lean 3-command validator (`scripts/run.py`)**: `prepare`, `check <id>`, `report` (5 stdlib-only Python modules).

---

## One-Click Installation

### Claude Code

```text
/plugin marketplace add https://github.com/Zachary-wW/add-embodied-model
/plugin install add-embodied-model@add-embodied-model
```

Invoke with `/add-embodied-model`.

### Codex

```bash
codex plugin marketplace add https://github.com/Zachary-wW/add-embodied-model
codex plugin add add-embodied-model@add-embodied-model
```

Invoke with `$add-embodied-model`. Review and trust the `SessionStart` hook via `/hooks`.

### Pi (1.7+)

```bash
pi install https://github.com/Zachary-wW/add-embodied-model
```

Loads all 4 bundled skills and `plugins/add-embodied-model/pi/index.ts`. Invoke with `/skill:add-embodied-model`.

---

## Host Capability Boundaries

| Host | Install & Trigger | Session Recovery | Read-Only BASE Guard |
| --- | --- | --- | --- |
| **Claude Code** | marketplace plugin, `/add-embodied-model` | `SessionStart` hook | `PreToolUse` (`Edit\|Write` only) + BASE content verification in `check`/`report` |
| **Codex** | marketplace plugin, `$add-embodied-model` | `SessionStart` hook only | No native write hook in Codex plugins; BASE integrity is verified by `check`/`report` |
| **Pi** | `pi install`, `/skill:add-embodied-model` | `before_agent_start` extension | `tool_call` (`edit`/`write` only) + BASE content verification in `check`/`report` |

`Edit`/`Write` hooks cannot block same-user `Bash` writes; every `check` and `report` therefore verifies all `base_paths` content baselines (including Git-ignored files) directly, rejects target mutations during check execution, and marks receipts stale if either target code or `check-plan.json` acceptance criteria change.

---

## Quick-Start Workflow

1. **Prepare a task** (use an isolated LoongForge worktree, two distinct Python environments, and a `run_root` outside all `base_paths` and `transplant_path`):

```bash
export RUN_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/aem-task.XXXXXX")"

python3 plugins/add-embodied-model/skills/add-embodied-model/scripts/run.py prepare \
  --model "<model-name>" \
  --base-path "<path/to/upstream-repo-1>" \
  [--base-path "<path/to/upstream-repo-2>"] \
  --transplant-path "<path/to/LoongForge>" \
  --landing-dir loongforge/embodied \
  --scope all \
  --base-env "<path/to/base-env/bin/python>" \
  --target-env "<path/to/loongforge-env/bin/python>" \
  [--tokenizer "<path/to/tokenizer>"] \
  [--ckpt "<path/to/checkpoint>"] \
  [--datasets "<path/to/dataset>"] \
  --max-rounds 10 \
  --run-root "$RUN_ROOT"
```

2. **Run layered outer gates** (`registration` -> optional `inputs` -> `train_loss` -> `eval`):

```bash
# Static contract + optional target runtime smoke
python3 plugins/add-embodied-model/skills/add-embodied-model/scripts/run.py check registration \
  --run-root "$RUN_ROOT" \
  [--target-cmd "{python} -c '...'"]

# Dual-env 5-10 step training loss & grad comparison (offline)
python3 plugins/add-embodied-model/skills/add-embodied-model/scripts/run.py check train_loss \
  --run-root "$RUN_ROOT" \
  --base-cmd "<base_env launch writing metrics/tfevents to {artifact_dir}>" \
  --target-cmd "<target_env launch writing metrics/tfevents to {artifact_dir}>"
```

3. **Generate the PR audit report**:

```bash
python3 plugins/add-embodied-model/skills/add-embodied-model/scripts/run.py report \
  --run-root "$RUN_ROOT"
```

---

## Offline Verification Suite

All tests run with Python 3.10+ stdlib (no internet or GPU required):

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
```
