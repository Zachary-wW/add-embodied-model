# `add-embodied-model`

Multi-harness plugin (**Claude Code**, **Codex**, and **Pi**) for porting, verifying, and precision-aligning upstream embodied VLA models into [`baidu-baige/LoongForge`](https://github.com/baidu-baige/LoongForge), with read-only `base_paths` guards, dual-environment isolation, and bounded precision alignment.

- **Repository**: `https://github.com/Zachary-wW/add-embodied-model`
- **Architecture & evidence contract**: [`docs/add-embodied-model-proposal.md`](docs/add-embodied-model-proposal.md)

## What Is Included

- **Entry skill** (`plugins/add-embodied-model/skills/add-embodied-model/SKILL.md`): four-stage closed loop — **Prepare -> Adapt -> Validate & Align (max 10 rounds) -> Report**.
- **Directly maintained embodied skills** (authoritative methodology & criteria, maintained in-repo without sync scripts, lock files, or overlays):
  - `plugins/add-embodied-model/skills/model-adaptation/`
  - `plugins/add-embodied-model/skills/precision-alignment/`
  - `plugins/add-embodied-model/skills/vla-model-eval-adapter/`
- **Two zero-noise hooks + opt-in Codex protected launcher**:
  - `plugins/add-embodied-model/hooks/session-start.sh`: restores a compact active-task summary (qualified recorded statuses only) on session start/compaction; silent when no task is active.
  - `plugins/add-embodied-model/hooks/guard-base-readonly.py`: hard-blocks `Edit`/`Write` targeting any path inside read-only `base_paths` (including symlinks and `..` traversal); ignores `Bash`.
  - `plugins/add-embodied-model/pi/index.ts`: Pi extension wiring `before_agent_start` and `tool_call` (`edit`/`write`) to the same scripts.
  - `tools/codex_protected.py`: opt-in fail-closed native `:workspace` sandbox preflight and launcher for Codex (plain Codex plugin install declares `SessionStart` only and does not install a native write hook).
- **Three-command deterministic validator (`scripts/run.py`)**: `prepare`, `check <id>`, `report`.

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

Invoke with `$add-embodied-model` (or `$add-embodied-model:add-embodied-model`). Review and trust the `SessionStart` hook (`Loading add-embodied-model task context`) via `/hooks`.

For filesystem-level read-only BASE protection in Codex, launch Codex from a local checkout of this repository via the opt-in native sandbox wrapper:

```bash
python3 tools/codex_protected.py \
  --task-json "<run_root>/task.json" \
  --evidence "<run_root>/codex-preflight.json" \
  --probe-only
```

Drop `--probe-only` and pass Codex arguments after `--` to launch Codex inside the same verified `:workspace` sandbox. If BASE resides in an ambient-writable path (such as `/tmp`) or native sandboxing is unavailable, the wrapper fails closed with `BLOCKED`.

### Pi

```bash
pi install https://github.com/Zachary-wW/add-embodied-model
```

Loads all 4 bundled skills and `plugins/add-embodied-model/pi/index.ts`. Invoke with `/skill:add-embodied-model`.

---

## Host Capability Boundaries

| Host | Install & Trigger | Session Recovery | Read-Only BASE Guard |
| --- | --- | --- | --- |
| **Claude Code** | marketplace plugin, `/add-embodied-model` | `SessionStart` hook | `PreToolUse` (`Edit\|Write` only) + live BASE content verification in `check`/`report` |
| **Codex** | marketplace plugin, `$add-embodied-model` | `SessionStart` hook only | Plain plugin install provides **no** write hook; use opt-in `tools/codex_protected.py` (`:workspace` native sandbox) + live BASE content verification |
| **Pi** | `pi install`, `/skill:add-embodied-model` | `before_agent_start` extension | `tool_call` (`edit`/`write` only) + live BASE content verification in `check`/`report` |

`Edit`/`Write` hooks cannot block same-user `Bash` writes; every `check` and `report` therefore verifies all `base_paths` content baselines directly.

---

## Quick-Start Workflow

1. **Prepare a task** (use an isolated LoongForge worktree, two distinct Python environments, and a unique `run_root` outside all `base_paths`):

```bash
export RUN_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/aem-task.XXXXXX")"

python3 plugins/add-embodied-model/skills/add-embodied-model/scripts/run.py prepare \
  --model "<model-name>" \
  --base-path "<path/to/upstream-repo-1>" \
  [--base-path "<path/to/upstream-repo-2>"] \
  --transplant-path "<path/to/isolated-LoongForge-worktree>" \
  --landing-dir loongforge/embodied \
  --scope all \
  --base-env "<path/to/base-env/bin/python>" \
  --target-env "<path/to/loongforge-env/bin/python>" \
  [--tokenizer "<path/to/tokenizer>"] \
  [--ckpt "<path/to/checkpoint>"] \
  [--datasets "<path/to/dataset>"] \
  --loss-channel "<subloss-tag>" \
  --grad-channel grad_norm \
  --eval-benchmark libero \
  --eval-layer checkpoint_smoke \
  --max-rounds 10 \
  --run-root "$RUN_ROOT"
```

2. **Run layered outer gates** (`registration` -> optional `inputs` -> `train_loss` -> `eval`):

```bash
# Static contract + target runtime build proof (build-proof.json)
python3 plugins/add-embodied-model/skills/add-embodied-model/scripts/run.py check registration \
  --run-root "$RUN_ROOT" \
  --target-cmd "<target build smoke emitting {artifact_dir}/build-proof.json>"

# Dual-env 5-10 step training loss & grad comparison (offline)
python3 plugins/add-embodied-model/skills/add-embodied-model/scripts/run.py check train_loss \
  --run-root "$RUN_ROOT" \
  --base-cmd "<base_env launch writing metrics/tfevents to {artifact_dir}>" \
  --target-cmd "<target_env launch writing metrics/tfevents to {artifact_dir}>"
```

3. **Reserve single-variable repair rounds before patching** (when `train_loss` fails):

```bash
python3 plugins/add-embodied-model/skills/add-embodied-model/scripts/run.py check train_loss \
  --run-root "$RUN_ROOT" \
  --reserve-repair --hypothesis "<single-variable hypothesis>"

# Patch only the reserved variable in transplant_path (probes default OFF), then re-check:
python3 plugins/add-embodied-model/skills/add-embodied-model/scripts/run.py check train_loss \
  --run-root "$RUN_ROOT" \
  --repair-round 1 \
  --base-cmd "<base_env launch>" \
  --target-cmd "<target_env launch>"
```

4. **Generate the live PR audit report**:

```bash
python3 plugins/add-embodied-model/skills/add-embodied-model/scripts/run.py report \
  --run-root "$RUN_ROOT"
```

See [`plugins/add-embodied-model/skills/add-embodied-model/references/evidence-contract.md`](plugins/add-embodied-model/skills/add-embodied-model/references/evidence-contract.md) for the exact `build-proof.json`, `eval-proof.json`, and live binding contracts.

---

## Offline Verification Suite

All 87 unit, contract, evidence-binding, worktree, CPU TensorBoard, Codex sandbox, and end-to-end negative tests run with Python 3.10+ stdlib (no internet or GPU required):

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
```
