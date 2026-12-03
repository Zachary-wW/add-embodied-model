# Working on `add-embodied-model`

Read `README.md`, `docs/add-embodied-model-proposal.md`, and the relevant maintained skill under `plugins/add-embodied-model/skills/` before making changes.

## Hard Contracts

- **Authoritative skills**: The three maintained embodied skills (`model-adaptation`, `precision-alignment`, `vla-model-eval-adapter`) define adaptation steps, validation gates, and numerical acceptance. Maintain fixes directly in this repository; do not add skill-sync scripts, lock files, or overlays, and do not invent extra mandatory gates or arbitrary loss constants.
- **Zero-noise hooks**: Only `SessionStart` and `PreToolUse` matching `Edit|Write` (plus Pi's corresponding `before_agent_start` and `tool_call` for `edit`/`write`) are allowed. Do not add `PostToolUse`, Bash regex blockers, or blocking `Stop` hooks. Codex's manifest declares `SessionStart` only; filesystem protection uses opt-in `tools/codex_protected.py`.
- **Read-only `base_paths`**: Every upstream reference repository in `base_paths` is strictly read-only. Never reset, clean, patch, install into, or write probes into `base_paths`. Keep probes outside BASE and default OFF on target.
- **Dual-env isolation**: Run `base_env` and `target_env` in separate subprocesses and compare dumped artifacts offline. Never install BASE dependencies into `target_env`.
- **Flat LoongForge data layout**: Inside `loongforge/embodied/data/datasets/<model>/`, keep files flat like `datasets/xvla/` (only `transforms/` allowed as a subdirectory; no nested `dataset/`, `schema/`, or `utils/` subdirectories; no model files dumped into `datasets/` root).
- **Bounded repair budget**: Default `max_rounds=10` tracked in `rounds.json` with pre-patch reservations (`--reserve-repair`). Preserve `not_run`, `inconclusive`, `stale`, `pending`, and `corrupt` findings honestly; never fall back from a newest incomplete/corrupt attempt to an older pass.
- **Scoped cleanup**: Use isolated target worktrees and unique `run_root` directories. Kill only this task's recorded PID/PGID; never touch unrelated processes.
- **Open-source hygiene**: Never commit machine-local paths, private endpoints, or `_internal` eval YAML/script files.

## Verification

Run the offline verification suite before committing:

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
```
