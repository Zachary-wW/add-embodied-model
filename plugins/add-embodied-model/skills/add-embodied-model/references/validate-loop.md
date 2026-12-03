# Validation & Precision-Alignment Loop Reference

This reference governs **Stage 3 (Validate & Align)** and **Stage 4 (Report)** in `add-embodied-model`. The three bundled embodied skills define acceptance; this CLI does not invent extra mandatory gates or model-specific numerical constants.

## 1. Layered Outer Gates (`run.py check`)

Run outer gates before injecting probes into `transplant_path`. Every cross-env measurement runs `base_env` and `target_env` in separate subprocesses and compares offline artifacts.

| Gate ID | Required When | Execution | Pass Criterion |
| --- | --- | --- | --- |
| `registration` | All scopes | AST static contract scan + optional `--target-cmd` runtime build smoke | Static contracts pass (`@register_model("<slug>")`, `MODEL_SCHEMA`, `dataset_builder.py`, `xvla` flat layout, zero BASE leaks, probes OFF, zero `_internal` eval files); if `--target-cmd` is provided, it exits `0` with non-empty declared artifacts. |
| `inputs` | Optional Rule 1 diagnostic | Separate environments dump `checksums.json` | Non-empty checksum dicts with identical key sets and values; only a fresh `inputs pass` (same `transplant_fingerprint`) routes first-step loss divergence to Rule 2. |
| `train_loss` | `{all, train}` | Real launch scripts, 5–10 steps, fp32 total/subloss/grad artifacts (`tfevents` legacy `scalars` or `tensors`, or `metrics.json`) | Deterministic fp32 **bit equality** (`struct.pack('!f', v)`). Explicit `--numerical-mode non_deterministic` requires `>=3` runs **each**. Explicit `--loss-tol` is a labeled max pairwise absolute delta across repeats for each required scalar (including grad norm). |
| `eval` | `{all, eval}` | Target eval runner command under `vla-model-eval-adapter` | Exit `0` with at least one non-empty artifact under `artifacts/target/` (plus any declared `--expect-target` artifacts); `checkpoint_smoke` and `task_success` require a declared `--ckpt`. |

Key invariants:
- `run_root` must stay outside all `base_paths` and `transplant_path`; symlinked output paths escaping `run_root` or pointing into BASE are rejected.
- Subprocesses prepend the role's Python `bin/` directory to `PATH` (so both `{python}` and bare `python`/`python3`/`torchrun` resolve to the prepared environment), strip `PYTHONPATH`/`PYTHONHOME`, set `PYTHONDONTWRITEBYTECODE=1` on BASE, and run in their own session (`start_new_session=True`) with PID/PGID cleanup recorded in `pids.json`.
- Target code is fingerprinted **before** and **after** each check; mutating `transplant_path` during a check fails the check.
- Missing/empty declared artifacts fail even when a subprocess exits `0`; absolute, `..`, and symlink-escape artifact roots or files are rejected.
- Any BASE content mutation since `prepare` (including Git-ignored files) forces `fail` (initial Git dirty state is tracked separately from post-prepare mutation).
- Every `train_loss` run is checked against the full BASE step union plus the frozen 5–10 step window and required channels (no intersection masking).

## 2. Failure Symptom Routing (Inner Drill-Down)

Read the **newest** `checks/train_loss/<NNN>/receipt.json -> symptom`. "First step" means the declared `step_origin` (default `1`).

1. **`suggested_rule == "rules/01"`** (first-step loss divergence without a fresh `inputs pass`): open `../../precision-alignment/rules/01-input-alignment.md`. Lock dataloader checksums (`world_size=1, num_workers=0, SequentialSampler, PARITY_DATA_SEED`) and `PARITY_FM_SEED` noise/timestep draw order.
2. **`suggested_rule == "rules/02"`** (fresh `inputs pass`, first-step loss diverges): open `../../precision-alignment/rules/02-forward-loss-alignment.md`. Run `WPROBE=1` + `diff_weight_probe.py` (`name-set -> shape -> dtype -> sha1`), then `VPROBE2=1` activation bisect.
3. **`suggested_rule == "rules/03"`** (first-step grad-only divergence or divergence at `step > step_origin`): open `../../precision-alignment/rules/03-backward-optimizer-alignment.md`. Check `GRAD_PROBE=1` coverage (`n=`), effective engine config (`dump_effective_ds_config.py`), clipping/updates, and `LambdaLR` step-0 LR behavior.
4. **`status == "inconclusive"`**: explicit non-deterministic mode with `<3` repeats per side, or unresolved nonzero-spread band analysis. Preserve `inconclusive`; never silently relax criteria.

## 3. Single-Variable Iteration & Bounded Stop Rule

For each repair round:
1. State a single-variable root-cause hypothesis.
2. Edit only `transplant_path` (keep all parity probes default-OFF; never touch `base_paths`).
3. Re-run `run.py check train_loss --run-root <run_root> --hypothesis "<one-variable hypothesis>" --base-cmd "..." --target-cmd "..."`.

Stop (enforced by the Skill workflow; `run.py` and `session-start.py` track attempts against `max_rounds`) and emit a diagnostic handoff report if:
- **10 rounds** (`max_rounds`) are exhausted,
- **2 consecutive rounds** on the same hypothesis show no measurable improvement, or
- a missing LoongForge framework capability is discovered.

## 4. Final Audit (`run.py report`)

- Selects the highest numbered attempt per gate once: missing receipt -> `pending`, malformed receipt -> `corrupt` (never falls back to an older `pass`).
- Marks receipts `stale` whenever `transplant_path` content or `check-plan.json` acceptance criteria (`plan_digest`) changed after the check ran.
- Rechecks BASE content cleanliness since `prepare` (including Git-ignored files) and re-runs AST static registration contracts live.
- Atomically writes `<run_root>/report.md` (`trust_mode: local`, rejecting symlink targets) and exits `0` only when BASE is clean, static contracts pass, and all required gates are `pass`.
