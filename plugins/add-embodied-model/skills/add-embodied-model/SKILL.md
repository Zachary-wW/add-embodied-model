---
name: add-embodied-model
argument-hint: "model=<name> base_paths=<p1,p2,...> transplant_path=<LoongForge> landing_dir=loongforge/embodied scope=all base_env=<py> target_env=<py> tokenizer=<p> ckpt=<p> datasets=<p>"
description: >-
  End-to-end plugin workflow for porting, verifying, and precision-aligning an
  upstream embodied VLA model into baidu-baige/LoongForge under strict dual-env
  isolation and read-only base repo guards. Runs a four-stage closed loop
  (Prepare -> Adapt -> Validate & Align up to 10 rounds -> Report) anchored to
  the bundled model-adaptation, precision-alignment, and vla-model-eval-adapter
  skills. Trigger on /add-embodied-model or requests to port/adapt an embodied
  VLA model into LoongForge.
---

# Add Embodied Model (LoongForge)

Four-stage closed loop: **Prepare -> Adapt -> Validate & Align (max 10 rounds) -> Report**.

All adaptation steps, validation gates, and numerical criteria are anchored strictly to the three bundled skills in this plugin (`../model-adaptation/SKILL.md`, `../precision-alignment/SKILL.md`, `../vla-model-eval-adapter/SKILL.md`). Never invent extra mandatory gates or arbitrary loss thresholds.

## Inputs and Upfront Confirmation

Collect and echo all required parameters before running any command or editing any file:

- `model`: target embodied model name (e.g. `giga-brain0.7`; normalized to `snake_case` `giga_brain0_7`).
- `base_paths`: one or more **read-only** upstream repos (e.g. `giga-brain-0`, `giga-datasets`, `giga-models`, `giga-train`) plus the upstream canonical launch script. If multiple candidate launch scripts exist, ask the user once to pick the canonical one.
- `transplant_path` & `landing_dir`: target LoongForge repo and landing root (default `loongforge/embodied`).
- `scope`: `all` (train + precision align + eval), `train` (skip eval), `eval` (eval integration only), or `data` (dataset module only).
- `base_env` & `target_env`: two **isolated** Python executables. Never install upstream dependencies into `target_env`.
- Local assets: `tokenizer`, `ckpt`, `datasets`. If GPU or `ckpt` is missing, mark GPU gates `not_run` and never claim numerical alignment passed.
- Optional: `--loss-tol <float>` (default uses `precision-alignment` strict criteria), `--max-rounds <int>` (default `10`), `--run-root <dir>` (unique and outside all `base_paths`).
- Freeze numerical mode, logged step origin, 5–10-step window, total/subloss/grad tags, and selected eval benchmark/evidence layer during `prepare`; see [`references/evidence-contract.md`](references/evidence-contract.md).

## Stage 1: Prepare

Freeze task identity, verify `base_paths` and `transplant_path` are not swapped, snapshot both Python environments and package diffs, check asset existence, and record BASE content baselines. Initially dirty Git state is recorded separately from mutation since prepare; re-prepare cannot silently replace a mutated BASE baseline.

```bash
python3 <skill-dir>/scripts/run.py prepare \
  --model "<model>" \
  --base-path "<base_1>" [--base-path "<base_2>" ...] \
  --transplant-path "<transplant_path>" \
  --landing-dir "${landing_dir:-loongforge/embodied}" \
  --scope "<scope>" \
  --base-env "<base_env>" \
  --target-env "<target_env>" \
  [--tokenizer "<tokenizer>"] [--ckpt "<ckpt>"] [--datasets "<datasets>"] \
  [--loss-tol <tol>] [--max-rounds 10] \
  [--numerical-mode deterministic] [--step-origin 1] [--num-steps 5] \
  [--total-loss-channel "<tag>"] [--loss-channel "<subloss_tag>"] [--grad-channel "<grad_tag>"] \
  [--eval-benchmark "<benchmark>"] [--eval-layer checkpoint_smoke] \
  --run-root "<run_root>"
```

Do not proceed if `prepare` exits non-zero. Echo the resolved path mapping back to the user.

## Stage 2: Adapt

Follow `../model-adaptation/SKILL.md` (`Rule 0 -> Rule 1 -> Rule 2 -> Rule 3`) and [`references/loongforge-integration.md`](references/loongforge-integration.md):

1. **Rule 0 (Framework contracts & 5 registries)**: Classify the port (variant / new architecture on existing engine / framework gap -> stop). Verify BASE's canonical training engine (`ddp` / `fsdp` / `deepspeed`). Wire LoongForge's 5 real extension points (`model/<slug>/modeling_<slug>.py` + `model_configuration_<slug>.py`, `train/config_map.py`, `data/datasets/dataset_builder.py`, `data/datasets/sampler_builder.py`, `train/trainers/trainer_builder.py`).
2. **Rule 1 (Dataset & sampling alignment)**: Place model data code under `loongforge/embodied/data/datasets/<slug>/` **flat like `datasets/xvla/`** (only `transforms/` allowed as a subdirectory; no nested `dataset/`/`schema/`/`utils/`; no files dumped into `datasets/` root). Reuse stock `lerobot_dataset.py` when compatible, or register a `--dataset-strategy` loader for custom schemas.
3. **Rule 2 (Network / architecture alignment)**: Normalize formatting diffs first (`../model-adaptation/tools/codenorm.py`, `diff_live_code.sh`) and align live ops (module order, fp64 RoPE, Norm `eps`, fp32 loss reduction, attention backend, frozen `.eval()` / `requires_grad=False`, dynamic batch shapes).
4. **Rule 3 (Trainer & engine alignment)**: Run both sides on the same distributed engine (`--distributed-strategy {ddp,fsdp,deepspeed}`), match optimizer/param groups, scheduler + step-0 LR behavior, gradient clipping/accumulation, and `--loss-log-rank 0`.

If `scope` is `eval`, skip training adaptation and follow `../vla-model-eval-adapter/SKILL.md` directly.

## Stage 3: Validate & Align (Bounded Loop, Max 10 Rounds)

Follow [`references/validate-loop.md`](references/validate-loop.md) and `../precision-alignment/SKILL.md`.

### 3A. Outer Non-Invasive Gates (`run.py check`)

Run gates from cheapest to most expensive. Every cross-env run executes `base_env` and `target_env` in separate subprocesses and compares offline artifacts:

1. **`registration` (0 GPU, required)**:
   ```bash
   python3 <skill-dir>/scripts/run.py check registration --run-root "<run_root>"
   ```
   Static checks enforce scope-relevant wiring, `xvla`-style flat `data/datasets/<slug>/` layout, zero `base_paths` imports/paths, default-OFF parity probes, and zero `_internal` eval files. Without a target build command this is **static-only/inconclusive**, not runtime acceptance. A target adapter must actually build the scope-relevant components and emit `build-proof.json`; exit `0` alone is insufficient (see the evidence contract).
2. **`inputs` (optional early gate for complex custom datasets)**:
   ```bash
   python3 <skill-dir>/scripts/run.py check inputs --run-root "<run_root>" \
     --base-cmd "..." --target-cmd "..."
   ```
3. **`train_loss` (required when `scope` in `{all, train}`)**:
   Run BASE and LoongForge real launch scripts for 5-10 steps (covering step-1 and step-2+ updates) with matching weights/slice/hyperparams, extracting fp32 total loss, sub-channel losses, and grad norms (`../precision-alignment/tools/read_tb.py` or `metrics.json`):
   ```bash
   python3 <skill-dir>/scripts/run.py check train_loss --run-root "<run_root>" \
     --base-cmd "..." --target-cmd "..." [--runs-per-side 3] [--loss-tol <tol>]
   ```
   - Default **strict** mode is true fp32 bit equality, never an epsilon. Explicit `--numerical-mode non_deterministic` requires `--runs-per-side >= 3` on **each** side, even if means match. Observed per-quantity ranges are recorded; unresolved nonzero-spread band decisions remain **inconclusive**, not automatic passes.
   - Every run must contain the complete BASE step union plus the frozen window and declared total/subloss/grad channels. Declare actual subloss tags with repeated `--loss-channel` during prepare; missing declarations cannot establish full training acceptance. Extra undeclared diagnostic channels are ignored.
   - User **override** mode: `--loss-tol` means maximum pairwise absolute delta across repeats for **each** required scalar, including gradients. It is not a relative tolerance or mean shortcut and is prominently labeled in `report.md`.
4. **`eval` (required when `scope` in `{all, eval}`)**:
   Follow `../vla-model-eval-adapter/SKILL.md` (official inference-config parity gate, `factories/`, `payload_builders/`, `action_decoders/`, public-only YAML & `run_<benchmark>_eval.sh`, zero `_internal` files) and record via `run.py check eval`. The selected framework's native rollout records plus `eval-proof.json` must prove current identities, new policy/rollout work, official/effective/checkpoint parity, and the frozen evidence layer. Unsupported record adapters or missing official evidence remain inconclusive; mock/random-init cannot establish checkpoint smoke or task success.

### 3B. Inner Precision Drill-Down (Only When `train_loss` Fails)

Read `symptom.suggested_rule` from `checks/train_loss/<attempt>/receipt.json` and route surgically:

- `rules/01` (`../precision-alignment/rules/01-input-alignment.md`): step-1 divergence before inputs are proven bit-exact -> lock `dataloader_checksum` (`world_size=1, num_workers=0, SequentialSampler, PARITY_DATA_SEED`) and `PARITY_FM_SEED`.
- `rules/02` (`../precision-alignment/rules/02-forward-loss-alignment.md`): inputs locked, step-1 loss diverges -> `WPROBE=1` + `diff_weight_probe.py` (name-set -> shape -> dtype -> sha1), then `VPROBE2=1` op bisect.
- `rules/03` (`../precision-alignment/rules/03-backward-optimizer-alignment.md`): step-1 loss matches, grad norm or step-2+ diverges -> `GRAD_PROBE=1` (verify `n=` coverage) + `dump_effective_ds_config.py` + `LambdaLR` step-0 LR check.

Before editing `transplant_path`, reserve one single-variable hypothesis **before the patch**:

```bash
python3 <skill-dir>/scripts/run.py check train_loss --run-root "<run_root>" \
  --reserve-repair --hypothesis "<one-variable hypothesis>"
# Patch only the reserved variable; keep probes default-OFF.
python3 <skill-dir>/scripts/run.py check train_loss --run-root "<run_root>" \
  --repair-round <reserved_number> --base-cmd "..." --target-cmd "..."
```

A baseline check must exist first. Diagnostic/repeat measurements on unchanged code consume no repair round. Interrupted reservations and their hypotheses persist through re-prepare; resume the same round. The CLI controls reservations/checks, not arbitrary same-user edits, and rejects unreserved post-baseline patches presented as diagnostics.

**Stop rule**: Stop and emit a diagnostic handoff report if (a) 10 alignment rounds are exhausted, (b) 2 consecutive rounds on the same hypothesis show no metric improvement, or (c) a missing LoongForge framework capability is found. Never relax thresholds silently.

## Stage 4: Report & PR Delivery

```bash
python3 <skill-dir>/scripts/run.py report --run-root "<run_root>"
```

`run.py report` validates the **newest** attempt only: missing/corrupt newest evidence never reuses an older pass. It rechecks live task/plan/environment/argv/code/BASE identity and artifact bytes, confirms BASE unchanged since prepare, and rechecks probes/layout. It writes `<run_root>/report.md` with `trust_mode: local`. A `READY FOR PR` gate summary is local evidence, not independent review or real-model acceptance; CPU fixtures do not prove native-host, GPU, or full eval support. Deliver only when exit code is `0` (or report honest `not_run` / diagnostic blockers).
