# Validation & Precision-Alignment Loop Reference

This reference governs **Stage 3 (Validate & Align)** and **Stage 4 (Report)** in `add-embodied-model`. The maintained embodied skills define acceptance; this CLI does not add model-specific gates or numerical constants.

## 1. Layered Outer Gates (`run.py check`)

Run outer gates before injecting probes into `transplant_path`. Every cross-env measurement uses separate BASE/target subprocesses and offline artifacts.

| Gate ID | Required When | Execution | Pass Criterion |
| --- | --- | --- | --- |
| `registration` | All scopes | Static scan plus scope-specific target build adapter | Static contracts plus actual build evidence. No target command or exit `0` without `build-proof.json` is **static-only/inconclusive**. Data requires a dataloader; train requires model/dataloader/trainer; eval requires model/factory/payload builder; all combines them. |
| `inputs` | Optional Rule 1 diagnostic | Separate environments dump `checksums.json` | Exact nonempty checksum maps with matching keys and values; only a **current eligible** inputs receipt permits Rule 2 routing. |
| `train_loss` | `{all, train}` | Real launch scripts, 5–10 declared steps, fp32 total/subloss/grad artifacts | Deterministic fp32 **bit equality**. Explicit non-deterministic mode requires ≥3 runs **each** and records per-quantity ranges; unresolved nonzero-spread decisions stay inconclusive. Explicit `--loss-tol` is a labeled maximum pairwise absolute delta for each required scalar, including gradients. |
| `eval` | `{all, eval}` | Selected benchmark run script plus native records and proof/config envelope | Current identities, new rollout/policy work, official/effective/checkpoint parity, and evidence at least as strong as the frozen layer. Arbitrary text/JSON, cached results, or a weaker smoke never pass. |

Freeze `--numerical-mode`, `--step-origin`, `--num-steps`, `--total-loss-channel`, repeated `--loss-channel` and `--grad-channel`, `--eval-benchmark`, and `--eval-layer` during prepare. Default numerical mode is deterministic, origin `1`, window `5`, total `loss`, and grad `grad_norm`; subloss tags must be declared. The comparison checks **every** run against the complete BASE step union plus the frozen window/channels, not repeat intersections. Extra undeclared diagnostics may be ignored. A one-step loss-only artifact cannot establish the skill's training acceptance.

Anti-false-positive invariants:
- Missing declared artifacts fail even when a subprocess returns `0`; absolute, traversal, and symlink-escape artifact paths are rejected.
- Any BASE content mutation since prepare fails. Initially dirty Git state is recorded separately and is not silently reset or cleaned.
- Each subprocess owns a recorded PID/PGID (`start_new_session=True`); cleanup touches only this task's process group. No broad kills or GPU-process interference.
- Task/plan/current environment/effective argv/start+end target and BASE state/actual artifact hashes are bound for **all** gates. Start/end drift cannot attest the final code.

See [Evidence and Adapter Contract](evidence-contract.md) for exact envelope schemas and local-trust limits.

## 2. Failure Symptom Routing (Inner Drill-Down)

Read the **newest** `checks/train_loss/<attempt>/receipt.json -> symptom`. "First step" means the declared `step_origin`, not an inferred zero/one-based convention.

1. **`suggested_rule == "rules/01"`** (first-step loss divergence without currently eligible inputs): open `../../precision-alignment/rules/01-input-alignment.md`. Lock dataloader checksums (`world_size=1, num_workers=0, SequentialSampler, PARITY_DATA_SEED`) and `PARITY_FM_SEED` noise/timestep draw order.
2. **`suggested_rule == "rules/02"`** (current inputs passed, first-step loss diverges): open `../../precision-alignment/rules/02-forward-loss-alignment.md`. Run `WPROBE=1` + `diff_weight_probe.py` (`name-set -> shape -> dtype -> sha1`), then `VPROBE2=1` activation bisect.
3. **`suggested_rule == "rules/03"`** (first-step grad-only or later-step divergence): open `../../precision-alignment/rules/03-backward-optimizer-alignment.md`. Verify `GRAD_PROBE=1` coverage `n=`, effective engine config, clipping/updates, and the `LambdaLR` step-0 LR behavior.
4. **`status == "inconclusive"`**: explicit non-deterministic mode with fewer than three repeats requires ≥3 on **both** sides, even if means match. Nonzero-spread ranges are evidence for the skill's band analysis, not an automatic overlap/factor/epsilon pass. Preserve unresolved decisions; do not relax criteria.

## 3. Single-Variable Iteration & Bounded Stop Rule

After a baseline train-loss measurement, reserve each repair **before editing**:

```bash
python3 <skill-dir>/scripts/run.py check train_loss --run-root <run_root> \
  --reserve-repair --hypothesis "<one-variable hypothesis>"
# Edit only the reserved variable in target, with probes default-OFF.
python3 <skill-dir>/scripts/run.py check train_loss --run-root <run_root> \
  --repair-round <number> --base-cmd "..." --target-cmd "..."
```

`rounds.json` persists the task identity, original budget, hypothesis, pre-patch fingerprint, attempt links, and reserved/checking/checked state. Round `11` is rejected before a patch when `max_rounds=10`. Re-prepare retains the ledger and original BASE baseline while invalidating earlier receipts through a new preparation identity. Interrupted checks resume the same reservation. Unchanged diagnostic/repeat measurements consume no repair; unreserved post-baseline code changes cannot masquerade as diagnostics. The CLI enforces its reservations/checks, **not arbitrary same-user edits**.

Stop and hand back a diagnostic report on budget exhaustion, two consecutive same-hypothesis rounds without measurable improvement, or a missing LoongForge capability. Budget reservations are enforced by the CLI; the improvement/capability decisions remain operator-owned rather than an invented automatic metric policy.

## 4. Final Live Audit (`run.py report`)

- Select the greatest numbered attempt once. Newest missing evidence is pending; corrupt evidence is corrupt. Never search backward for an older pass.
- Old unbound receipts are stale. Live eligibility verifies task, plan, saved/current environment identity, effective invocation, code/BASE start and end state, and actual artifact bytes. The same validator governs Rule 2 inputs routing.
- Recheck unchanged-since-prepare BASE, live static contracts, and outstanding reservations. Pending repairs prevent readiness.
- Recovery hooks display qualified `recorded_pass` statuses only; they do not perform heavy live verification or claim readiness.
- A local gate report does not establish independent review, native-client integration, a real-model GPU run, or full benchmark acceptance. Preserve `not_run`, inconclusive, and blocked evidence honestly.
