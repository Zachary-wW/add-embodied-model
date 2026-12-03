from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from check_registration import run_static_registration_check
from evidence import eligible_receipt
from fingerprint import check_base_paths_clean, compute_transplant_fingerprint
from round_state import pending_repairs
from schema import CheckPlan, CheckReceipt, TaskConfig, read_json, utc_now_iso


@dataclass
class GateAudit:
    check_id: str
    required: bool
    enabled: bool
    attempt: int | None
    receipt_status: str
    effective_status: str
    fingerprint_match: bool | None
    message: str
    receipt: CheckReceipt | None = None


@dataclass
class AuditSummary:
    ready_for_pr: bool
    current_fingerprint: str
    base_clean: bool
    dirty_base_paths: list[str]
    static_recheck_passed: bool
    static_recheck_violations: list[str]
    gates: list[GateAudit]
    report_path: Path


def generate_audit_report(run_root: Path) -> AuditSummary:
    task = TaskConfig.from_dict(read_json(run_root / 'task.json'))
    plan = CheckPlan.from_dict(read_json(run_root / 'check-plan.json'))
    if Path(task.run_root).resolve() != run_root.resolve():
        raise ValueError('task run_root identity mismatch')
    current_fp = compute_transplant_fingerprint(task.transplant_path)
    base_clean, dirty = check_base_paths_clean(task)
    static = run_static_registration_check(task)
    audits = []
    cache = {}
    for spec in plan.checks:
        eligible = eligible_receipt(task, spec.check_id, cache)
        receipt = eligible.receipt
        audits.append(GateAudit(spec.check_id, spec.required, spec.enabled, eligible.latest.attempt,
                                eligible.latest.status, eligible.status,
                                receipt.transplant_fingerprint == current_fp if receipt else None,
                                eligible.message, receipt))
    repairs = pending_repairs(run_root)
    ready = base_clean and static.passed and not repairs and all(a.effective_status == 'pass' for a in audits if a.required)
    lines = [f'# Embodied Model Adaptation Verification Report: `{task.model}`', '',
             f'- **Verdict**: **{"READY FOR PR" if ready else "NOT READY FOR PR"}**',
             f'- Generated UTC: `{utc_now_iso()}`',
             f'- Trust: `trust_mode: {task.trust_mode}`. Local adapter evidence, not cryptographic attestation or independent acceptance.',
             f'- Scope: `{task.scope}`. Max repair rounds: `{task.max_rounds}`. Pending repairs: `{repairs}`.',
             f'- Target: `{task.transplant_path}`. Live code: `{current_fp}`.',
             f'- BASE unchanged since prepare: `{"YES" if base_clean else "NO (DIRTY)"}`.',
             f'- Initial Git dirty BASE repositories: `{[s.path for s in task.base_repo_snapshots if s.dirty_files]}`.',
             f'- Mutated BASE repositories: `{dirty}`.',
             f'- Live static recheck: `{"PASS" if static.passed else "FAIL"}`.',
             '- CLI reservations/checks control the repair ledger. They do not prevent arbitrary same-user source edits.',
             '- Asset binding identifies declared paths and configuration files, not all large weights or dataset bytes.',
             '', '## Tolerance Policy', '']
    train = next((a for a in audits if a.check_id == 'train_loss'), None)
    metrics = train.receipt.metrics if train and train.receipt else {}
    tol = metrics.get('loss_tol', plan.loss_tol)
    if tol is not None:
        lines.append(f'- **Policy**: **USER OVERRIDE (`--loss-tol {tol}`)**. Maximum pairwise absolute delta across repeats for EACH required scalar, including gradients, must be <= {tol}. No relative/mean shortcut.')
    else:
        lines.append('- **Policy**: **STRICT (`precision-alignment` default)**. Deterministic fp32 bit equality. Explicit non-deterministic mode needs >=3 runs EACH. Nonzero-spread band decisions without a declared policy remain inconclusive.')
    lines.extend(['', '## Gate Status', '', '| Gate | Required | Attempt | Receipt | Effective Status | Fingerprint Match | Summary |',
                  '| --- | --- | --- | --- | --- | --- | --- |'])
    for audit in audits:
        attempt = f'{audit.attempt:03d}' if audit.attempt is not None else '-'
        fingerprint = 'yes' if audit.fingerprint_match is True else ('no' if audit.fingerprint_match is False else '-')
        message = audit.message.replace('|', '\\|').replace('\n', ' ')
        lines.append(f'| `{audit.check_id}` | `{"yes" if audit.required else "no"}` | `{attempt}` | `{audit.receipt_status}` | **{audit.effective_status}** | `{fingerprint}` | {message} |')
    lines.extend(['', '## Dual-environment snapshot', '', f'- BASE Python: `{task.base_env}`.', f'- Target Python: `{task.target_env}`.',
                  '- Live report eligibility checks current environment identity as well as saved environment files.',
                  '', '## Per-step fp32 loss and grad norm comparison', '',
                  '| Step | Channel | Base mean | Target mean | BASE range | Target range | Abs delta | Criterion | Result |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- | --- |'])
    for row in metrics.get('per_step', []):
        result = 'inconclusive' if row['pass'] is None else ('pass' if row['pass'] else 'FAIL')
        lines.append(f"| {row['step']} | `{row['channel']}` | `{row['base']:.9g}` | `{row['target']:.9g}` | `{row.get('base_range')}` | `{row.get('target_range')}` | `{row['abs_diff']:.3e}` | `{row['criterion']}` | `{result}` |")
    lines.extend(['', '## Declared eval goal', ''])
    evaluation = plan.get_check('eval')
    if evaluation:
        lines.append(f'- Benchmark: `{evaluation.eval_benchmark}`. Required evidence layer: `{evaluation.eval_layer}`. A mock/link smoke never establishes checkpoint or task-success acceptance.')
    lines.extend(['', '## Protected BASE paths', ''])
    lines.extend(f'- `{path}`' for path in task.base_paths)
    path = run_root / 'report.md'
    path.write_text('\n'.join(lines) + '\n')
    return AuditSummary(ready, current_fp, base_clean, dirty, static.passed, static.violations, audits, path)
