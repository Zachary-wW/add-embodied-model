from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from check_registration import run_static_registration_check
from runtime import (
    CheckPlan,
    CheckReceipt,
    TaskConfig,
    check_base_paths_clean,
    compute_plan_digest,
    compute_tree_fingerprint,
    count_attempts,
    ensure_contained_path,
    latest_attempt,
    read_json,
    utc_now_iso,
    write_text_atomic,
)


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
    task = TaskConfig.from_dict(read_json(run_root / "task.json"))
    plan = CheckPlan.from_dict(read_json(run_root / "check-plan.json"))
    if Path(task.run_root).resolve() != run_root.resolve():
        raise ValueError("task run_root identity mismatch")

    current_fp = compute_tree_fingerprint(task.transplant_path)
    current_plan_digest = compute_plan_digest(plan)
    base_clean, dirty = check_base_paths_clean(task)
    static = run_static_registration_check(task)

    audits: list[GateAudit] = []
    for spec in plan.checks:
        latest = latest_attempt(run_root, spec.check_id)
        receipt = latest.receipt
        if receipt is None:
            effective = latest.status
            fp_match = None
            msg = f"latest attempt is {latest.status}" if latest.attempt is not None else "not run"
        else:
            fp_match = receipt.transplant_fingerprint == current_fp
            plan_match = (not receipt.plan_digest) or (receipt.plan_digest == current_plan_digest)
            if not receipt.base_clean:
                effective, msg = "fail", f"receipt recorded BASE mutation: {receipt.dirty_base_paths}"
            elif not fp_match:
                effective, msg = "stale", "STALE: target code changed since this check ran"
            elif not plan_match:
                effective, msg = "stale", "STALE: check-plan acceptance criteria changed since this check ran"
            else:
                effective, msg = receipt.status, receipt.message
        audits.append(GateAudit(
            check_id=spec.check_id,
            required=spec.required,
            enabled=spec.enabled,
            attempt=latest.attempt,
            receipt_status=latest.status,
            effective_status=effective,
            fingerprint_match=fp_match,
            message=msg,
            receipt=receipt,
        ))

    ready = base_clean and static.passed and all(a.effective_status == "pass" for a in audits if a.required)
    train_attempts = count_attempts(run_root, "train_loss")

    lines = [
        f"# Embodied Model Adaptation Verification Report: `{task.model}`",
        "",
        f"- **Verdict**: **{'READY FOR PR' if ready else 'NOT READY FOR PR'}**",
        f"- Generated UTC: `{utc_now_iso()}`",
        f"- Trust mode: `trust_mode: {task.trust_mode}` (local workspace verification)",
        f"- Scope: `{task.scope}` | Max alignment rounds: `{task.max_rounds}` (train_loss attempts: `{train_attempts}`)",
        f"- Target: `{task.transplant_path}` (`{current_fp}`)",
        f"- BASE unchanged since prepare: `{'YES' if base_clean else 'NO (DIRTY)'}`",
        f"- Initial Git dirty BASE repos: `{[s.path for s in task.base_repo_snapshots if s.dirty_files]}`",
        f"- Mutated BASE repos: `{dirty}`",
        f"- Live static recheck: `{'PASS' if static.passed else 'FAIL'}`",
    ]
    if static.violations:
        lines.append("- Static violations:")
        lines.extend(f"  - {v}" for v in static.violations)

    lines.extend(["", "## Tolerance Policy", ""])
    train = next((a for a in audits if a.check_id == "train_loss"), None)
    metrics = train.receipt.metrics if train and train.receipt else {}
    tol = metrics.get("loss_tol", plan.loss_tol)
    if tol is not None:
        lines.append(
            f"- **USER OVERRIDE (`--loss-tol {tol}`)**: maximum pairwise absolute delta across repeats "
            f"for EACH required scalar (including grad norm) <= `{tol}`."
        )
    else:
        lines.append(
            "- **STRICT (`precision-alignment` default)**: deterministic fp32 bit equality; "
            "explicit non-deterministic mode requires >=3 runs per side."
        )

    lines.extend([
        "",
        "## Gate Status",
        "",
        "| Gate | Required | Attempt | Receipt | Effective Status | Fingerprint Match | Summary |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for audit in audits:
        attempt = f"{audit.attempt:03d}" if audit.attempt is not None else "-"
        fp_str = "yes" if audit.fingerprint_match is True else ("no" if audit.fingerprint_match is False else "-")
        message = audit.message.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{audit.check_id}` | `{'yes' if audit.required else 'no'}` | `{attempt}` | `{audit.receipt_status}` "
            f"| **{audit.effective_status}** | `{fp_str}` | {message} |"
        )

    lines.extend([
        "",
        "## Dual-Environment Snapshot",
        "",
        f"- BASE Python: `{task.base_env}`",
        f"- Target Python: `{task.target_env}`",
    ])
    target_env_file = run_root / "env" / "target-env.json"
    if target_env_file.is_file():
        try:
            diffs = read_json(target_env_file).get("env_diff", {}).get("package_diffs", {})
            if diffs:
                lines.append("- Package version diffs (BASE vs Target):")
                for pkg, pair in sorted(diffs.items()):
                    lines.append(f"  - `{pkg}`: base=`{pair.get('base')}` vs target=`{pair.get('target')}`")
        except (OSError, ValueError):
            pass

    per_step = metrics.get("per_step", [])
    if per_step:
        lines.extend([
            "",
            "## Per-Step fp32 Loss & Grad Norm Comparison",
            "",
            "| Step | Channel | Base mean | Target mean | Abs delta | Criterion | Result |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ])
        for row in per_step:
            res = "inconclusive" if row["pass"] is None else ("pass" if row["pass"] else "FAIL")
            lines.append(
                f"| {row['step']} | `{row['channel']}` | `{row['base']:.9g}` | `{row['target']:.9g}` "
                f"| `{row['abs_diff']:.3e}` | `{row['criterion']}` | `{res}` |"
            )

    evaluation = plan.get_check("eval")
    if evaluation and evaluation.enabled:
        lines.extend([
            "",
            "## Declared Eval Scope",
            "",
            f"- Benchmark: `{evaluation.eval_benchmark or 'unspecified'}` | Target layer: `{evaluation.eval_layer}`",
        ])

    lines.extend(["", "## Protected Read-Only BASE Paths", ""])
    lines.extend(f"- `{p}`" for p in task.base_paths)

    report_path = run_root / "report.md"
    ensure_contained_path(report_path, run_root, forbidden=task.base_paths)
    write_text_atomic(report_path, "\n".join(lines) + "\n")
    return AuditSummary(ready, current_fp, base_clean, dirty, static.passed, static.violations, audits, report_path)
