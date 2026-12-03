from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _contained(path: Path, root: Path) -> bool:
    try:
        Path(os.path.realpath(str(path))).relative_to(Path(os.path.realpath(str(root))))
        return True
    except ValueError:
        return False


@dataclass
class ComparisonVerdict:
    status: str  # pass | fail | inconclusive | not_run
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)
    symptom: dict[str, Any] = field(default_factory=dict)


def _is_grad_channel(channel: str) -> bool:
    low = channel.lower()
    return "grad" in low or "gnorm" in low


def _is_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _load_metrics_from_json(path: Path) -> dict[int, dict[str, float]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[int, dict[str, float]] = {}

    if isinstance(raw, dict) and isinstance(raw.get("steps"), dict):
        for k, v in raw["steps"].items():
            if isinstance(v, dict):
                out[int(k)] = {str(ck): float(cv) for ck, cv in v.items() if _is_number(cv)}
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict) or "step" not in item:
                continue
            step = int(item["step"])
            vals = item.get("metrics") if isinstance(item.get("metrics"), dict) else {
                k: v for k, v in item.items() if k != "step"
            }
            out[step] = {str(ck): float(cv) for ck, cv in vals.items() if _is_number(cv)}
    elif isinstance(raw, dict):
        for tag, pairs in raw.items():
            if isinstance(pairs, list):
                for pair in pairs:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2 and _is_number(pair[1]):
                        step, val = int(pair[0]), float(pair[1])
                        out.setdefault(step, {})[str(tag)] = val
    return out


def _load_metrics_from_tfevents(artifact_dir: Path, python_exe: str | None = None) -> dict[int, dict[str, float]]:
    event_files = sorted(
        str(p) for p in artifact_dir.rglob("events.out.tfevents.*")
        if p.is_file() and _contained(p, artifact_dir)
    )
    if not event_files:
        return {}
    py = python_exe or sys.executable
    probe = """
import json, struct, sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def _tensor_scalar(tp):
    if tp.float_val:
        return float(tp.float_val[0]) if len(tp.float_val) == 1 else None
    if tp.double_val:
        return float(tp.double_val[0]) if len(tp.double_val) == 1 else None
    raw = tp.tensor_content
    if raw:
        if tp.dtype == 1 and len(raw) == 4:
            return float(struct.unpack("<f", raw)[0])
        if tp.dtype == 2 and len(raw) == 8:
            return float(struct.unpack("<d", raw)[0])
    return None

out = {}
for ev_path in sys.argv[1:]:
    ea = EventAccumulator(ev_path, size_guidance={"scalars": 0, "tensors": 0})
    ea.Reload()
    tags = ea.Tags()
    for tag in tags.get("scalars", []):
        for ev in ea.Scalars(tag):
            out.setdefault(str(ev.step), {})[tag] = float(ev.value)
    for tag in tags.get("tensors", []):
        for ev in ea.Tensors(tag):
            val = _tensor_scalar(ev.tensor_proto)
            if val is not None:
                out.setdefault(str(ev.step), {})[tag] = val
print(json.dumps({"steps": out}))
""".strip()
    proc = subprocess.run(
        [py, "-c", probe, *event_files],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    data = json.loads(proc.stdout)
    return {
        int(step): {k: float(v) for k, v in vals.items()}
        for step, vals in data.get("steps", {}).items()
    }


def has_metrics_artifact(directory: Path) -> bool:
    if not directory.is_dir() or directory.is_symlink():
        return False
    for jf in directory.glob("*.json"):
        if jf.is_file() and _contained(jf, directory) and jf.stat().st_size > 0:
            return True
    for ev in directory.rglob("events.out.tfevents.*"):
        if ev.is_file() and _contained(ev, directory) and ev.stat().st_size > 0:
            return True
    return False


def load_run_series(artifact_dir: Path, python_exe: str | None = None) -> list[dict[int, dict[str, float]]]:
    """Load one or more runs from an artifact directory (preserving empty runs for count verification)."""
    if not artifact_dir.is_dir() or artifact_dir.is_symlink():
        return []
    run_dirs = sorted(
        (p for p in artifact_dir.iterdir() if p.is_dir() and not p.is_symlink() and p.name.startswith("run_")),
        key=lambda p: p.name,
    )
    if run_dirs:
        return [_load_single_dir(rd, python_exe=python_exe) for rd in run_dirs]

    single = _load_single_dir(artifact_dir, python_exe=python_exe)
    return [single] if single else []


def _load_single_dir(directory: Path, python_exe: str | None = None) -> dict[int, dict[str, float]]:
    if not directory.is_dir() or directory.is_symlink():
        return {}
    preferred = directory / "metrics.json"
    if preferred.is_file() and _contained(preferred, directory):
        return _load_metrics_from_json(preferred)
    json_files = sorted(directory.glob("*.json"))
    for jf in json_files:
        if not _contained(jf, directory):
            continue
        parsed = _load_metrics_from_json(jf)
        if parsed:
            return parsed
    tfevents = [p for p in directory.rglob("events.out.tfevents.*") if p.is_file() and _contained(p, directory)]
    if tfevents:
        return _load_metrics_from_tfevents(directory, python_exe=python_exe)
    return {}


def _classify_symptom(
    first_step: int,
    divergent_channels: list[str],
    inputs_already_passed: bool,
    step_origin: int = 1,
) -> dict[str, Any]:
    lead = f"declared first step {step_origin}"
    if first_step == step_origin:
        all_grad = bool(divergent_channels) and all(_is_grad_channel(ch) for ch in divergent_channels)
        if all_grad:
            rule = "rules/03"
            reason = f"{lead} loss channels matched, but grad_norm diverged -> inspect backward/grad hooks/optimizer config"
        elif inputs_already_passed:
            rule = "rules/02"
            reason = f"current inputs eligibility passed, but {lead} forward/loss diverged -> run WPROBE then VPROBE2 bisect"
        else:
            rule = "rules/01"
            reason = f"{lead} loss diverged and inputs have not been verified bit-exact -> lock dataloader checksums first (Rule 1), then forward (Rule 2)"
    else:
        rule = "rules/03"
        reason = f"{lead} matched, divergence first appeared at step {first_step} -> inspect backward gradients, grad clipping, LR schedule (step-0 LambdaLR quirk), and optimizer update"

    return {
        "first_divergent_step": first_step,
        "divergent_channels": sorted(set(divergent_channels)),
        "suggested_rule": rule,
        "reason": reason,
    }


def _fp32_bits(value: object) -> bytes:
    if not _is_number(value) or not math.isfinite(value):
        raise ValueError("metrics must be finite numeric fp32 scalars, not bool")
    try:
        bits = struct.pack('!f', value)
    except (OverflowError, struct.error) as exc:
        raise ValueError("metric is outside finite fp32 range") from exc
    if not math.isfinite(struct.unpack('!f', bits)[0]):
        raise ValueError("metric is outside finite fp32 range")
    return bits


def compare_train_loss_series(
    base_runs: list[dict[int, dict[str, float]]],
    target_runs: list[dict[int, dict[str, float]]],
    *,
    loss_tol: float | None = None,
    inputs_already_passed: bool = False,
    expected_runs_per_side: int | None = None,
    numerical_mode: str = "deterministic",
    required_steps: list[int] | None = None,
    required_channels: list[str] | None = None,
    step_origin: int = 1,
) -> ComparisonVerdict:
    if numerical_mode not in ("deterministic", "non_deterministic"):
        raise ValueError("numerical_mode must be deterministic or non_deterministic")
    if loss_tol is not None and (not math.isfinite(loss_tol) or loss_tol <= 0):
        raise ValueError("loss_tol must be finite and > 0")
    counts = {"base_runs": len(base_runs), "target_runs": len(target_runs)}
    if not base_runs or not target_runs or any(not r for r in base_runs + target_runs):
        return ComparisonVerdict("fail", "missing parsed fp32 metrics or an empty run", counts)
    if expected_runs_per_side is not None and any(n != expected_runs_per_side for n in counts.values()):
        return ComparisonVerdict("fail", f"expected {expected_runs_per_side} runs on EACH side", counts)

    base_union = set.union(*(set(r) for r in base_runs))
    steps = sorted(base_union | set(required_steps or []))
    channels = {
        step: sorted(set(required_channels) if required_channels is not None else
                     set.union(*(set(r.get(step, {})) for r in base_runs)))
        for step in steps
    }
    omissions = []
    for role, runs in (("base", base_runs), ("target", target_runs)):
        for idx, run in enumerate(runs, 1):
            for step in steps:
                if step not in run:
                    omissions.append({"role": role, "run": idx, "step": step, "missing_step": True})
                else:
                    missing = sorted(set(channels[step]) - set(run[step]))
                    if missing or not channels[step]:
                        omissions.append({"role": role, "run": idx, "step": step, "missing_channels": missing})
    if not steps or omissions:
        return ComparisonVerdict("fail", "missing BASE training step or required channel in one or more runs",
                                 {**counts, "base_step_union": sorted(base_union), "omissions": omissions})

    rows = []
    divergences = []
    unresolved = False
    for step in steps:
        for channel in channels[step]:
            b_values = [r[step][channel] for r in base_runs]
            t_values = [r[step][channel] for r in target_runs]
            try:
                bits = [_fp32_bits(v) for v in b_values + t_values]
            except ValueError as exc:
                return ComparisonVerdict("fail", str(exc), {**counts, "step": step, "channel": channel})
            b_mean, t_mean = sum(b_values) / len(b_values), sum(t_values) / len(t_values)
            abs_diff = abs(t_mean - b_mean)
            rel_diff = abs_diff / abs(b_mean) if b_mean else (0.0 if not abs_diff else None)
            b_range, t_range = [min(b_values), max(b_values)], [min(t_values), max(t_values)]
            if numerical_mode == "non_deterministic" and min(counts.values()) < 3:
                passed, criterion = None, "inconclusive_requires_3_runs_each"
            elif loss_tol is not None:
                max_delta = max(abs(t - b) for t in t_values for b in b_values)
                passed, criterion = max_delta <= loss_tol, "override_max_pairwise_absolute_scalar_delta"
            elif len(set(bits)) == 1:
                passed, criterion = True, "strict_fp32_bits"
            elif numerical_mode == "non_deterministic":
                if b_range[0] == b_range[1] and t_range[0] == t_range[1]:
                    passed, criterion = False, "strict_fp32_bits_zero_spread"
                else:
                    passed, criterion = None, "inconclusive_nonzero_spread_policy_unspecified"
            else:
                passed, criterion = False, "strict_fp32_bits"
            rows.append({"step": step, "channel": channel, "base": b_mean, "target": t_mean,
                         "base_range": b_range, "target_range": t_range,
                         "base_spread": b_range[1] - b_range[0], "target_spread": t_range[1] - t_range[0],
                         "abs_diff": abs_diff, "rel_diff": rel_diff, "pass": passed, "criterion": criterion})
            if passed is False:
                divergences.append((step, channel))
            unresolved |= passed is None
    metrics = {**counts, "numerical_mode": numerical_mode,
               "tolerance_policy": "override" if loss_tol is not None else "strict", "loss_tol": loss_tol,
               "override_meaning": "maximum pairwise absolute delta across repeats for EACH required scalar <= loss_tol",
               "base_step_union": sorted(base_union), "steps_compared": steps, "per_step": rows}
    if divergences:
        step = min(s for s, _ in divergences)
        symptom = _classify_symptom(step, [ch for s, ch in divergences if s == step], inputs_already_passed, step_origin)
        return ComparisonVerdict("fail", f"divergence at step {step} ({symptom['suggested_rule']})", metrics, symptom)
    if unresolved:
        return ComparisonVerdict("inconclusive", "non-deterministic evidence needs >=3 runs EACH and an explicit nonzero-spread decision policy", metrics)
    return ComparisonVerdict("pass", f"all {len(steps)} steps matched under {metrics['tolerance_policy']} policy", metrics)
