# Evidence and Adapter Contract

The CLI records **local adapter evidence**, not cryptographic attestation, independent review, or real-model acceptance. The three maintained embodied skills remain authoritative. No command here authorizes GPU/simulator runs or publication.

## Task, attempt, and live eligibility

`prepare` writes `task.json`, `check-plan.json`, and separate `env/base-env.json` / `env/target-env.json`. Task/preparation identities are explicit. Re-prepare retains task identity, the original BASE baseline, and repair ledger, but changes preparation identity so earlier receipts are stale.

Each check owns `checks/<gate>/<number>/`:

- `invocation.json`: effective argv, cwd, role/repeat, artifact root, injected environment, timeout, required artifacts, numerical declaration, and optional repair round/hypothesis.
- `context.json`: task/preparation/check/attempt identity and start snapshot.
- `artifacts/{base,target,diff}/`: actual dumped evidence, including offline comparisons.
- `receipt.json`: result plus binding version `1`, start/end snapshots, invocation/context hashes, actual artifact SHA256 hashes, and optional repair round.

The shared validator binds task/plan bytes, saved and current interpreter/package identity, interpreter/config bytes, effective command environment, relevant script/config argv files, target and every BASE code snapshot, and actual artifacts. Environment values are hashed rather than copied as plaintext; this is identity evidence, not a secrets vault. Any inherited effective environment change—including custom seed/config variables—invalidates the affected receipt. `PYTHONPATH`/`PYTHONHOME` are stripped by the isolated subprocess runner before explicit target injection. BASE runs also disable bytecode writes.

Start/end drift fails the check. A live report revalidates these identities and bytes. Old unbound receipts are stale. Greatest numbered directory wins exactly once: a newest missing receipt is pending, malformed evidence is corrupt, and neither permits fallback to an older pass. Rule 2 routing uses the same current inputs eligibility. Recovery displays **recorded** statuses only.

Artifact paths must stay inside their owned artifact root, including after symlink resolution. BASE is never reset, cleaned, or patched. Initial Git dirtiness and mutation since prepare are distinct. Asset binding identifies declared paths and selected configuration files, **not every large weight/dataset byte**. Same-user fabricated adapters/receipts are outside this local trust model.

## Scope-specific target build proof

Static checks alone cannot prove runtime registration. A target build adapter must actually call the selected framework's constructors/build helpers for the requested scope, then emit `artifacts/target/build-proof.json`:

```json
{
  "schema_version": 1,
  "task_id": "<current task id>",
  "check_id": "registration",
  "attempt": 1,
  "model_slug": "<current slug>",
  "scope": "train",
  "components": {
    "model": {"built": true, "type": "<actual constructed type>", "source": "<target-relative source>", "source_hash": "sha256:<actual bytes>"},
    "dataloader": {"built": true, "type": "<actual constructed type>", "source": "<target-relative source>", "source_hash": "sha256:<actual bytes>"},
    "trainer": {"built": true, "type": "<actual constructed type>", "source": "<target-relative source>", "source_hash": "sha256:<actual bytes>"}
  }
}
```

Required components: `data` → dataloader; `train` → model/dataloader/trainer; `eval` → model/factory/payload_builder; `all` → their union. Do not require unrelated runtime components. Identity, actual target source bytes, and scope must match. No command or exit `0` without proof is **inconclusive**, never a runtime pass. CPU fixture constructors test the contract but do not prove real LoongForge/model builds.

The CLI injects `ADD_EMBODIED_MODEL_TASK_ID`, `ADD_EMBODIED_MODEL_CHECK_ID`, `ADD_EMBODIED_MODEL_ATTEMPT`, `ADD_EMBODIED_MODEL_SCOPE`, and `ADD_EMBODIED_MODEL_MODEL_SLUG`. Commands may use `{python}`, `{artifact_dir}`, `{run_idx}`, `{run_root}`, `{transplant_path}`, `{base_path}`, `{model}`, and `{model_slug}` placeholders. Use the injected identity; do not reuse another attempt's proof.

## Selected-framework native eval proof

Freeze `--eval-benchmark` and `--eval-layer` during prepare. Layers are `mock`, `random_init_link_smoke`, `checkpoint_smoke` (default), and `task_success`. Never downgrade a requested layer silently. Random-init cannot claim checkpoint smoke/task success; task-success additionally needs an official protocol and domain-checkpoint proof. No automatic success threshold or episode-count constant is invented.

A target adapter must wrap the **actual selected runner**, count new policy work, retain its native `results.jsonl` and summary, and emit `artifacts/target/eval-proof.json`:

```json
{
  "schema_version": 1,
  "task_id": "<current task id>",
  "check_id": "eval",
  "attempt": 1,
  "model_slug": "<current slug>",
  "benchmark": "libero",
  "native_source_hash": "sha256:<current selected runner bytes>",
  "results_hash": "sha256:<actual results.jsonl bytes>",
  "summary_path": "summary.json",
  "policy_calls": 1,
  "layer": "checkpoint_smoke",
  "random_init": false,
  "configs": {"official": "official.json", "effective": "effective.json", "checkpoint": "checkpoint.json"},
  "official_source": {"url": "https://<official source>", "artifact": "<saved source/config>", "hash": "sha256:<actual saved bytes>"}
}
```

These are **adapter-envelope fields**, not new benchmark/YAML/native-record fields. Counts and hashes must come from execution, not copied examples. For task-success also record `official_protocol_completed: true` and `domain_checkpoint_verified: true` with the adapter's retained official evidence. The local validator does not fetch URLs or independently establish first-party provenance; the operator must supply the authoritative sources required by the eval skill.

Verified record adapters currently cover inspected LoongForge **LIBERO and CALVIN** JSONL shapes. They require matching benchmark/model/checkpoint and distinct episode identity, executed steps/time/inference latency, native runtime/success/failure/server metadata, and no infrastructure error. The native summary must contain the actual positive `new_records` count equal to parsed records and positive elapsed time; policy calls must be positive. Arbitrary text/JSON, empty/broken JSONL, cached/zero-work results, wrong identities, and insufficient layers cannot pass. Other native formats remain inconclusive until their selected-source adapter is verified; this does not remove the skill's requirement to discover and cover supported benchmark demos.

The three saved config views use semantic checklist labels, **not invented model or benchmark config keys**: `state_action_layout`, `normalization`, `relative_action`, `action_horizon`, `execution_horizon`, `episode_horizon`, `control_frequency`, `embodiment_projector`, `image_preprocessing_views`, `prompt`, `sampling_steps`, `dtype`, `episode_init_protocol`. Preserve full values from authoritative checkpoint/official/client readers, including justified not-applicable descriptions; do not fill unknowns with defaults. Missing/null items or absent official evidence are inconclusive. All three views must match. This minimum checklist does not replace the skill's full field-by-field reconciliation or human-intervention gates.

## Worktrees and client protection

Local task pointers resolve worktree `.git` files to distinct private git directories. A git-dir inside BASE is rejected before pointer writes. Registry fallback is scoped by transplant path, never a global latest-task fallback.

Claude declares only `SessionStart` and `PreToolUse` for `Edit|Write`; Pi uses its corresponding extension events. Codex's manifest declares **SessionStart only**, not a native write hook. Hook fixtures do not establish native-client acceptance.

For an opt-in checked-out-repository Codex launch, `<repo>/tools/codex_protected.py --task-json <task.json> --evidence <outside-BASE.json> --probe-only` uses the native named `:workspace` profile with an isolated temporary `CODEX_HOME`. Without `--probe-only`, supply client arguments after `--`; the whole client runs inside the same outer sandbox. The preflight never writes to BASE: it checks native read-only mount status and proves temporary target/private-home writes. Ambient writable BASE roots, unavailable native sandbox/profile/kernel, and permission/config/cwd bypass overrides fail closed. `/tmp` is ambient writable under the verified host profile, so BASE there is **BLOCKED**, not protected. Plain plugin installation does not enable this wrapper. Native fixture filesystem proof is not full Codex installation/recovery/client-launch proof, and no global settings or active-client installation are modified.
