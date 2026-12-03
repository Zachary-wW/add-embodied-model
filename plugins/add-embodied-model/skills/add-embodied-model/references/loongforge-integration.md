# LoongForge Integration Reference

Historical wiring reference: mainline `a2ca6a69`. Recheck the selected checkout's registries, build helpers, and supported benchmark set before implementation; this reference is not runtime acceptance.

Use this reference during **Stage 2 (Adapt)** and **Stage 3 (`registration` / `eval`)** to wire new embodied models cleanly into `baidu-baige/LoongForge`.

## 1. Five Real Training Extension Points

All paths below are relative to `loongforge/embodied/`:

1. **Model package & auto-registration (`model/registry.py`)**
   - Directory: `model/<model_slug>/`
   - Modeling file: `model/<model_slug>/modeling_<model_slug>.py` decorated with `@register_model("<model_slug>")` (`model/registry.py` auto-imports `loongforge.embodied.model.<pkg>.modeling_<pkg>`).
   - Config file: `model/<model_slug>/model_configuration_<model_slug>.py` defining the typed `ModelConfig` dataclass with `model_type: str = "<model_slug>"`.
2. **Model & Data Config Schema Map (`train/config_map.py`)**
   - Register `<model_slug>` in `MODEL_SCHEMA` mapping the model key to `ModelSchema("<yaml_file>", <ModelConfigCls>, <DataConfigCls>)`, plus the YAML file under `configs/models/embodied/`.
3. **Dataset Strategy Registry (`data/datasets/dataset_builder.py`)**
   - Default LeRobot-compatible models reuse `"default"` (`build_default_lerobot_dataset`) without adding a new loader.
   - Models with custom schemas or multi-frame geometry expose `build_<model_slug>_dataset` from `data/datasets/<model_slug>/__init__.py` and register a lazy loader in `_DATASET_STRATEGY_LOADERS` selected by `--dataset-strategy <model_slug>`.
4. **Sampler Registry (`data/datasets/sampler_builder.py`)**
   - Models needing custom index ordering or grouping register `@register_sampler_builder("<model_slug>")` (auto-discovered or imported); standard models inherit `default_sampler_builder`.
5. **Trainer Builder (`train/trainers/trainer_builder.py`)**
   - Prefer reusing `"FinetuneTrainer"` in `_TRAINER_CLASSES` (which natively supports `--distributed-strategy {ddp, fsdp, deepspeed}`, `--deepspeed-config`, and `--loss-log-rank`).
   - Add a custom trainer under `train/trainers/custom/<model_slug>.py` and register it in `_TRAINER_CLASSES` only when `FinetuneTrainer` cannot express the training loop.

## 2. Flat `data/datasets/<model_slug>/` Layout Contract (`xvla/` Reference)

`run.py check registration` mechanically enforces this layout:

```text
loongforge/embodied/data/
  dataloader.py                       # Top-level DataLoader assembly
  datasets/
    dataset_builder.py                # _DATASET_STRATEGY_LOADERS (--dataset-strategy)
    sampler_builder.py                # @register_sampler_builder("<model_type>")
    lerobot_dataset.py                # Shared base datasets (plus hdf5_dataset.py, dummy_dataset.py, video_backends.py)
    transforms/                       # Shared transform base / pipeline / registry / collator
    <model_slug>/                     # Model-specific dir (snake_case), FLAT like datasets/xvla/
      __init__.py                     # Exports build_<model_slug>_dataset (if custom strategy)
      <model_slug>_dataset.py         # Optional: flat custom dataset (and flat builder.py / samplers.py if needed)
      transforms/                     # ONLY allowed subdirectory inside <model_slug>/ (no nested subdirs inside)
        __init__.py
        data_configuration_<model_slug>.py
        <model_slug>_transform.py
        <model_slug>_collator.py
```

Hard constraints:
- **Do NOT** create extra subdirectories under `data/datasets/<model_slug>/` (e.g. `dataset/`, `schema/`, `utils/`, `video/`).
- **Do NOT** dump model-specific `.py` files directly into `data/datasets/` root.
- **Do NOT** modify other existing models' datasets or shared base datasets to work around model-specific quirks.

## 3. Dual-Environment Isolation & Zero `base_paths` Coupling

- Never install or downgrade packages inside `target_env` (LoongForge env) to satisfy upstream `BASE` code.
- Never import any package from `base_paths` (e.g. `giga_brain_0`, `giga_datasets`, `giga_models`, `giga_train`) or hardcode `base_paths` strings or `sys.path` hacks inside LoongForge.
- All parity probes (`WPROBE`, `VPROBE2`, `GRAD_PROBE`, `PARITY_DATA_SEED`, `PARITY_FM_SEED`, `lr_step0_unscaled`) MUST default to **OFF** so production training paths remain byte-unchanged.

## 4. Open-Source Eval Integration (`loongforge/embodied/eval/`)

When `scope` includes `eval`:
- Pair `eval/factories/<model_slug>_factory.py` (`@register_factory("<model_slug>")`) with `eval/payload_builders/<model_slug>.py` (`@register_payload_builder("<model_slug>")`) and add both module paths to the hardcoded `_FACTORY_MODULES` (`factories/registry.py`) and `_MODULES` (`payload_builders/registry.py`) auto-import lists.
- Reuse existing `action_decoders/` (`base.py`, `rotation.py`, `ee6d.py`, `ee_quat.py`, `joint.py`) whenever `{action_encoding}_to_{action_space}` is already covered.
- Discover supported benchmarks from the selected checkout's adapters, bridges, orchestrator runners, and public example YAMLs. Do not assume a fixed benchmark list or the existence of historical RoboDojo modules. The plugin's verified native-record adapters are a separate, bounded evidence capability; missing adapters remain inconclusive rather than claiming benchmark support.
- **Open-source rule**: Ship only public template YAMLs (with `/path/to/...` placeholders) and `run_<benchmark>_eval.sh` under `examples/embodied/<model_slug>/eval/`. Never commit `_internal.yaml` or `run_*_eval_internal.sh` files containing private machine paths.
