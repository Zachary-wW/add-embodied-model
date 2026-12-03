# 具身模型适配 Plugin 整体方案（`add-embodied-model`）

> **仓库**：`https://github.com/Zachary-wW/add-embodied-model`  
> **目标**：交付一个低噪音、可一键安装的多宿主插件（支持 **Claude Code、Codex、Pi**）。开发者在 `baidu-baige/LoongForge` 仓库触发 `add-embodied-model` 并提供自然语言任务说明，即可在双环境隔离下完成上游具身（VLA）模型移植、分模块验证与精度排错闭环，最终产出可直接提交 LoongForge PR 的干净代码补丁与可审计验证报告。

设计边界说明：
- **适配步骤、验证门禁与数值判据 100% 锚定插件内直接维护的三个权威 Skill**（`model-adaptation`、`precision-alignment`、`vla-model-eval-adapter`），不自行编造额外必选门禁或单一模型的默认经验阈值。
- **多宿主打包形态、2 个零噪音护栏 Hook、`validate` 闭环编排和 `data/` 目录契约**属于本插件提供的工程组织能力。

---

## 1. 架构总览

`add-embodied-model` 由四层组成，坚持“入口 Skill 管流程、权威 Skill 管方法、精简脚本管裁判”的分工：

| 层次 | 包含内容 | 核心职责 |
| --- | --- | --- |
| **1. 多宿主分发清单（Plugin 外壳）** | `.claude-plugin/marketplace.json`、`.agents/plugins/marketplace.json`、`package.json`、`plugins/add-embodied-model/.{claude,codex}-plugin/plugin.json` | 统一打包 4 个 Skill、2 个 Hook 与确定性验证脚本，一键安装到 Claude Code / Codex / Pi |
| **2. 零噪音运行期护栏（2 个 Hook + Pi 扩展）** | `hooks/session-start.py`、`hooks/guard-base-readonly.py`、`pi/index.ts` | 仅做两件高确定性、零干扰的事：会话恢复注入精简任务摘要（支持 `ADD_EMBODIED_MODEL_SESSION_HOOK=off` 静音）；硬拦截编辑工具写入只读 `base_paths`（支持多仓库、符号链接与 `..` 穿越） |
| **3. 专家方法论（1 个入口 Skill + 3 个权威 Skill）** | `skills/add-embodied-model/` + 直接随仓维护的 `model-adaptation`、`precision-alignment`、`vla-model-eval-adapter` | 编排 `Prepare -> Adapt -> Validate & Align (max 10 rounds) -> Report` 四阶段闭环，全部移植、对齐与评测细节严格遵循 3 个权威 Skill |
| **4. 确定性执行与裁判（3 命令薄工具 `scripts/run.py`）** | `scripts/{run,runtime,check_registration,check_train_loss,report}.py`（5 个精简模块） | 固定任务身份与 worktree 隔离指针、双环境子进程隔离执行与自有 PGID 清理、离线 fp32 位级比对、代码指纹过期淘汰与 PR 报告生成 |

---

## 2. 目录结构、多宿主边界与零噪音护栏

### 2.1 插件仓库结构

三个权威 Skill 直接随插件仓库维护与发版（不再使用 `sync-skills` 脚本或 `skills.lock.json` 同步层）：

```text
add-embodied-model/
  .claude-plugin/marketplace.json          # Claude Code 插件市场清单
  .agents/plugins/marketplace.json         # Codex 插件市场清单
  package.json                             # Pi 包清单（指向 skills/ 与 pi/index.ts）
  docs/
    add-embodied-model-proposal.md         # 本文：Plugin 整体方案
  plugins/
    add-embodied-model/
      .claude-plugin/plugin.json           # Claude Code 插件元信息
      .codex-plugin/plugin.json            # Codex 插件元信息
      hooks/
        hooks.json                         # Claude Code: SessionStart + PreToolUse(Edit|Write)
        codex-hooks.json                   # Codex: SessionStart only（诚实声明）
        session-start.py                   # 会话恢复注入精简任务上下文与门禁进度
        guard-base-readonly.py             # 硬拦截编辑工具写入任一只读 base_paths
      pi/
        index.ts                           # Pi 扩展：before_agent_start + tool_call(edit|write)
      skills/
        add-embodied-model/
          SKILL.md                         # 主入口 Skill（四阶段闭环编排）
          references/
            loongforge-integration.md      # LoongForge 5 个扩展点与 xvla 扁平 data/ 规范
            validate-loop.md               # 分层外层门禁、症状路由与 10 轮有界止损
          scripts/
            run.py                         # 3 命令 CLI 入口（prepare / check / report）
            runtime.py                     # 数据模型、worktree 指针、双环境探测、树指纹、PGID 隔离执行
            check_registration.py          # LoongForge 静态契约、xvla 目录、探针开关与禁引 BASE 扫描
            check_train_loss.py            # tfevents/metrics.json 离线 fp32 位级比对与症状路由
            report.py                      # 最新回执审核、指纹过期淘汰与 report.md 生成
        model-adaptation/                  # 权威 Skill（含 rules/ 和 tools/，直接维护）
        precision-alignment/               # 权威 Skill（含 rules/ 和 tools/，直接维护）
        vla-model-eval-adapter/            # 权威 Skill（直接维护）
  tests/
    test_hooks.py                          # 护栏 Hook、路径穿越与 worktree 隔离测试
    test_checks.py                         # registration 契约与 train_loss fp32/症状路由测试
    test_workflow.py                       # prepare -> check -> report 端到端闭环与过期淘汰测试
```

### 2.2 多宿主能力边界与零噪音 Hook 设计

三个宿主的运行期能力存在差异，文档与清单如实声明各自边界，不伪造未支持的 Hook：

| 宿主 | 一键安装与触发 | 会话恢复 | 只读 BASE 写保护 |
| --- | --- | --- | --- |
| **Claude Code** | `/plugin marketplace add` + `/plugin install`，触发 `/add-embodied-model` | `SessionStart` Hook（`session-start.py claude`） | `PreToolUse`（仅匹配 `Edit\|Write`，含符号链接与 `..` 规范化）+ `check`/`report` 全树基线复核 |
| **Codex** | `codex plugin marketplace add` + `codex plugin add`，触发 `$add-embodied-model` | `SessionStart` Hook（`codex-hooks.json` 仅声明此项） | Codex 插件体系暂无原生写拦截 Hook，由每次 `check` 与 `report` 实时复核全部 `base_paths` 内容指纹兜底 |
| **Pi** | `pi install`，触发 `/skill:add-embodied-model` | `before_agent_start` 调用 `session-start.py pi` | `tool_call`（仅拦截 `edit`/`write`）调用 `guard-base-readonly.py` + `check`/`report` 全树基线复核 |

**零噪音约定**：
- 只保留 `SessionStart`（无活跃任务时完全静默，有活跃任务时输出不超过 8 行摘要）与编辑工具写保护两类能力；不增加 `PostToolUse`、`Bash` 正则拦截或阻塞 `Stop`。
- **Git worktree 隔离**：`runtime.py` 解析目标仓库 `.git` 文件（`gitdir:`），将活跃任务指针写入各自私有 git-dir（拒绝落入 BASE），非 Git 目录则按 `transplant_path` 最长前缀匹配，避免多 worktree 并行适配串任务。
- **诚实本地信任声明**：`Edit`/`Write` 护栏不能阻止同权限 `Bash` 写入；因此每次 `check` 结束与 `report` 都会实时比对全部 `base_paths` 的内容树指纹（同时区分“准备前已脏”与“任务期间被改脏”），报告明确标注 `trust_mode: local`。

### 2.3 单次任务证据目录与 3 命令薄工具（`run.py`）

运行证据全部落在全部 `base_paths` 之外的 `<run-root>/`：

```text
<run-root>/
  task.json                        # 任务身份（model/base_paths/transplant_path/landing_dir/scope/双环境/资产/容差/预算/BASE基线）
  check-plan.json                  # 冻结检查计划（门禁必选性、数值模式、step_origin/num_steps、loss/grad通道、eval层级）
  env/
    base-env.json                  # BASE 环境快照（Python/CUDA/torch/jax/transformers/lerobot/flash-attn/deepspeed）
    target-env.json                # LoongForge 环境快照与双侧版本差异清单
  pids.json                        # 本次运行启动的子进程 PID/PGID（结束或超时仅按自有 PGID 精确清理）
  checks/<check-id>/<NNN>/
    receipt.json                   # 回执（代码指纹/BASE洁净/退出码/比对指标/失败症状/修复假设）
    base_run1.stdout.log / stderr.log
    target_run1.stdout.log / stderr.log
    artifacts/{base,target,diff}/  # 双侧原始产物与离线比对结果
  report.md                        # 面向 PR Review 的最终验证报告
```

`run.py` 只暴露 3 个核心子命令：

| 命令 | 核心行为 | 失败条件（非 0 退出） |
| --- | --- | --- |
| `run.py prepare` | 校验多 `base_paths` 与 `transplant_path` 不重叠/不反填、`run_root` 不落入 `base_paths` 或 `transplant_path`（避免自写证据触发代码指纹过期）、输出目录不含逃逸符号链接、git-dir 不落入 BASE；探测双侧 Python 环境确保 `sys.prefix` 隔离；核验本地资产；记录全部 `base_paths` 内容基线（含 Git 忽略文件，禁止用重新 `prepare` 覆盖已被改脏的基线）；初始化 `task.json`、`check-plan.json` 与 worktree 任务指针 | 路径重叠或角色反转、`run_root` 落入 BASE/目标仓库或含逃逸符号链接、双环境未隔离或探针失败、声明资产缺失、BASE 已被改脏 |
| `run.py check <id>` | 执行前先冻结当前代码指纹与计划摘要；在独立子进程分别执行 `base_env` / `target_env` 命令（剥离 `PYTHONPATH`/`PYTHONHOME`，将对应环境的 `bin/` 前置到 `PATH`，BASE 侧设 `PYTHONDONTWRITEBYTECODE=1`，按自有 PGID 清理），拦截执行期间修改 `transplant_path`、校验产物目录与文件未逃逸且非空，离线执行对应裁判逻辑（AST 校验 `@register_model`/`MODEL_SCHEMA`，`tfevents` 同时兼容 `scalars` 与 `tensors` 标量）并写入 `receipt.json` | 命令非 0 或超时、执行期间改动目标代码、声明或必需产物缺失/为空/逃逸、任一 `base_paths` 内容变化、裁判未达标 |
| `run.py report` | 重新计算当前工作区代码指纹与 `check-plan.json` 摘要，复核全部 `base_paths` 洁净状态（含 Git 忽略文件）与静态注册契约，仅校验每个门禁**最大编号**的最新回执（最新缺失判 `pending`、损坏判 `corrupt`，永不回退旧 `pass`；代码改动或重跑 `prepare` 修改验收条件后旧回执均自动判 `stale`），原子写入 `report.md`（拒绝通过符号链接写入） | 任一 `base_paths` 被改脏、静态契约失败、输出路径为符号链接、或任一必选门禁非 `pass` |

---

## 3. 用户如何使用

### 3.1 一键安装与触发

- **Claude Code**：
  ```text
  /plugin marketplace add https://github.com/Zachary-wW/add-embodied-model
  /plugin install add-embodied-model@add-embodied-model
  ```
  在 LoongForge 根目录执行 `/add-embodied-model`。
- **Codex**：
  ```bash
  codex plugin marketplace add https://github.com/Zachary-wW/add-embodied-model
  codex plugin add add-embodied-model@add-embodied-model
  ```
  使用 `$add-embodied-model` 触发。
- **Pi**：
  ```bash
  pi install https://github.com/Zachary-wW/add-embodied-model
  ```
  使用 `/skill:add-embodied-model` 触发。

### 3.2 任务输入示例与参数规则

```text
/add-embodied-model
model = giga-brain0.7
base_paths = /workspace/giga-brain-0, /workspace/giga-datasets, /workspace/giga-models, /workspace/giga-train
transplant_path = /workspace/LoongForge
landing_dir = loongforge/embodied
scope = all
base_env = /opt/conda/envs/gigabrain/bin/python
target_env = /opt/conda/envs/loongforge/bin/python
tokenizer = /data/models/giga-brain0.7/tokenizer
ckpt = /data/models/giga-brain0.7/ckpt
datasets = /data/datasets/gigabrain_sample
```

> 团队默认工程约束已内置到插件与权威 Skill，无需在 prompt 中重复手写：
> - `data/datasets/<model>/` 下按 `loongforge/embodied/data/datasets/xvla/` 结构打平，不新增额外多层子目录。
> - 原模型执行环境必须与 LoongForge 环境隔离，不得污染 LoongForge 依赖版本。

| 类别 | 字段 | 处理规则 |
| --- | --- | --- |
| **必填** | `model` | 规范化为 `snake_case`（如 `giga_brain0_7`），用于目录名、注册表 key 与配置名 |
| **必填** | `base_paths` + 上游官方启动脚本 | 支持单/多上游仓库，全部纳入只读保护；若存在多个候选启动脚本，一次性请用户指定 canonical 脚本 |
| **必填** | `transplant_path` 与 `landing_dir` | 目标 LoongForge checkout（建议独立 Git worktree）与实现根目录（默认 `loongforge/embodied`） |
| **必填** | `scope` | `all`（训练 + 对齐 + 评测）、`train`（训练 + 对齐，跳过评测）、`eval`（仅评测接入）、`data`（仅数据模块） |
| **必填** | `base_env`、`target_env` | 强制双环境隔离（`sys.prefix` 必须不同）；缺 GPU 时仅跑 0-GPU 检查，其余如实标 `not_run` |
| **按需** | `tokenizer`、`ckpt`、`datasets` | 声明则校验存在性；缺 `ckpt` 时不得宣称训练对齐或 `checkpoint_smoke`/`task_success` 评测通过 |
| **可选** | `--loss-tol`、`--max-rounds`、数值与评测声明 | 默认严谨档（fp32 位相等；非确定性双侧 ≥3 次）；可显式 `--loss-tol` 覆盖并在报告醒目标注；默认闭环上限 **10 轮**（`--max-rounds 10`）；支持冻结 `--numerical-mode`、`--step-origin`、`--num-steps`（5–10）、`--loss-channel`、`--grad-channel`、`--eval-benchmark`、`--eval-layer` |

### 3.3 交付给 LoongForge PR 的产物

1. 落在 LoongForge 原生扩展点与 `xvla` 扁平 `data/` 目录结构下的干净代码补丁（零引用 `BASE`，所有探针开关默认关闭，零 `_internal` 评测文件）。
2. `<run-root>/report.md` 验证报告，包含分门禁状态、代码指纹匹配情况、BASE 洁净度复核、双侧环境版本差、所用容差策略以及每步 fp32 loss 与 grad norm 对照表。

---

## 4. 主流程：`Prepare -> Adapt -> Validate & Align -> Report` 四阶段闭环

将“验证裁判”与“精度对齐排错”收口为同一阶段（Stage 3），把 `precision-alignment` 拆成**“外层的一把尺子 + 失败时的三把手术刀”**：先无侵入直接验收端到端结果，通过则零探针收工；未通过再按失败症状精确下钻排错并回环修复。

```text
1. Prepare (多 base_paths 只读护栏 + 双环境隔离快照 + worktree 指针 + 任务冻结)
      │
      ▼
2. Adapt (按 model-adaptation Rule 0~3 完成框架注册/数据/组网/训练器移植)
      │
      ▼
3. Validate & Align (验证与精度对齐闭环，默认最多 10 轮)
   ├── 外层无侵入门禁 (run.py check): registration -> [可选 inputs] -> train_loss [-> eval]
   │     ├── 全部通过 ──────────────────────────────────► 4. Report (指纹与BASE复核 + PR交付)
   │     └── train_loss 未通过 (receipt.json 输出首个发散 step、通道与 suggested_rule)
   │            │
   │            ▼
   └── 内层按症状下钻 (precision-alignment rules/01, 02 或 03)
         定位首个分叉点 -> 单变量修改 TRANSPLANT（探针默认关闭）-> 重跑外层门禁
         (达到 10 轮上限 / 同假设连败 2 轮无改善 / 框架能力缺口 -> 停止并输出诊断报告)
```

### Stage 1: Prepare（初始化与双环境隔离）
运行 `run.py prepare`，校验路径不反填、双环境隔离、资产存在与 BASE 初始内容基线，回显路径映射后冻结 `task.json` 与 `check-plan.json`。

### Stage 2: Adapt（按 `model-adaptation` Rule 0 ~ Rule 3 移植）
1. **Rule 0（框架定锚与 5 处注册）**：判定接入类别（变体 / 新组网复用引擎 / 框架能力缺口即停止），确认 BASE 真实训练引擎（`ddp`/`fsdp`/`deepspeed`），接入 LoongForge 的 5 处扩展点。
2. **Rule 1（数据与采样对齐）**：按第 5.1 节 `xvla` 结构在 `loongforge/embodied/data/datasets/<model>/` 打平落盘；复用 `sampler_order_probe.py`、`real_sampler_idx_dump.py`、`double_shard_check.py` 排除采样错位与双分片陷阱。
3. **Rule 2（组网计算对齐）**：用 `codenorm.py` 与 `diff_live_code.sh` 过滤格式噪音，聚焦 live 数值算子（模块顺序、fp64 RoPE、Norm `eps`、fp32 loss reduction、attention 后端、冻结模块 `.eval()`/`requires_grad=False`、动态 batch shape）。
4. **Rule 3（训练器与分布式引擎对齐）**：确保两侧使用相同分布式策略（原生 `--distributed-strategy {ddp,fsdp,deepspeed}`）、对齐 optimizer/param groups、scheduler 与 step-0 LR 行为（`LambdaLR` 陷阱）、梯度裁剪/累加与 `--loss-log-rank 0`。

### Stage 3: Validate & Align（分层外层门禁 + 按症状内层排错）

#### 3A. 外层无侵入门禁（`run.py check <id>`）

| 门禁 ID | 适用 `scope` | 执行方式 | 通过标准 |
| --- | --- | --- | --- |
| **`registration`** | 全部必选 | 0-GPU 静态契约扫描（AST 校验 `@register_model("<slug>")`、`MODEL_SCHEMA`、`dataset_builder.py`、`xvla` 扁平 `data/`、零 `BASE` 引用、探针默认 OFF、零 `_internal` 评测文件）+ 可选 `--target-cmd` 运行时构建冒烟 | 静态扫描 0 违规；若提供 `--target-cmd`，则需退出 0 且声明产物非空 |
| **`inputs`** | 可选诊断 | 双环境独立执行并产出 `checksums.json` 离线比对 | 双侧非空且全部 key 集合与对应 value 完全一致；仅当前代码指纹下的 `inputs pass` 才允许将 step-1 发散路由至 Rule 2 |
| **`train_loss`** | `all`、`train` 必选 | 双环境分别运行真实启动脚本 5–10 步（覆盖 `step_origin` 与后续更新步），离线读取 `events.out.tfevents.*`（兼容 legacy `scalars` 与 TF2/PyTorch `tensors` 标量）或 `metrics.json` 中的 fp32 总 loss、声明的子 loss 与 grad norm | **默认严谨档**：确定性路径基于 `struct.pack('!f', v)` 严格比较真实 fp32 位模式（拒绝 1-ULP 差异、非有限值与布尔值）；每次运行校验完整 BASE 步数并集与全部必需通道（杜绝交集掩盖缺步/缺通道）。显式 `--numerical-mode non_deterministic` 需双侧各 ≥3 次运行，未声明非零波动放行规则时保持 `inconclusive`。<br>**用户覆盖档（`--loss-tol`）**：每个必需标量（含梯度）在双侧重复间的最大成对绝对差 ≤ `loss_tol`，并在报告中醒目标注 |
| **`eval`** | `all`、`eval` 必选 | 按 `vla-model-eval-adapter` 完成官方推理配置等价门禁、成对注册 `factories/` 与 `payload_builders/`、开源 YAML 与 `run_<benchmark>_eval.sh` 实跑 | 命令退出 0 且 `artifacts/target/` 至少产出 1 个非空评测产物（同时校验全部声明产物非空）；`checkpoint_smoke`/`task_success` 必须声明真实 `--ckpt`，低层级冒烟不替代闭环能力通过 |

#### 3B. 内层精度排错（仅在 `train_loss` 失败时触发）

读取最新 `checks/train_loss/<NNN>/receipt.json -> symptom.suggested_rule`，按症状精准路由：
1. **`rules/01`**（`step_origin` 发散且尚未证明输入 bit-exact）→ 按 `precision-alignment/rules/01-input-alignment.md` 锁定 `dataloader_checksum`（`world_size=1, num_workers=0, SequentialSampler, PARITY_DATA_SEED`）与 `PARITY_FM_SEED`。
2. **`rules/02`**（当前输入已锁齐但 `step_origin` loss 发散）→ 按 `rules/02-forward-loss-alignment.md` 开 `WPROBE=1` + `diff_weight_probe.py`，再开 `VPROBE2=1` 二分定位首个发散算子。
3. **`rules/03`**（`step_origin` loss 对齐但 grad norm 发散，或后续步数发散）→ 按 `rules/03-backward-optimizer-alignment.md` 开 `GRAD_PROBE=1`（核对 `n=` 覆盖数）+ `dump_effective_ds_config.py` + `LambdaLR` step-0 LR 排查。

**单变量修复与止损规则**：每次仅修改一个变量（通过 `--hypothesis` 记录在回执中），探针默认关闭。`run.py` 与 `session-start.py` 负责记录并展示已消耗的 `train_loss` 轮数与 `max_rounds` 预算；由入口 Skill 流程执行有界止损——达到 **10 轮**上限、同假设连修 2 轮无改善、或遇到 LoongForge 框架底座能力缺口时立即停止并输出诊断交接报告，绝不静默放宽阈值。

### Stage 4: Report 与 PR 交付
运行 `run.py report --run-root <run_root>`，实时复核代码指纹、全部 `base_paths` 洁净度与静态契约，输出 `<run-root>/report.md`。

---

## 5. 关键工程约束与三个权威 Skill 同步改造

### 5.1 `data/datasets/<model>/` 扁平目录规范（参考 `datasets/xvla/`）

`check_registration.py` 机械强制以下结构：

```text
loongforge/embodied/data/
  dataloader.py
  datasets/
    dataset_builder.py                # _DATASET_STRATEGY_LOADERS (--dataset-strategy)
    sampler_builder.py                # @register_sampler_builder("<model_type>")
    lerobot_dataset.py                # 公共数据底座（含 hdf5_dataset.py / dummy_dataset.py / video_backends.py）
    transforms/                       # 公共变换底座
    <model_slug>/                     # 模型专属目录，严格参考 datasets/xvla/ 打平
      __init__.py                     # 暴露 build_<model_slug>_dataset（自定义策略时）
      <model_slug>_dataset.py         # 可选：自定义数据结构直接平铺在此（禁止再建 dataset/schema/utils 子目录）
      transforms/                     # 唯一允许的子目录（内部亦禁止再嵌套子目录）
        __init__.py
        data_configuration_<model_slug>.py
        <model_slug>_transform.py
        <model_slug>_collator.py
```

硬约束：禁止在 `<model_slug>/` 下新建除 `transforms/` 之外的子目录；禁止把模型 `.py` 文件散落到 `data/datasets/` 根目录；禁止为迁就单个模型改动其他已有模型的数据集。

### 5.2 双环境隔离与零 `base_paths` 耦合

- 强制 `base_env` 与 `target_env` 使用不同 `sys.prefix` 的独立 Python 环境，严禁在 LoongForge 环境内降级或安装上游依赖。
- 跨环境比对永远在不同子进程中各自落盘到 `artifacts/{base,target}/`，再由离线脚本比对；子进程剥离 `PYTHONPATH`/`PYTHONHOME`，BASE 子进程设置 `PYTHONDONTWRITEBYTECODE=1`，结束/超时仅按自有 PGID 清理（彻底替代宽泛的 `reap_gpus.sh`）。
- `check_registration.py` 扫描目标改动代码，拦截硬编码 `base_paths` 路径字符串和直接 `import` 上游 BASE 包。

### 5.3 三个内置权威 Skill 已同步完成的改造（对齐最新 LoongForge）

1. **`model-adaptation`**：Rule 0 对齐最新 5 处真实扩展点（`model/<slug>/modeling_<slug>.py` + `model_configuration_<slug>.py`、`train/config_map.py`、`data/datasets/dataset_builder.py`、`data/datasets/sampler_builder.py`、`train/trainers/trainer_builder.py`）与多 `base_paths`；Rule 1 写死 `xvla` 扁平目录契约；Rule 3 移除过时的 DeepSpeed 缺口描述，直接复用原生 `--distributed-strategy {ddp,fsdp,deepspeed}` 与 `--loss-log-rank`。
2. **`precision-alignment`**：收口为“外层尺子 + 失败按症状拔出手术刀”；工具调用改为双环境分别落盘后离线比对；移除宽泛的 `tools/reap_gpus.sh`，改为任务自有 PGID 清理。
3. **`vla-model-eval-adapter`**：移除强制生成含私有绝对路径的 `_internal.yaml` / `run_*_eval_internal.sh` 规则（仅保留开源模板 YAML 与 `run_<benchmark>_eval.sh`）；明确成对登记 `factories/registry.py`（`_FACTORY_MODULES`）与 `payload_builders/registry.py`（`_MODULES`）；按目标 checkout 实际支持的 benchmark 与 `action_decoders/` 适配。

---

## 6. 当前验证状态与后续计划

- **离线验证基线**：全部核心能力由 3 个零外部依赖的 Python `unittest` 套件覆盖（`tests/test_hooks.py`、`tests/test_checks.py`、`tests/test_workflow.py`），涵盖 BASE 写保护与 worktree 隔离、静态契约与 fp32 位级比对/症状路由、以及 `prepare -> check -> report` 完整闭环与指纹过期淘汰。
- **后续实测路线**：
  1. 在隔离环境中分别实测 Claude Code、Codex、Pi 三个宿主的一键安装、Skill 触发与会话恢复。
  2. 选定真实具身模型案例（如 `giga-brain0.7`）与隔离 LoongForge worktree，完成双侧真实 GPU 环境的端到端训练精度对齐与闭环评测验收，按实测反馈迭代。
