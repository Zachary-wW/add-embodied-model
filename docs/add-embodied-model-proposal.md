# 具身模型适配 Plugin 整体方案（`add-embodied-model`）

> **仓库**：`https://github.com/Zachary-wW/add-embodied-model`  
> **状态**：通用具身模型适配 plugin v0.1.0 可用基线。本文说明通用 plugin 的产品目标、架构设计、证据合同与后续验收路线；真实模型案例实测按计划延后，不作为本阶段阻塞项。

---

## 1. 目标与交付边界

`add-embodied-model` 面向希望把上游具身 VLA 模型接入 `baidu-baige/LoongForge` 的开发者。开发者提供上游只读参考仓库、目标 LoongForge checkout、相互隔离的双侧 Python 环境与本地资产，plugin 组织**适配、验证与精度对齐**闭环，交付目标代码改动和可审计验证报告。

plugin 面向 **Claude Code、Codex 和 Pi** 三个宿主分发，共用同一套 Skill 和确定性验证脚本。但三个宿主的**安装加载、BASE 文件写保护、会话恢复与真实模型验收**是不同维度的能力，不能合并成一个笼统的“已支持”结论。

一次完整任务交付以下产物：

- **目标代码改动**：全部落在 LoongForge 原生扩展点，不导入、不修改任何上游 BASE 仓库。
- **按 `scope` 生成的实时审计报告（`report.md`）**：保留 `pass`、`fail`、`not_run`、`inconclusive`、`stale`、`pending`、`corrupt` 状态，不掩盖缺项。
- **可复核证据元数据**：双环境快照、有效执行参数、起止代码与 BASE 内容指纹、产物哈希、修复轮次账本以及显式标注的数值策略。
- **未完成时的诊断交接材料**：达到止损条件或缺少资产/GPU 时如实交接，不用旧回执或较低等级冒烟替代验收。

**权威边界**：所有适配步骤、验证门禁和数值标准均来自 plugin 内直接维护的三个权威 Skill（`model-adaptation`、`precision-alignment`、`vla-model-eval-adapter`）。plugin 不新增未沉淀在这些 Skill 中的必选门禁，也不把单一模型的经验误差变成通用默认阈值。

---

## 2. 架构与模块职责

| 层次 | 实现位置 | 核心职责 |
| --- | --- | --- |
| 多宿主分发 | `.claude-plugin/marketplace.json`、`.agents/plugins/marketplace.json`、`package.json`、`plugins/add-embodied-model/.{claude,codex}-plugin/plugin.json` | 统一安装同一版本的 plugin 与 4 个 Skill |
| 宿主保护与恢复 | `hooks/session-start.sh`、`hooks/guard-base-readonly.py`、`pi/index.ts`、`tools/codex_protected.py` | 恢复当前任务摘要；按宿主真实能力阻止误写 BASE |
| 方法论编排 | `skills/add-embodied-model/SKILL.md` + 3 个内置权威 Skill | 组织四阶段闭环，提供适配规则与按症状排错方法 |
| 执行、证据与账本 | `scripts/{run,checks,evidence,attempts,proof_adapters,round_state,task_lookup,check_registration,check_train_loss,proc_runner,env_probe,fingerprint,report,schema}.py` | 双环境子进程隔离、离线比对、实时证据绑定、修复轮次预算与报告审计 |

设计原则：

1. **入口 Skill 管流程，权威 Skill 管方法，确定性脚本管结论**：模型判断不能替代脚本验证结果，也不能静默放宽数值标准。
2. **单一真相源**：
   - `attempts.py` 统一“最大编号 attempt”选择，被 `evidence.py`、`report.py` 和 `hooks/session-start.sh` 共用，杜绝最新尝试缺失/损坏时回退到旧 `pass`。
   - `evidence.py` 统一实时证据校验，被 `report.py` 和 `train_loss -> rules/02` 路由共用。
   - `task_lookup.py` 统一工作区/Git worktree 任务指针解析，被 `schema.py`、Hook 和 Pi 扩展共用。
3. **保持 CLI 克制**：只保留 `prepare`、`check <id>`、`report` 三个核心子命令，不演进成通用工作流引擎。

---

## 3. 仓库布局与 Skill 维护模式

plugin 采用独立 Git 仓库维护与分发，三个权威 Skill 直接随 plugin 维护和发版（不再使用 `sync-skills` 脚本、`skills.lock.json` 或 overlay 补丁机制）：

```text
add-embodied-model/
  .claude-plugin/marketplace.json
  .agents/plugins/marketplace.json
  package.json
  tools/
    codex_protected.py                    # Codex 原生 :workspace 沙箱预检与保护启动器（opt-in）
  plugins/add-embodied-model/
    .claude-plugin/plugin.json
    .codex-plugin/plugin.json
    hooks/
      hooks.json                          # Claude: SessionStart + PreToolUse(Edit|Write)
      codex-hooks.json                    # Codex: SessionStart only（诚实声明）
      session-start.sh
      guard-base-readonly.py
    pi/
      index.ts                            # Pi: before_agent_start + tool_call(edit|write)
    skills/
      add-embodied-model/
        SKILL.md
        references/{loongforge-integration,validate-loop,evidence-contract}.md
        scripts/*.py
      model-adaptation/
      precision-alignment/
      vla-model-eval-adapter/
  tests/                                  # 离线 stdlib unittest（当前 87 项）
  docs/
    add-embodied-model-proposal.md        # 本文：通用 plugin 整体方案
```

---

## 4. 多宿主能力与保护边界

| 宿主 | 安装与触发 | 会话恢复 | BASE 写保护机制 | 当前验证边界 |
| --- | --- | --- | --- | --- |
| **Claude Code** | marketplace 安装，`/add-embodied-model` | `SessionStart` Hook | `PreToolUse` 仅匹配 `Edit\|Write`（含真实路径、符号链接、`..` 穿越） | 清单与 Hook 回归已测；真实客户端安装与会话恢复待实测 |
| **Codex** | marketplace 安装，`$add-embodied-model` | `SessionStart` Hook（`codex-hooks.json` 仅声明此项） | 普通插件安装**不提供**写保护；需 opt-in 使用 `tools/codex_protected.py` 在原生 `:workspace` 权限 profile 下预检并启动 | 原生 `:workspace` 沙箱 fixture 已验证 BASE 只读、目标可写、`/tmp` 绕过与 `--yolo`/`--add-dir` 等覆盖参数拦截；真实插件加载与端到端任务待实测 |
| **Pi** | `pi install`，`/skill:add-embodied-model` | `before_agent_start` 调用 `session-start.sh` | `tool_call` 仅拦截 `edit`/`write` 调用 `guard-base-readonly.py` | 扩展代码与底层脚本已测；活跃客户端端到端实测待执行 |

**零噪音 Hook 约定**：只保留 `SessionStart` 与编辑工具写保护两类能力；不增加 `PostToolUse`、Bash 正则拦截或阻塞 `Stop`。`Edit`/`Write` 护栏不能阻止同权限 Bash 写入，因此每次 `check` 结束与 `report` 都会实时复核全部 `base_paths` 的内容基线。

**Codex 诚实保护原则**：不伪造 `apply_patch` 的 `PreToolUse` Hook。`tools/codex_protected.py` 通过 `os.statvfs` 只读检查真实 BASE（绝不尝试写入 BASE），仅在目标目录和隔离临时 `CODEX_HOME` 做写入探针，拒绝会削弱策略的覆盖参数（如 `--permission-profile`、`--sandbox`、`-c`、`--dangerously*`、`--yolo`、`--add-dir`、`--enable`、`--disable`、`-C` 等），并将整个 Codex 客户端启动在同一个已验证的 `:workspace` 外层沙箱内。若 BASE 位于环境默认可写路径（如 `/tmp`）或宿主沙箱不可用，必须 fail-closed 输出 `BLOCKED`。

---

## 5. 任务合同与工作区隔离

每个任务分配独立的 `run_root`（必须位于全部 `base_paths` 之外）。`prepare` 冻结 `task.json`、`check-plan.json` 与双侧环境快照 `env/{base,target}-env.json`：

| 参数组 | 关键字段与约束 |
| --- | --- |
| 目标与路径 | `model`（规范化为 `model_slug`）、一个或多个只读 `base_paths`、显式选定的 `transplant_path` 与 `landing_dir`（默认 `loongforge/embodied`）；自动检测路径重叠、角色互换和 `run_root`/git-dir 落入 BASE |
| 范围与预算 | `scope` ∈ `{all, train, eval, data}`；默认 `max_rounds=10`；`trust_mode=local` |
| 双环境隔离 | `base_env` 与 `target_env` 必须为不同 `sys.prefix` 的可执行 Python；子进程剥离 `PYTHONPATH`/`PYTHONHOME` 及易变 shell 变量（`PWD`/`OLDPWD`/`SHLVL`/`_`），BASE 子进程设置 `PYTHONDONTWRITEBYTECODE=1` |
| 本地资产 | `tokenizer`、`ckpt`、`datasets`（声明则校验存在性，绑定路径与关键配置文件哈希，不哈希大权重/全量数据） |
| 数值声明 | `numerical_mode`（`deterministic` / `non_deterministic`）、显式 `step_origin`（默认 `1`，不猜测）、5–10 步 `num_steps`、总 loss + 子 loss（`--loss-channel`）+ 梯度（`--grad-channel`）通道、可选 `--loss-tol` |
| 评测声明 | `--eval-benchmark`、`--eval-layer`（`mock` / `random_init_link_smoke` / `checkpoint_smoke` / `task_success`） |

**Git worktree 与 BASE 基线**：

- `task_lookup.py` 解析 `.git` 文件（`gitdir:`）到各自私有 git-dir 存放任务指针，拒绝 git-dir 落入 BASE；无 Git 时按 `transplant_path` 最长前缀查表，避免多 worktree 任务串扰。
- `prepare` 分别记录 BASE 初始 Git 脏文件与完整内容树指纹；报告明确区分“准备前已脏”与“任务期间被修改”。若 BASE 已被修改，禁止通过重新 `prepare` 静默覆盖旧基线。

---

## 6. 四阶段工作流与 LoongForge 接入约定

### Stage 1: Prepare
收集并回显路径、canonical 上游启动脚本、环境、资产、范围、数值与评测声明；校验隔离性与基线后写入冻结配置与恢复指针。

### Stage 2: Adapt
按 `model-adaptation` 的 `Rule 0 -> Rule 3` 接入所选 LoongForge 提交的实际扩展点（以实际代码为准，不假设固定模型数或 benchmark 数）：
- 模型：`loongforge/embodied/model/<slug>/modeling_<slug>.py` 与 `model_configuration_<slug>.py`
- 配置：`loongforge/embodied/train/config_map.py`
- 数据：`loongforge/embodied/data/datasets/<slug>/` **严格平铺（参考 `datasets/xvla/`）**——仅允许 `transforms/` 子目录，禁止 `dataset/`、`schema/`、`utils/` 嵌套或将模型文件散落到 `datasets/` 根目录；接入 `dataset_builder.py` 与 `sampler_builder.py`
- 训练器：`loongforge/embodied/train/trainers/trainer_builder.py`（优先复用现有 trainer）
- 评测（`scope` 含 `eval` 时）：按 `vla-model-eval-adapter` 实现成对的 `factories/` 与 `payload_builders/` 并登记自动导入列表，复用 `action_decoders/`，只提交公开模板 YAML 与脚本（严禁 `_internal` 路径文件）

### Stage 3: Validate & Align（分层门禁 + 最多 10 轮单变量排错）

| 检查 ID | `data` | `train` | `eval` | `all` | 说明 |
| --- | --- | --- | --- | --- | --- |
| `registration` | 必选（dataloader 构建） | 必选（model/dataloader/trainer） | 必选（model/factory/payload_builder） | 必选（合并） | 静态契约扫描 + 范围对应的目标运行构建证据（`build-proof.json`）；无构建命令或仅退出 `0` 判 `inconclusive` |
| `inputs` | 可选诊断 | 可选诊断 | 不替代评测 | 可选诊断 | 双侧离线 `checksums.json` 精确比对；仅**当前有效** `inputs pass` 允许路由到 Rule 2 |
| `train_loss` | 不要求 | 必选 | 不要求 | 必选 | 双侧 5–10 步真实训练脚本输出（TensorBoard 或 `metrics.json`）离线比对 |
| `eval` | 不要求 | 不要求 | 必选 | 必选 | 目标框架原生评测记录 + `eval-proof.json` 与官方配置一致性校验 |

失败后按 `receipt.json -> symptom.suggested_rule` 精准下钻（`rules/01` 输入、`rules/02` 权重/前向、`rules/03` 反向/优化器/LR），所有探针默认关闭。

### Stage 4: Report
`run.py report` 重新校验全部最新回执的实时有效性、BASE 内容基线、静态契约与未决修复预约，生成 `<run_root>/report.md`。`READY FOR PR` 明确标注 `trust_mode: local`，仅代表本地范围证据汇总，不替代独立复核或真实客户端/GPU 验收。

---

## 7. 数值比较、证据绑定、修复预算与评测分级

### 7.1 数值比较（`check_train_loss.py`）
- **确定性严格模式（默认）**：基于 `struct.pack('!f', value)` 比较真实 fp32 位模式，拒绝相邻 ULP、非有限值、布尔值和符号零差异，不使用 epsilon。
- **全量覆盖检查**：对双侧**每一次运行**校验完整 BASE 步数并集、冻结 5–10 步窗口与声明的 total/subloss/grad 通道，不再通过交集掩盖缺步或缺通道；缺少 subloss/grad 通道声明不能获得训练验收通过；额外诊断通道不阻断比对。
- **非确定性模式**：需显式 `--numerical-mode non_deterministic`，且双侧各至少 3 次运行（即使均值一致也不得跳过）；记录各标量区间与波动，移除任意 `3.0 * spread` 自动放行，未声明非零波动判定规则时保留 `inconclusive`。
- **用户覆盖模式（`--loss-tol`）**：明确定义为每个必需标量（含梯度）在双侧重复间的**最大成对绝对差 ≤ `loss_tol`**（非相对误差、非均值近似），并在报告中醒目标注。

### 7.2 实时证据绑定（`evidence.py` + `attempts.py`）
- 每次 check 执行前写入 `invocation.json` 与 `context.json`（`start` 快照），执行后重拍 `end` 快照并计算产物 SHA256 清单写入 `receipt.json`（`binding.version = 1`）。
- 绑定覆盖：`task.json`、`check-plan.json`、保存与实时双环境探测及解释器/`pyvenv.cfg`、有效环境变量哈希、命令源码/配置文件（自动排除 `{artifact_dir}` 内待生成输出路径）、起止目标代码与全部 BASE 内容树指纹、实际产物字节与路径边界（拒绝 `..` 与符号链接逃逸）。
- 执行期间上下文漂移（`start != end`）直接判 `fail`；未绑定旧回执判 `stale`；最新目录缺回执或字段损坏分别判 `pending`/`corrupt`，永不回退旧 `pass`。

### 7.3 修复轮次账本（`round_state.py`）
- 预算按**修复轮次**（默认 10 轮）计费，而非 check 调用次数；基线测量与未改代码的重复诊断不消耗轮次。
- 修改目标源码前必须通过 `check train_loss --reserve-repair --hypothesis "..."` 预约轮次，修改后携带 `--repair-round <n>` 验证。
- `rounds.json` 跨中断与重新 `prepare` 持久保留（且重新 `prepare` 不可调高既有预算），拒绝第 11 轮预约和未预约的基线后源码改动伪装为诊断通过。达到预算、同假设连续 2 轮无改善或发现框架能力缺口时停止并交接。

### 7.4 评测证据分级（`proof_adapters.py`）
- 证据层级严格区分：`mock < random_init_link_smoke < checkpoint_smoke < task_success`，低层级永不能满足高层级目标；`random_init=True` 禁止声明 `checkpoint_smoke`/`task_success`。
- 校验目标框架原生记录（当前已验证 LoongForge `libero_runner.py` / `calvin_runner.py` 记录结构，路径遵循 `task.landing_dir`）及 `eval-proof.json`：要求身份匹配、正向 `new_records`/`elapsed_sec`/`policy_calls`（拒绝缓存与空跑）、官方/有效/checkpoint 三份配置语义清单一致及官方来源产物哈希。
- 任意文本、损坏 JSONL、非对象畸形 JSON 均记录结构化 `fail` 回执；尚无已验证原生记录 adapter 的 benchmark 或缺官方证据时保持 `inconclusive`。

---

## 8. 当前验证与复核状态

### 已完成的修复与验证
1. **缺陷修复集成**：完整落地 `PLG-001` ~ `PLG-008` 及 `registration` 运行时构建缺口修复，拆分模块化脚本并更新 Skill/引用文档与 `tools/codex_protected.py`。
2. **独立只读复核与问题闭环**：首轮独立代码与证据审计确认核心 `PLG-001`..`PLG-008` 抗误报机制成立，并检出 **4 个 P1 + 3 个 P2** 真实问题（易变 shell 环境变量导致 `cd` 后回执 `stale`、`{artifact_dir}` 输出路径触发 `start != end`、非对象畸形 proof JSON 引发 `AttributeError`、Codex `--yolo` 覆盖漏拦、`random_init` 与 `task.ckpt` 冲突、`landing_dir` 硬编码、空 `message`/畸形 `rounds.json` 边界异常）；上述 7 项已全部修复并补充对应回归测试。
3. **离线 CPU 实证结果**：
   - **离线全量单元测试**：`python3 -m unittest discover -s tests -p 'test_*.py'` **87/87 PASS**。
   - **原比较器误判回归**：相邻 fp32 位值（`0x3f000000` vs `0x3f000001`）与多轮漏步场景均由原误通过转为明确 `fail`。
   - **原生 CPU TensorBoard 交叉核对**：CLI 读取原生 `events.out.tfevents.*` 的 15 项 `(step, channel)` 数值与 `precision-alignment/tools/read_tb.py` 输出完全一致，相邻 1 ULP 差异触发 `rules/01` 失败。
   - **Codex 原生沙箱实测**：`tools/codex_protected.py` 在真实 `codex-cli 0.172.0` 的 `:workspace` profile 下验证 BASE 只读（`Read-only file system`）、目标可写、`/tmp` BASE fail-closed 输出 `BLOCKED`，以及 `--yolo`/`--add-dir`/`--permission-profile` 等覆盖参数在启动前被拒绝。

### 尚未执行（按计划延后，保持诚实边界）
- **三宿主真实客户端端到端实测**：Claude Code、Codex、Pi 的独立客户端安装、加载、会话恢复与实操写保护待在目标环境中逐一验证。
- **真实模型案例与 GPU/评测验收**：待选定目标 LoongForge checkout、双侧真实 Python 环境与本地资产后再择期推进。

---

## 9. 后续 Rollout 路线

1. **三宿主隔离客户端验收**
   - 在隔离配置目录中分别实测 Claude Code、Codex（含 `tools/codex_protected.py`）和 Pi 的一键安装、Skill 触发、会话恢复与 BASE 写保护行为。
2. **选定带 Git 来源的 LoongForge 基线与真实双环境摸底**
   - 明确隔离的目标 LoongForge worktree，核实双侧真实 Python 环境、本地资产与 GPU 配额。
3. **单案例真实模型端到端验证（择期执行）**
   - 选定一个真实具身模型案例，依次验证训练 `scope`（`prepare` -> `registration` 运行构建 -> `train_loss` 5–10 步对齐 -> 必要的单变量修复与 `report`）及所选 LoongForge 实际支持的 benchmark 评测层级。
4. **跨任务洁净复跑与版本迭代**
   - 使用全新 `run_root` 与独立 worktree 复跑端到端闭环，确认恢复、修复预算、BASE 基线与报告不依赖历史残留状态，按实测反馈持续迭代。
