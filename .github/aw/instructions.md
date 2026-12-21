---
description: AKLR 对 gh-aw workflow 设计、编写、校验和排查的仓库覆盖规则。
---

# 仓库规则（AKLR）

用于本仓库 gh-aw workflow 的设计、编写、评审、诊断、调试和升级，与上游指导冲突时以本文件为准。
Shepherd 是 AKLR 的自动化编排系统，覆盖 Kernel 优化、Inference E2E 优化、双周 Release、Stack 升级和 Kernel 淘汰。
本文件没写到的取舍，以设计说明书 v0.4（Confluence《AKLR自动化设计》）为准。

## 设计原则

- 复用顺序：gh-aw → Actions → AKLR 已有工具 → 开源项目 → 自己写。设计组件前，先从“原生机制”里找到覆盖它的机制，
  查官方文档确认语义；只有不够用时才自己写，并写明原因。不写调度器、状态机、状态或证据存储，也不写 Worker 基类。
- Orchestrator 对整个请求负责：目标、分组、何时验收、何时停止。Worker 在委派范围内自己决定方法和何时停，
  返回结果、证据和停止原因。固定流程由 Actions 直接调 Worker；只有改计划或全局取舍时才唤醒 Orchestrator。
- 规则能判定的事（权限、预检、验收门槛、独立复测），在 agent 运行前用确定性代码处理，能判定就跳过 agent。
- 先存计划再派发，先存事实再通知。每项事实只有一个权威记录：决定看编排者的提交记录，进度看 Worker 的阶段结果，
  正确性和性能看独立验证，交付看实际的 PR 或 Release，运行状态看 Actions。
- 只派发预先声明的 workflow，并限制次数。请求标识和委派标识跨 Run 原样传递。
  重复通知不新增委派，故障重试只增加执行尝试，新的探索另建委派。
- 冲突写入共用一个并发组；写之前重新核对版本、证据、授权和已有交付。
- agent 只读，写操作只走 safe-outputs。候选代码碰不到基线，也拿不到任何凭据；做不到隔离就拒绝执行。
  发布用独立 Job，并经 Environment 审批。网络只放行需要的域名。
- 每个 Issue/PR 只保留一条 Dashboard 评论，每次重绘它；没有原帖时写运行摘要。普通刷新不调用模型。

## 原生机制（v1.4.8；标 * 的是实验性的，用前先问 owner）

- 受理：`on.` 下的 `issues`、`slash_command`、`label_command`（触发后自动摘掉标签）、`workflow_dispatch`、
  `schedule`、`workflow_run`、`repository_dispatch`。
- 准入与去重：`on.` 下的 `roles`、`skip-roles`、`bots`、`skip-bots`、`cooldown`、`skip-if-match`、`skip-if-no-match`、
  `skip-if-check-failing`、`stop-after`、`manual-approval`、`admission`；以及 `user-rate-limit`、`safe-outputs.authorization`。
- agent 运行前：`on.steps` 加 `on.restore-memory`、`pre-agent-steps`、`jobs`、`if`、`skip-if-decision`*。
- 委派：`safe-outputs.` 下的 `call-workflow`（同一 Run 内）、`dispatch-workflow`（`workflows`、`max`）、
  `dispatch-repository`、`request-continuation`；以及 `tools.work-queue`、`tracker-id`。
- 状态：`tools.` 下的 `ledger`（只信已提交的记录）、`repo-memory`、`cache-memory`、`comment-memory`；
  `safe-outputs.` 下的 `upload-artifact`、`data`（用 schema 约束）、`create-check-run`。
- 反馈：`on.status-comment`、`on.reaction`、`add-comment`、`update-issue`、`report-incomplete`、
  `report-failure-as-issue`、`missing-tool`、`missing-data`、`noop`。
- 交付：`create-pull-request`、`push-to-pull-request-branch`、`update-release`、`concurrency`、
  `safe-outputs.concurrency-group`、`environment`、`threat-detection`（不要关）。
- 治理：`imports`、`permissions`、`network`、`sandbox`、`strict`、`github-app`、`max-ai-credits`、
  `max-daily-ai-credits`、`max-turns`、`max-tool-calls`、`timeout-minutes`。
- Actions：Matrix（`fail-fast: false`）、`run_attempt`、Artifacts、Checks、Environment、分支保护。
- 运维：MCP 的 `logs`、`audit`、`audit-diff`、`health`、`checks`；MonitorOps；TrialOps*、CorrectionOps*、`steer`*。

## 选择模式

按 v0.4 附录 A：先定触发，再组合执行模式和跟踪模式，并在 workflow 说明里写明理由和什么条件下改用别的。
派发顺序只在一处决定；组合模式不能扩大权限。

## 契约

- Request：目标范围、约束、验收条件、优化模式（持续探索型或目标达成型）。
- Assignment（只用于独立委派）：Worker、基线、授权范围、局部停止条件；GPU 任务另带节点、硬件、镜像和 ranks。
- Result：关联到执行尝试和进度版本；逐目标给出指标、证据、停止原因和恢复点；执行成功和业务达标分开记录。
- 证据：注明对象、版本、条件、来源 Run/attempt 和位置。条件不同的测量不比较；加速比 = 基线耗时 ÷ 候选耗时（同一输入点）。
- 用平台已有字段承载这些内容，不另建格式；加新的模型前，先复用仓库里已有的类型。

## 工具索引（新增工具在这里登记：场景、入口、输入输出、权限）

- `shared/agent-base.md`：所有 agent workflow 都 import 它；engine 和凭据固定，不要换 engine，不要加 PAT 或 secret。
- GPU：GPU Job 直接写 `runs-on: aklr-gpu-mi355x` 加 `container.image`（stack.json 里按 digest 钉住的 SGLang/vLLM 镜像），不要再包通用 workflow。aklr-safe-controller 给每个 Job 一台一次性的 8 卡 SaFE 节点，Job 结束即回收，单个 Job 不超过 4 小时；节点上没有 Docker，跑不了 gh-aw agent。controller 只接纳它放行的 workflow，新加 workflow 先问 owner。shepherd 用 `dispatch-workflow` 派发 `kernel-campaign`，一个 run 是一个 target 的一次 campaign；`book-gpu-verify` 的 gpu Job 也跑在这个 runner 上。
- `python -m aklr validate`：独立复测 Kernel。KernelForge forge-loop：Kernel Agent（`aklr:forge-loop-campaign`）。
- `ProgressReporter`/`ProgressPublisher` 和领域模型：还没实现，动手前先问 owner。

## 编译与校验

- 源文件放在 `harness/automations/shepherd/workflows/`（共享的放 `shared/`）；`.github/workflows/` 只放 `*.lock.yml`。
- 改完运行一次 `harness/automations/shepherd/compile_workflows.sh`。不要直接运行 `gh aw compile`，不要用 `--watch`，
  不要手改 lock 文件。gh-aw 钉在 v1.4.8，升级先问 owner。新增 workflow 时，把它加进 pre-commit `gh-aw-compile` 的 `files`。
- 校验：`compile_workflows.sh --check`、`pre-commit run`（不要加忽略）；改了 Python 再跑 `python -m pytest harness/tests/shepherd`。
- 接入新场景时，测试正常交付、重复触发、证据失效、写入后中断，并核对并发组。
- 排查按上游 `debug-agentic-workflow.md` 做：先看 `logs` 和 `audit`。它们都不授权真实运行。

## 停下来问 owner

- push、开 PR，或触发真实运行（`gh aw run`、dispatch、打标签、`gh aw trial`）。
- 改 secret、仓库变量、runner、GPU 层或目录布局，升级 gh-aw，或要新写一个原生机制覆盖不了的组件。
- 改 `aklr/core/runtime/`（见 `AGENTS.md`）。
