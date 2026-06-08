# real_device_gui_rl 使用的 verl 0.8.0.dev 定制差异

本文用于说明 `/data4/chenr_safety/overlays/verl-0.8.0.dev` 中的本地定制版 verl，相比原始 verl 0.8.0.dev，为 `real_device_gui_rl` 真机 GUI RL 训练额外支持了哪些能力。

生成/更新日期：2026-06-08

## 1. 仓库状态

- 上游仓库：`https://github.com/volcengine/verl.git`
- fork remote：`git@github.com:zezeze97/verl.git`
- 当前分支：`rdgrl-real-device-gui-20260602`
- 跟踪远端：`zezeze97-fork/rdgrl-real-device-gui-20260602`
- 本地 base commit：`f31c1d98470f57095e840532b07f1865bb1c0b7e`
- 本地 `origin/main` 记录的上游 commit：`accb1a07d22b516a2a4e607a7891b8dea0897b91`

当前 checkout 是一个 shallow repository。这个 overlay 分支基于本地 base commit 保留 `real_device_gui_rl` 所需的本地 verl 修改，并没有自动 rebase 到最新 upstream `origin/main`。

## 2. 总体差异

原始 verl 0.8.0.dev 默认更接近“一条 prompt 生成一条训练样本”的 RLHF/GRPO 形态。

`real_device_gui_rl` 的真机 GUI RL 训练有几个额外要求：

1. 一条真机 trajectory 会包含多个手机操作 step。
2. 每个 step 都需要展开成一条训练 row，让训练 prompt 和 rollout 时的单步 mobile-agent prompt 对齐。
3. 同一个 prompt 的多条 rollout 需要在 GRPO 中按 prompt group 计算 advantage。
4. 展开后的 step rows 数量不固定，需要 padding，但 padding row 不能污染 reward、advantage、metric 或 loss。
5. `DataProto.meta_info` 中的键可能和 batch / non-tensor 字段冲突，需要在进入 TensorDict 前清理。

因此，这个 overlay 主要增加了：

- AgentLoop 多输出支持
- 真机 step-row batch 展开
- step-row GRPO advantage 计算
- step-row reward metric 统计
- trajectory-aware actor loss 聚合
- padding row zero-mask
- DataProto meta-info 冲突防护
- 若干 GPU / TensorDict 兼容性修复

## 3. AgentLoop 多输出支持

原始 verl 的 AgentLoop 更偏向一次调用返回一个 `AgentLoopOutput`。

真机 GUI rollout 中，一条 trajectory 可能执行多个 Android step。为了让训练样本和 rollout prompt 对齐，本地 overlay 支持 AgentLoop 返回：

- 单个 `AgentLoopOutput`
- 或一个 `AgentLoopOutput` 列表

当返回列表时，postprocess 会把同一条 prompt 产生的多个 step rows 展开，并同步扩展 non-tensor metadata，保证每个训练 row 都能追踪回对应的 prompt、trajectory 和 step。

相关文件：

- `verl/experimental/agent_loop/agent_loop.py`
- `verl/trainer/main_ppo_sync.py`
- `verl/trainer/ppo/ray_trainer.py`

## 4. step-row reward 与 GRPO advantage

### 4.1 原始语义

原始 GRPO 更常见的输入是：

```text
同一个 prompt -> rollout.n 条 response -> 每条 response 一个 reward
```

然后在同一个 prompt group 内对 reward 做 mean/std 归一化，得到 advantage。

### 4.2 当前定制语义

`real_device_gui_rl` 当前使用 step-row reward：

```text
同一个 prompt -> rollout.n 条真机 trajectory
每条 trajectory -> 多个 step rows
每个 step row -> 一个 row_reward_score
```

当前 overlay 中，GRPO advantage 使用以下字段：

```text
trajectory_group_uid
row_reward_score
response_mask
```

其中：

- `trajectory_group_uid`：prompt group id，同一个 prompt 的 rollout rows 归为一组。
- `row_reward_score`：当前 step row 的训练 reward。
- `response_mask`：用于过滤 padding row 和无效 response token。

当前未提交工作区改动中，`ray_trainer.py` 已把旧逻辑：

```text
trajectory_id + trajectory_group_uid + trajectory_reward_score
```

改为：

```text
trajectory_group_uid + row_reward_score
```

因此现在不再按 `trajectory_id` 去重，也不再把同一条 trajectory 的 scalar advantage 广播给所有 step rows。每个有效 step row 会直接参与同一个 prompt group 内的 mean/std 统计。

相关文件：

- `verl/trainer/ppo/ray_trainer.py`

核心函数：

- `_compute_step_row_grpo_advantage()`

行为：

1. 用 `response_mask.sum(dim=-1) > 0` 判断有效 row。
2. 忽略 padding row。
3. 对同一个 `trajectory_group_uid` 下所有有效 step rows 的 `row_reward_score` 计算 mean/std。
4. 每个 step row 得到自己的 advantage scalar。
5. advantage scalar 再乘以该 row 的 `response_mask`，广播到有效 response tokens。

## 5. GRPO advantage 审计输出

当前 overlay 支持通过环境变量输出 advantage 审计日志：

```bash
export RDGRL_GRPO_ADV_AUDIT_PATH=/path/to/grpo_advantage_audit.jsonl
```

每次计算 step-row GRPO advantage 时，会追加一行 JSONL，主要字段包括：

- `group_ids`
- `row_scores`
- `valid_rows`
- `group_stats`
- `row_advantages`
- `norm_adv_by_std_in_grpo`

这个审计文件用于确认：

- 同一个 prompt 的 rows 是否被分到同一个 group。
- padding rows 是否被排除。
- `row_reward_score` 是否真实进入 advantage 计算。
- reward 后期是否出现崩溃或异常分布。

相关文件：

- `verl/trainer/ppo/ray_trainer.py`

## 6. metric 统计从 trajectory-level 改为 row-level

原来的 overlay 文档里仍写着 trajectory-level metric：同一条 trajectory 的多个 step rows 会被去重，只统计一条 trajectory score。

当前工作区已经改为 row-level metric：

- metric 读取 `non_tensor_batch["row_reward_score"]`
- 不再按 `trajectory_id` 去重
- 只过滤 `response_mask` 为空的 padding row
- `critic/score/*` 统计的是有效 step rows 的 row reward
- `critic/rewards/*` 也按有效 step rows 统计

相关文件：

- `verl/trainer/ppo/metric_utils.py`

核心变化：

- `_trajectory_level_scores()` 改为 `_row_reward_scores()`
- `_trajectory_level_row_means()` 不再聚合同一 trajectory 的 rows，而是直接返回有效 rows

行为影响：

- TensorBoard / console 里的 score 更接近真实喂给 GRPO 的 step-row reward 分布。
- 同一条 trajectory 中不同 step 的 reward 差异会体现在 metrics 中。
- padding row 的异常分数不会污染 metrics。

## 7. actor loss 聚合

step-expanded 训练中，如果直接对所有 token 求均值，长 trajectory 或 step 数更多的 trajectory 会天然占更大权重。

overlay 增加了 trajectory-aware actor loss 聚合模式：

```yaml
actor_rollout_ref:
  actor:
    loss_agg_mode: trajectory-mean-token-mean
```

语义：

1. 每个 step row 内先对有效 response tokens 求均值。
2. 同一条 trajectory 的多个 step rows 再按 trajectory 内部权重聚合。
3. 最后对 batch 内 trajectory 求均值。

这样可以避免长轨迹在 actor loss 中因为 step 多或 token 多而被过度放大。

相关文件：

- `verl/trainer/ppo/core_algos.py`
- `verl/workers/config/actor.py`
- `verl/workers/utils/losses.py`
- `verl/trainer/ppo/ray_trainer.py`

## 8. padding row zero-mask

真机 GUI rollout 的 step 数不固定，展开后 batch row 数也不固定。但 actor dispatch、mini-batch 或 DP 切分通常要求 batch size 可整除。

overlay 对 multi-output AgentLoop batch 做 padding：

- 通过复制已有 row 补齐 batch row 数。
- padding row 的 `response_mask` 置 0。
- padding row 的 reward、advantage、return、loss mask 都置 0。
- metric 和 advantage 计算通过 `response_mask` 排除 padding row。

这样既满足 verl 的 shape / dispatch 约束，又不会让 padding 数据参与训练。

相关文件：

- `verl/trainer/ppo/ray_trainer.py`
- `verl/trainer/ppo/metric_utils.py`

## 9. DataProto meta-info 冲突防护

在 `real_device_gui_rl` 的 per-row metadata 场景里，`DataProto.meta_info` 中的 key 可能和 tensor batch 或 non-tensor batch 字段重名。

曾经观察到的冲突 key 包括：

- `temperature`
- `uid`

原始 verl 在 `to_tensordict()` 路径中遇到这类冲突会触发 assertion，典型崩溃路径是：

```text
RayTaskError(AssertionError)
-> RayPPOTrainer._compute_old_log_prob
-> batch.to_tensordict()
-> verl.utils.tensordict_utils.get_tensordict()
```

overlay 的处理方式：

- 在进入 TensorDict 前删除和 batch / non-tensor fields 冲突的 `meta_info` key。
- 让 assert message 显示具体冲突 key，方便后续定位。

相关文件：

- `verl/trainer/ppo/ray_trainer.py`
- `verl/utils/tensordict_utils.py`

相关测试：

- `tests/trainer/ppo/test_dataproto_meta_conflicts_on_cpu.py`
- `tests/utils/test_tensordict_utils_on_cpu.py`

## 10. GPU 与 TensorDict 兼容性修复

overlay 还保留了两个真机训练中用到的鲁棒性修复：

1. 当 `CUDA_VISIBLE_DEVICES` 只暴露物理 GPU 子集时，把 Ray physical accelerator ids 映射到本地 CUDA ordinal。
2. 当 PyTorch 对 jagged nested tensor 调用 `unbind()` 失败时，使用逐行选择逻辑处理类似 Qwen-VL mRoPE `position_ids` 的张量。

相关文件：

- `verl/single_controller/base/worker.py`
- `verl/utils/tensordict_utils.py`

## 11. 当前工作区未提交改动清单

当前工作区相对 HEAD 有 4 个文件变更：

```text
M tests/trainer/ppo/test_metric_utils_on_cpu.py
M tests/trainer/ppo/test_trajectory_broadcast_grpo_advantage_on_cpu.py
M verl/trainer/ppo/metric_utils.py
M verl/trainer/ppo/ray_trainer.py
```

这些改动的主题是：

```text
trajectory_reward_score / trajectory-level broadcast
    ->
row_reward_score / step-row GRPO advantage
```

也就是说，这批未提交改动把之前“每条 trajectory 一个 reward，广播到该 trajectory 所有 step rows”的语义，进一步改成了“每个 step row 一个 reward，每个 step row 直接参与 GRPO advantage”。

## 12. 测试覆盖

当前 overlay 相关 CPU 回归测试包括：

```bash
pytest -q \
  tests/single_controller/test_worker_visible_devices_on_cpu.py \
  tests/trainer/ppo/test_dataproto_meta_conflicts_on_cpu.py \
  tests/trainer/ppo/test_metric_utils_on_cpu.py \
  tests/trainer/ppo/test_trajectory_broadcast_grpo_advantage_on_cpu.py \
  tests/trainer/ppo/test_trajectory_mean_token_mean_loss_on_cpu.py \
  tests/trainer/test_agent_loop_postprocess_multi_output.py \
  tests/utils/test_tensordict_utils_on_cpu.py \
  tests/workers/config/test_actor_config_on_cpu.py
```

其中和当前工作区 step-row 改动直接相关的是：

```bash
pytest -q \
  tests/trainer/ppo/test_metric_utils_on_cpu.py \
  tests/trainer/ppo/test_trajectory_broadcast_grpo_advantage_on_cpu.py
```

## 13. 与 real_device_gui_rl 的接口约定

`real_device_gui_rl` 的 AgentLoop 输出需要在 non-tensor batch 中携带：

```text
trajectory_id
trajectory_group_uid
row_reward_score
trajectory_step_index
trajectory_step_count
```

其中：

- `trajectory_id` 仍用于审计和 trajectory-aware loss 聚合。
- `trajectory_group_uid` 用于 GRPO prompt group。
- `row_reward_score` 是当前 step row 真正用于 reward / advantage 的分数。
- `trajectory_step_index` / `trajectory_step_count` 用于审计、可视化和 loss 权重辅助。

注意：当前 advantage 计算不再读取 `trajectory_reward_score`。

## 14. 后续同步 upstream 时的高风险区域

如果要把这个 overlay rebase/cherry-pick 到更新的 upstream verl，需要重点检查：

1. `RayPPOTrainer.fit()` 中 generated batch union、old log prob、ref log prob、entropy metric、actor update 的调用顺序。
2. AgentLoop postprocess API 和 transfer queue / teacher logprob 相关路径。
3. `compute_advantage()` 对 GRPO 分支的字段判断。
4. `compute_data_metrics()` 是否继续正确排除 padding row。
5. `agg_loss()` 和 `ppo_loss()` 的签名及 loss mask 语义。
6. `DataProto.to_tensordict()` 与 TensorDict utility 对 non-tensor metadata 的处理。
7. actor config 对 `loss_agg_mode=trajectory-mean-token-mean` 的校验。

最高风险点是 upstream 代码重新假设“一条 prompt 只对应一条 generated row”。真机 GUI 训练依赖“一条 trajectory 展开成多个 step rows”，所有 shape、metric、advantage 和 loss 聚合都需要用这个 expanded-row 行为重新验证。
