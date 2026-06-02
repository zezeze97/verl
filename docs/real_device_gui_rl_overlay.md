# real_device_gui_rl overlay for verl 0.8.0.dev

This branch preserves the local verl changes used by the
`real_device_gui_rl` real-device GUI RL experiments.

## Repository state

- Upstream repository: `https://github.com/volcengine/verl.git`
- Local base branch: `main`
- Local base commit: `f31c1d98470f57095e840532b07f1865bb1c0b7e`
- Upstream commit at local `origin/main`: `accb1a07d22b516a2a4e607a7891b8dea0897b91`
- Fork remote: `git@github.com:zezeze97/verl.git`
- Overlay branch: `rdgrl-real-device-gui-20260602`

The local checkout is a shallow repository and the overlay branch is based on
the current local base commit instead of being rebased onto the latest upstream
`origin/main`.

## What this overlay adds

### Multi-output AgentLoop support

Real-device GUI trajectories can emit multiple training rows from a single
prompt, typically one row per environment step. The overlay lets AgentLoop
implementations return either one `AgentLoopOutput` or a list of outputs, then
expands non-tensor metadata so generated rows stay aligned with their source
prompt.

Relevant files:

- `verl/experimental/agent_loop/agent_loop.py`
- `verl/trainer/main_ppo_sync.py`
- `verl/trainer/ppo/ray_trainer.py`

### Trajectory-level GRPO and actor loss

For step-expanded trajectories, reward normalization and actor loss aggregation
must count a full trajectory once instead of counting every step row as an
independent sample. This overlay adds:

- trajectory-score GRPO advantage broadcasting via
  `trajectory_id`, `trajectory_group_uid`, and `trajectory_reward_score`
- `actor.loss_agg_mode=trajectory-mean-token-mean`
- per-row `trajectory_loss_step_weight`
- trajectory-aware metrics for multi-output batches

Relevant files:

- `verl/trainer/ppo/ray_trainer.py`
- `verl/trainer/ppo/core_algos.py`
- `verl/trainer/ppo/metric_utils.py`
- `verl/workers/config/actor.py`
- `verl/workers/utils/losses.py`

### Batch padding and DataProto stability

Step-expanded batches can have variable row counts, while actor dispatch still
needs divisibility by actor DP size and update mini-batch size. The overlay pads
multi-output AgentLoop batches by duplicating rows and zeroing their training
masks/rewards. It also drops `DataProto.meta_info` keys that collide with
per-row tensor or non-tensor fields before `to_tensordict()` conversion.

Relevant files:

- `verl/trainer/ppo/ray_trainer.py`
- `verl/utils/tensordict_utils.py`

### Runtime robustness fixes

The overlay includes two small robustness fixes needed by the real-device
workflow:

- map Ray physical accelerator ids to local CUDA ordinals when
  `CUDA_VISIBLE_DEVICES` contains a physical subset
- select rows from jagged nested tensors when PyTorch `unbind()` fails on
  tensors such as Qwen-VL mRoPE `position_ids`

Relevant files:

- `verl/single_controller/base/worker.py`
- `verl/utils/tensordict_utils.py`

## Expected configuration

For real-device GUI step-expanded training, use trajectory-level actor loss:

```yaml
actor_rollout_ref:
  actor:
    loss_agg_mode: trajectory-mean-token-mean
```

AgentLoop outputs should carry trajectory metadata in `non_tensor_batch`:

- `trajectory_id`: stable id for one full rollout trajectory
- `trajectory_group_uid`: prompt/group id used for GRPO group statistics
- `trajectory_reward_score`: scalar final trajectory reward

Padding rows are automatically given zero `response_mask`, rewards, advantages,
returns, and loss masks, so they should not contribute to metrics or actor loss.

## Validation

CPU regression tests added or extended by this overlay:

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

## Upstream sync notes

When rebasing or cherry-picking onto a newer upstream verl commit, check these
areas carefully:

- `RayPPOTrainer.fit()` and actor update flow around generated batch union,
  old log-prob, ref log-prob, entropy metrics, and actor update
- AgentLoop postprocess APIs and transfer-queue teacher logprob paths
- `agg_loss()` and `ppo_loss()` signatures
- TensorDict utility behavior for non-tensor metadata and jagged nested tensors
- actor config validation for `loss_agg_mode`

The highest-risk conflict is any upstream change that assumes one generated row
per prompt. Real-device GUI training uses one trajectory with multiple step rows,
so shape checks should be validated against that expanded-row behavior.
