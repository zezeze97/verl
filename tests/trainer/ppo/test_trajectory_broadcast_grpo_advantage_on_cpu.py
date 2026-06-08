import numpy as np
import torch

from verl.protocol import DataProto
from verl.trainer.ppo.core_algos import AdvantageEstimator
from verl.trainer.ppo.ray_trainer import compute_advantage


def _step_row_batch(
    *,
    trajectory_ids: list[str],
    group_ids: list[str],
    row_scores: list[float],
    response_mask: torch.Tensor,
) -> DataProto:
    return DataProto.from_dict(
        tensors={
            "token_level_rewards": torch.zeros_like(response_mask, dtype=torch.float32),
            "response_mask": response_mask,
        },
        non_tensors={
            "trajectory_id": np.array(trajectory_ids, dtype=object),
            "trajectory_group_uid": np.array(group_ids, dtype=object),
            "row_reward_score": np.array(row_scores, dtype=object),
        },
    )


def test_grpo_advantage_counts_each_step_row_in_group_stats():
    response_mask = torch.tensor(
        [
            [1, 1, 0],
            [1, 0, 0],
            [1, 1, 1],
            [1, 1, 0],
        ],
        dtype=torch.long,
    )
    batch = _step_row_batch(
        trajectory_ids=["traj_a", "traj_a", "traj_a", "traj_b"],
        group_ids=["prompt_1"] * 4,
        row_scores=[0.0, 0.0, 1.0, 1.0],
        response_mask=response_mask,
    )

    result = compute_advantage(batch, adv_estimator=AdvantageEstimator.GRPO)

    row_scores = torch.tensor([0.0, 0.0, 1.0, 1.0])
    mean = row_scores.mean()
    std = row_scores.std()
    expected_scalars = (row_scores - mean) / (std + 1e-6)
    expected = expected_scalars.unsqueeze(-1) * response_mask

    assert torch.allclose(result.batch["advantages"], expected)
    assert torch.allclose(result.batch["returns"], expected)


def test_grpo_advantage_does_not_deduplicate_same_trajectory_rows():
    response_mask = torch.ones((5, 2), dtype=torch.long)
    batch = _step_row_batch(
        trajectory_ids=["traj_a", "traj_a", "traj_a", "traj_b", "traj_c"],
        group_ids=["prompt_1"] * 5,
        row_scores=[0.0, 0.0, 0.0, 1.0, 1.0],
        response_mask=response_mask,
    )

    result = compute_advantage(batch, adv_estimator=AdvantageEstimator.GRPO)

    row_scores = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0])
    mean = row_scores.mean()
    std = row_scores.std()
    expected_zero_rows = float((0.0 - mean) / (std + 1e-6))
    expected_one_rows = float((1.0 - mean) / (std + 1e-6))

    assert torch.allclose(result.batch["advantages"][0], torch.full((2,), expected_zero_rows))
    assert torch.allclose(result.batch["advantages"][1], torch.full((2,), expected_zero_rows))
    assert torch.allclose(result.batch["advantages"][2], torch.full((2,), expected_zero_rows))
    assert torch.allclose(result.batch["advantages"][3], torch.full((2,), expected_one_rows))
    assert torch.allclose(result.batch["advantages"][4], torch.full((2,), expected_one_rows))


def test_grpo_advantage_ignores_padding_rows():
    response_mask = torch.tensor(
        [
            [1, 1, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 0, 0],
        ],
        dtype=torch.long,
    )
    batch = _step_row_batch(
        trajectory_ids=["traj_a", "traj_a", "traj_b", "traj_a"],
        group_ids=["prompt_1"] * 4,
        row_scores=[0.0, 0.0, 1.0, 999.0],
        response_mask=response_mask,
    )

    result = compute_advantage(batch, adv_estimator=AdvantageEstimator.GRPO)

    valid_scores = torch.tensor([0.0, 0.0, 1.0])
    mean = valid_scores.mean()
    std = valid_scores.std()
    expected_a = float((0.0 - mean) / (std + 1e-6))
    expected_b = float((1.0 - mean) / (std + 1e-6))
    expected = torch.tensor(
        [
            [expected_a, expected_a, 0.0],
            [expected_a, 0.0, 0.0],
            [expected_b, expected_b, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )

    assert torch.allclose(result.batch["advantages"], expected)
    assert torch.allclose(result.batch["returns"], expected)
