import numpy as np
import torch

from verl.protocol import DataProto
from verl.trainer.ppo.core_algos import AdvantageEstimator
from verl.trainer.ppo.ray_trainer import compute_advantage


def _trajectory_batch(
    *,
    trajectory_ids: list[str],
    group_ids: list[str],
    trajectory_scores: list[float],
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
            "trajectory_reward_score": np.array(trajectory_scores, dtype=object),
        },
    )


def test_trajectory_grpo_advantage_broadcasts_one_scalar_to_all_step_rows():
    response_mask = torch.tensor(
        [
            [1, 1, 0],
            [1, 0, 0],
            [1, 1, 1],
            [1, 1, 0],
        ],
        dtype=torch.long,
    )
    batch = _trajectory_batch(
        trajectory_ids=["traj_a", "traj_a", "traj_a", "traj_b"],
        group_ids=["prompt_1"] * 4,
        trajectory_scores=[0.0, 0.0, 0.0, 1.0],
        response_mask=response_mask,
    )

    result = compute_advantage(batch, adv_estimator=AdvantageEstimator.GRPO)

    unique_scores = torch.tensor([0.0, 1.0])
    mean = unique_scores.mean()
    std = unique_scores.std()
    expected_a = (unique_scores[0] - mean) / (std + 1e-6)
    expected_b = (unique_scores[1] - mean) / (std + 1e-6)
    expected = torch.stack(
        [
            torch.full((3,), float(expected_a)) * response_mask[0],
            torch.full((3,), float(expected_a)) * response_mask[1],
            torch.full((3,), float(expected_a)) * response_mask[2],
            torch.full((3,), float(expected_b)) * response_mask[3],
        ]
    )

    assert torch.allclose(result.batch["advantages"], expected)
    assert torch.allclose(result.batch["returns"], expected)


def test_trajectory_grpo_group_stats_count_each_trajectory_once():
    response_mask = torch.ones((5, 2), dtype=torch.long)
    batch = _trajectory_batch(
        trajectory_ids=["traj_a", "traj_a", "traj_a", "traj_b", "traj_c"],
        group_ids=["prompt_1"] * 5,
        trajectory_scores=[0.0, 0.0, 0.0, 1.0, 1.0],
        response_mask=response_mask,
    )

    result = compute_advantage(batch, adv_estimator=AdvantageEstimator.GRPO)

    unique_scores = torch.tensor([0.0, 1.0, 1.0])
    mean = unique_scores.mean()
    std = unique_scores.std()
    expected_a = (0.0 - mean) / (std + 1e-6)
    expected_b_or_c = (1.0 - mean) / (std + 1e-6)

    assert torch.allclose(result.batch["advantages"][0], torch.full((2,), float(expected_a)))
    assert torch.allclose(result.batch["advantages"][1], torch.full((2,), float(expected_a)))
    assert torch.allclose(result.batch["advantages"][2], torch.full((2,), float(expected_a)))
    assert torch.allclose(result.batch["advantages"][3], torch.full((2,), float(expected_b_or_c)))
    assert torch.allclose(result.batch["advantages"][4], torch.full((2,), float(expected_b_or_c)))


def test_trajectory_grpo_padding_duplicate_rows_have_zero_advantage_and_returns():
    response_mask = torch.tensor(
        [
            [1, 1, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 0, 0],
        ],
        dtype=torch.long,
    )
    batch = _trajectory_batch(
        trajectory_ids=["traj_a", "traj_a", "traj_b", "traj_a"],
        group_ids=["prompt_1"] * 4,
        trajectory_scores=[0.0, 0.0, 1.0, 0.0],
        response_mask=response_mask,
    )

    result = compute_advantage(batch, adv_estimator=AdvantageEstimator.GRPO)

    unique_scores = torch.tensor([0.0, 1.0])
    mean = unique_scores.mean()
    std = unique_scores.std()
    expected_a = float((unique_scores[0] - mean) / (std + 1e-6))
    expected_b = float((unique_scores[1] - mean) / (std + 1e-6))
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
    assert torch.all(result.batch["advantages"][-1] == 0)
    assert torch.all(result.batch["returns"][-1] == 0)
