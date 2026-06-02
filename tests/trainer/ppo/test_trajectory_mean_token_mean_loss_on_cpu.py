import numpy as np
import torch

from verl.protocol import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss_vanilla
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.utils import tensordict_utils as tu
from verl.workers.config import ActorConfig, OptimizerConfig


def test_trajectory_mean_token_mean_averages_tokens_steps_then_trajectories():
    loss_mat = torch.tensor(
        [
            [1.0, 3.0, 9.0],
            [5.0, 0.0, 0.0],
            [10.0, 14.0, 0.0],
            [99.0, 99.0, 99.0],
        ]
    )
    loss_mask = torch.tensor(
        [
            [1, 1, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 0, 0],
        ],
        dtype=torch.float32,
    )
    step_weight = torch.tensor([0.5, 0.5, 1.0, 0.0])

    loss = agg_loss(
        loss_mat=loss_mat,
        loss_mask=loss_mask,
        loss_agg_mode="trajectory-mean-token-mean",
        trajectory_loss_step_weight=step_weight,
        global_trajectory_count=2,
    )

    # traj_a: mean([mean(1, 3), mean(5)]) = 3.5; traj_b: mean(10, 14) = 12.
    expected = torch.tensor((3.5 + 12.0) / 2.0)
    assert torch.allclose(loss, expected)


def test_trajectory_loss_step_weights_ignore_padding_rows():
    batch = DataProto.from_dict(
        tensors={
            "response_mask": torch.tensor(
                [
                    [1, 1, 0],
                    [1, 0, 0],
                    [1, 1, 0],
                    [0, 0, 0],
                ],
                dtype=torch.long,
            )
        },
        non_tensors={
            "trajectory_id": np.array(["traj_a", "traj_a", "traj_b", "traj_a"], dtype=object),
        },
    )
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)

    global_trajectory_count = trainer._attach_trajectory_loss_step_weights(batch)

    assert global_trajectory_count == 2
    assert torch.allclose(
        batch.batch["trajectory_loss_step_weight"],
        torch.tensor([0.5, 0.5, 1.0, 0.0]),
    )


def test_vanilla_policy_loss_uses_trajectory_mean_token_mean_aggregation():
    loss_mat = torch.tensor(
        [
            [1.0, 3.0, 9.0],
            [5.0, 0.0, 0.0],
            [10.0, 14.0, 0.0],
            [99.0, 99.0, 99.0],
        ]
    )
    response_mask = torch.tensor(
        [
            [1, 1, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 0, 0],
        ],
        dtype=torch.bool,
    )
    config = ActorConfig(
        strategy="fsdp",
        loss_agg_mode="trajectory-mean-token-mean",
        use_dynamic_bsz=True,
        optim=OptimizerConfig(lr=0.1),
        ppo_micro_batch_size_per_gpu=4,
        rollout_n=1,
    )
    config.global_batch_info.update(
        {
            "dp_size": 1,
            "batch_num_tokens": None,
            "global_batch_size": None,
            "loss_scale_factor": None,
            "trajectory_loss_step_weight": torch.tensor([0.5, 0.5, 1.0, 0.0]),
            "global_trajectory_count": 2,
        }
    )

    pg_loss, _metrics = compute_policy_loss_vanilla(
        old_log_prob=torch.zeros_like(loss_mat),
        log_prob=torch.zeros_like(loss_mat),
        advantages=-loss_mat,
        response_mask=response_mask,
        loss_agg_mode="trajectory-mean-token-mean",
        config=config,
    )

    expected = torch.tensor((3.5 + 12.0) / 2.0)
    assert torch.allclose(pg_loss, expected)


def test_trajectory_loss_metadata_survives_worker_chunk_and_minibatch_iteration():
    from tensordict import TensorDict

    td = TensorDict(
        {
            "response_mask": torch.tensor(
                [
                    [1, 1, 0],
                    [1, 0, 0],
                    [1, 1, 0],
                    [0, 0, 0],
                ],
                dtype=torch.long,
            ),
            "trajectory_loss_step_weight": torch.tensor([0.5, 0.5, 1.0, 0.0]),
        },
        batch_size=[4],
    )
    tu.assign_non_tensor(td, global_trajectory_count=2)

    chunks = tu.chunk_tensordict(td, chunks=2)
    assert chunks[0]["trajectory_loss_step_weight"].tolist() == [0.5, 0.5]
    assert chunks[1]["trajectory_loss_step_weight"].tolist() == [1.0, 0.0]
    assert tu.get_non_tensor_data(chunks[0], "global_trajectory_count", None) == 2
    assert tu.get_non_tensor_data(chunks[1], "global_trajectory_count", None) == 2

    mini_batches = list(
        tu.make_iterator(td, mini_batch_size=2, epochs=1, seed=1, dataloader_kwargs={"shuffle": False})
    )

    assert len(mini_batches) == 2
    assert mini_batches[0]["trajectory_loss_step_weight"].tolist() == [0.5, 0.5]
    assert mini_batches[1]["trajectory_loss_step_weight"].tolist() == [1.0, 0.0]
    assert tu.get_non_tensor_data(mini_batches[0], "global_trajectory_count", None) == 2
    assert tu.get_non_tensor_data(mini_batches[1], "global_trajectory_count", None) == 2
