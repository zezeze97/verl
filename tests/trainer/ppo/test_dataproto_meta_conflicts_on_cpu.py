import numpy as np
import torch
from types import SimpleNamespace

from verl.protocol import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer


def test_drop_meta_info_conflicts_prefers_per_row_fields():
    batch = DataProto.from_dict(
        tensors={
            "input_ids": torch.ones(2, 4, dtype=torch.long),
            "attention_mask": torch.ones(2, 4, dtype=torch.long),
            "temperature": torch.full((2,), 0.7),
        },
        non_tensors={"uid": np.array(["row-a", "row-b"], dtype=object)},
        meta_info={
            "temperature": 0.7,
            "uid": "global-uid-should-not-win",
            "global_token_num": [4, 4],
        },
    )

    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer._drop_meta_info_conflicts(batch, "unit_test")

    assert "temperature" in batch.batch
    assert "uid" in batch.non_tensor_batch
    assert "temperature" not in batch.meta_info
    assert "uid" not in batch.meta_info
    assert batch.meta_info["global_token_num"] == [4, 4]
    batch.to_tensordict()


def test_multi_output_agent_padding_respects_actor_update_minibatch():
    batch = DataProto.from_dict(
        tensors={
            "input_ids": torch.ones(65, 3, dtype=torch.long),
            "attention_mask": torch.ones(65, 3, dtype=torch.long),
            "response_mask": torch.ones(65, 3, dtype=torch.long),
            "token_level_rewards": torch.ones(65, 3),
            "advantages": torch.ones(65, 3),
            "returns": torch.ones(65, 3),
        },
        non_tensors={
            "uid": np.array([f"uid-{i}" for i in range(65)], dtype=object),
            "trajectory_id": np.array([f"traj-{i // 8}" for i in range(65)], dtype=object),
        },
    )

    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.actor_rollout_wg = object()
    trainer._get_dp_size = lambda *_args, **_kwargs: 4
    trainer.config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            actor=SimpleNamespace(ppo_mini_batch_size=1),
            rollout=SimpleNamespace(n=8, temperature=1.0),
        )
    )

    padded = trainer._pad_multi_output_agent_batch(batch)

    assert len(padded) == 72
    assert padded.meta_info["multi_output_agent_original_len"] == 65
    assert padded.meta_info["multi_output_agent_pad_size"] == 7
    assert torch.all(padded.batch["response_mask"][:65] == 1)
    assert torch.all(padded.batch["response_mask"][65:] == 0)
    assert torch.all(padded.batch["token_level_rewards"][65:] == 0)
    assert torch.all(padded.batch["advantages"][65:] == 0)
    assert torch.all(padded.batch["returns"][65:] == 0)
