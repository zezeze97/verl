from unittest.mock import patch

import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu


def test_index_select_nested_tensor_falls_back_when_unbind_fails():
    position_ids = torch.nested.as_nested_tensor(
        [
            torch.arange(4 * 37, dtype=torch.long).reshape(4, 37),
            torch.arange(4 * 41, dtype=torch.long).reshape(4, 41),
        ],
        layout=torch.jagged,
    )
    position_ids._ragged_idx = 2
    batch = TensorDict({"position_ids": position_ids}, batch_size=[2])

    with patch.object(torch.Tensor, "unbind", side_effect=RuntimeError("split_with_sizes")):
        selected = tu.index_select_tensor_dict(batch, [1])

    assert selected["position_ids"].is_nested
    assert getattr(selected["position_ids"], "_ragged_idx") == 2
    torch.testing.assert_close(selected["position_ids"].values(), position_ids[1])


def test_index_select_nested_tensor_preserves_2d_jagged_values():
    input_ids = torch.nested.as_nested_tensor(
        [
            torch.tensor([1, 2, 3]),
            torch.tensor([4, 5]),
            torch.tensor([6, 7, 8, 9]),
        ],
        layout=torch.jagged,
    )
    batch = TensorDict({"input_ids": input_ids}, batch_size=[3])

    selected = tu.index_select_tensor_dict(batch, torch.tensor([2, 0]))

    assert selected["input_ids"].is_nested
    torch.testing.assert_close(selected["input_ids"].to_padded_tensor(0)[0, :4], torch.tensor([6, 7, 8, 9]))
    torch.testing.assert_close(selected["input_ids"].to_padded_tensor(0)[1, :3], torch.tensor([1, 2, 3]))
