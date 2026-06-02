from types import SimpleNamespace

import pytest
import torch

import verl.trainer.main_ppo_sync as main_ppo_sync
from verl.experimental.agent_loop import agent_loop as agent_loop_module
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput


def _output(prompt_id: int, response_id: int, reward_score: float | None = None) -> AgentLoopOutput:
    return AgentLoopOutput(
        prompt_ids=[prompt_id],
        response_ids=[response_id],
        response_mask=[1],
        reward_score=reward_score,
        metrics=AgentLoopMetrics(),
        extra_fields={"reward_extra_info": {"final_status": "success"}} if reward_score is not None else {},
    )


@pytest.mark.asyncio
async def test_agent_loop_postprocess_accepts_multi_step_outputs(monkeypatch):
    worker_cls = main_ppo_sync.AgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = worker_cls.__new__(worker_cls)
    teacher_calls = []
    queued = {}

    def compute_multi_modal_inputs(_output, _input_ids):
        return {}

    def compute_position_ids(input_ids, _attention_mask, _multi_modal_inputs):
        return torch.arange(input_ids.shape[-1], dtype=torch.int64).unsqueeze(0)

    async def compute_score(output, **_kwargs):
        output.reward_score = 0.75
        output.extra_fields["reward_extra_info"] = {"final_status": "success", "reward": 0.75}

    async def compute_teacher_logprobs(output, *, prompt_ids, response_ids, validate, sample_kwargs):
        teacher_calls.append((output, list(prompt_ids), list(response_ids), validate, sample_kwargs["uid"]))

    async def async_kv_batch_put(**kwargs):
        queued.update(kwargs)

    worker._compute_multi_modal_inputs = compute_multi_modal_inputs
    worker._compute_position_ids = compute_position_ids
    worker._compute_score = compute_score
    worker._compute_teacher_logprobs = compute_teacher_logprobs
    monkeypatch.setattr(main_ppo_sync, "list_of_dict_to_tensordict", lambda fields: fields)
    monkeypatch.setattr(main_ppo_sync.tq, "async_kv_batch_put", async_kv_batch_put)

    outputs = [_output(11, 21), _output(12, 22, reward_score=0.25)]
    await worker_cls._agent_loop_postprocess(
        worker,
        outputs,
        False,
        uid="prompt_a",
        session_id=3,
        global_steps=7,
    )

    assert [call[1:3] for call in teacher_calls] == [([11], [21]), ([12], [22])]
    assert all(output.reward_score == 0.75 for output in outputs)
    assert outputs[0].extra_fields["reward_extra_info"] == {"final_status": "success", "reward": 0.75}
    assert queued["keys"] == ["prompt_a_3_0", "prompt_a_3_1"]
    assert queued["partition_id"] == "train"


@pytest.mark.asyncio
async def test_agent_loop_worker_passes_validate_to_agent_loop(monkeypatch):
    worker = agent_loop_module.AgentLoopWorker.__new__(agent_loop_module.AgentLoopWorker)
    worker.config = SimpleNamespace(data={})
    worker.llm_client = object()
    worker.tokenizer = object()
    worker.processor = None
    worker.dataset_cls = None
    worker.function_tools = []
    observed = {}

    class FakeAgentLoop:
        async def run(self, sampling_params, **kwargs):
            observed["sampling_params"] = sampling_params
            observed["kwargs"] = kwargs
            return _output(11, 21, reward_score=0.5)

    async def postprocess(output, validate, **kwargs):
        observed["postprocess_validate"] = validate
        observed["postprocess_kwargs"] = kwargs
        return output

    monkeypatch.setitem(agent_loop_module._agent_loop_registry, "fake_validate_agent", {"_target_": "fake"})
    monkeypatch.setattr(agent_loop_module.hydra.utils, "instantiate", lambda **_kwargs: FakeAgentLoop())
    worker._agent_loop_postprocess = postprocess

    await agent_loop_module.AgentLoopWorker._run_agent_loop(
        worker,
        {"temperature": 0.0},
        {"step": 12, "sample_index": 0, "rollout_n": 0, "validate": True},
        agent_name="fake_validate_agent",
        trace=False,
        extra_info={},
    )

    assert observed["kwargs"]["global_steps"] == 12
    assert observed["kwargs"]["validate"] is True
    assert observed["kwargs"]["trajectory_info"]["validate"] is True
    assert observed["postprocess_validate"] is True
    assert "validate" not in observed["postprocess_kwargs"]
