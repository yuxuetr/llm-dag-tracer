"""Contrast model config fields with the separate distributed execution settings."""

import json
import socket
import sys
from datetime import timedelta

import pytest
import torch
from test_sharded_headers import DEEPSEEK_FP8, unpack_pair

from llm_dag_tracer.causal_inventory import full_model


def test_pretraining_tp_control_does_not_establish_historical_shards():
  from decoder_fields import parallel_fields
  from test_decoder_fields import paired

  raw, model, graphs = paired(
    {
      "model_type": "llama",
      "architectures": ["LlamaForCausalLM"],
      "hidden_size": 32,
      "intermediate_size": 64,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "vocab_size": 64,
      "num_hidden_layers": 2,
      "pretraining_tp": 2,
    }
  )
  result = parallel_fields(raw, model, graphs)["checks"]["pretraining_tp"]
  assert result["status"] == "unresolved" and result["control"] == 1
  assert result["tp_rules"] > 0 and result["ep_rules"] == 0
  assert parallel_fields({"model_type": "llama"}, model, graphs)["checks"] == {}
  with pytest.raises(ValueError, match="pretraining_tp"):
    parallel_fields(dict(raw, pretraining_tp=True), model, graphs)
  graphs[0].nodes[-1].op = "other"
  with pytest.raises(ValueError, match="graph"):
    parallel_fields(raw, model, graphs)


def test_ep_plan_requires_both_expert_projections(tmp_path):
  from decoder_fields import parallel_plans

  raw = json.loads(unpack_pair(tmp_path, DEEPSEEK_FP8[0])[0])
  model = full_model(raw)
  _, ep = parallel_plans(model, "ep_size")
  assert len(ep) == 3 * 58
  model._ep_plan = {k: v for k, v in model.ep_plan.items() if not k.endswith("down_proj")}
  with pytest.raises(ValueError, match="expert"):
    parallel_plans(model, "ep_size")


def _check_expert_ranks(rank, url, configs):
  import torch.distributed as dist
  from decoder_fields import parallel_plans
  from torch.distributed.device_mesh import DeviceMesh
  from transformers.distributed.expert_parallel import apply_expert_parallelism

  dist.init_process_group(
    "gloo", init_method=url, world_size=2, rank=rank, timeout=timedelta(seconds=90)
  )
  try:
    mesh = DeviceMesh("cpu", [0, 1])
    for raw in configs:
      for size in (1, 2):
        model = full_model(dict(raw, ep_size=size))
        _, plan = parallel_plans(model, "ep_size")
        names = sorted(k for k, v in plan.items() if v == "grouped_gemm")
        # Encode the original projection and expert ID without materializing learned matrices.
        for i, name in enumerate(names):
          parent, _, leaf = name.rpartition(".")
          module = model.get_submodule(parent)
          assert model.get_parameter(name).shape[0] == 256
          ids = torch.arange(i * 256, (i + 1) * 256, dtype=torch.float32).view(256, 1, 1)
          setattr(module, leaf, torch.nn.Parameter(ids, requires_grad=False))
        apply_expert_parallelism(model, mesh, mesh, plan)
        for i, name in enumerate(names):
          local = model.get_parameter(name).to_local().flatten()
          assert model.get_submodule(name.rpartition(".")[0]).num_experts == 128
          first = i * 256 + 128 * rank
          assert local.tolist() == list(range(first, first + 128))
  finally:
    dist.destroy_process_group()


@pytest.mark.skipif(
  not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
  reason="two CPU ranks require Gloo",
)
def test_synthetic_expert_ids_on_two_cpu_ranks(tmp_path, monkeypatch):
  from torch.multiprocessing.spawn import spawn

  # Gloo also needs a TCP listener when rendezvous uses a file.
  with socket.socket() as listener:
    try:
      listener.bind(("127.0.0.1", 0))
    except PermissionError:
      pytest.skip("loopback sockets are disabled")
  if sys.platform in ("darwin", "linux"):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
  configs = [json.loads(unpack_pair(tmp_path, repo)[0]) for repo in DEEPSEEK_FP8]
  spawn(_check_expert_ranks, args=((tmp_path / "ranks").as_uri(), configs), nprocs=2)
