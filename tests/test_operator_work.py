"""Compare explicit ATen work with hand counts on small, real exports."""

import pytest
import torch

from llm_dag_tracer import GraphIR, trace_nn_module, verify


@pytest.fixture(scope="module")
def reductions():
  class Reductions(torch.nn.Module):
    def forward(self, x, mask):
      return (
        x.sum((0, -1), keepdim=True),
        x.mean(1, dtype=torch.float64),
        x.sum(),
        x.mean(),
        x.cumsum(-2),
        mask.sum(-1),
        mask.cumsum(0),
        mask.sum(1, dtype=torch.float32),
        x + 2,
        x * x,
      )

  with torch.device("meta"):
    args = (torch.empty(2, 3, 4), torch.empty(2, 3, dtype=torch.bool))
    return trace_nn_module(Reductions(), args, model_id="reductions")


def test_operator_work_reductions(reductions):
  before = reductions.model_dump_json()
  work = verify.operator_work(reductions)
  assert reductions.model_dump_json() == before
  expected = [3 * 7, 8 * 3, 23, 24, 8 * 2, 0, 0, 2 * 2, 24, 24]
  assert [r["traced_flops"] for r in work["rows"]] == expected
  assert work["counts"] == {"counted": 8, "non_floating": 2, "unknown": 0, "already_counted": 0}
  assert work["traced_subtotal"] == work["expanded_subtotal"] == sum(expected)
  legacy = verify.elementwise_flops(reductions)
  assert legacy["expanded_subtotal"] == 48
  assert legacy["rows"] == work["rows"][-2:]


def test_reduction_width_one_empty_inputs_and_repeats(reductions):
  graph = reductions.model_copy(deep=True)
  node = next(n for n in graph.nodes if n.op == "aten.sum.dim_IntList")
  graph.nodes = [node]
  node.repeat_count = 5
  assert verify.operator_work(graph)["expanded_subtotal"] == 105
  node.inputs[0].shape = [1, 3, 1]
  assert verify.operator_work(graph)["rows"][0]["traced_flops"] == 0
  node.inputs[0].shape = [0, 3, 1]
  assert verify.operator_work(graph)["rows"][0]["status"] == "unknown"
  node.inputs[0].shape = [2, 0, 4]
  node.outputs[0].shape = [1, 0, 1]
  assert verify.operator_work(graph)["rows"][0]["traced_flops"] == 0
  node.flops = 12
  assert verify.operator_work(graph)["counts"]["already_counted"] == 1


def assert_unknown(graph, candidates):
  raw = graph.model_dump()
  for candidate in candidates:
    report = verify.operator_work(GraphIR.model_validate(dict(raw, nodes=[candidate])))
    (row,) = report["rows"]
    assert row["status"] == "unknown" and row["reason"], candidate
    assert row["traced_flops"] is None and row["expanded_flops"] is None
    assert report["traced_subtotal"] == report["expanded_subtotal"] == 0
    assert not report.get("traced_other") and not report.get("expanded_other")


def test_reductions_require_consistent_axes_and_evidence(reductions):
  node = next(n.model_dump() for n in reductions.nodes if n.op == "aten.sum.dim_IntList")
  (x,), (y,) = node["inputs"], node["outputs"]
  candidates = [
    {k: v for k, v in node.items() if k != "attrs"},
    {k: v for k, v in node.items() if k != "flops"},
    dict(node, repeat_count=0),
    dict(node, inputs=[x, x]),
    dict(node, inputs=[dict(x, shape=[2, 3, -1])]),
    dict(node, outputs=[dict(y, shape=[3])]),
    dict(node, outputs=[dict(y, dtype="float16")]),
  ]
  for axes in ("...", "[]", "0", "[true]", "[0, 2.0]", "[0, 3]", "[0, 2, -1]", "[1]"):
    candidates.append(dict(node, attrs=dict(node["attrs"], arg_1=axes)))
  for extra in ({"arg_2": "1"}, {"dtype": "unknown"}, {"alpha": "1"}):
    candidates.append(dict(node, attrs={**node["attrs"], **extra}))
  assert_unknown(reductions, candidates)
