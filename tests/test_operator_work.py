"""Compare explicit ATen work with hand counts on small, real exports."""

import pytest
import torch
from operator_gaps import audit, capture, check_router_work, replay, traced_products

from llm_dag_tracer import GraphIR, trace_nn_module, verify


@pytest.fixture(scope="module")
def attention():
  class Attention(torch.nn.Module):
    def forward(self, q, k, v, mask):
      sdpa = torch.nn.functional.scaled_dot_product_attention
      return (
        sdpa(q, k, v, mask),
        sdpa(q, k, v, mask.bool(), scale=1.0),
        sdpa(q, k, v, is_causal=True),
        sdpa(q, k[:, :1], v[:, :1], enable_gqa=True),
      )

  args = (
    torch.zeros(1, 2, 3, 4),
    torch.zeros(1, 2, 5, 4),
    torch.zeros(1, 2, 5, 6),
    torch.ones(3, 5),
  )
  assert all(list(out.shape) == [1, 2, 3, 6] for out in Attention()(*args))
  with torch.device("meta"):
    return trace_nn_module(Attention(), tuple(x.to("meta") for x in args), model_id="sdpa")


@pytest.mark.parametrize("fixture", ["attention", "nonlinear"])
def test_fused_work_requires_connected_operands(request, fixture):
  graph = request.getfixturevalue(fixture).model_copy(deep=True)
  fused = fixture == "attention"
  report = verify.sdpa_work if fused else verify.operator_work
  original = report(graph)
  selected = {"layer_norm", "softmax", "gelu", "silu", "sigmoid", "relu", "tanh"}
  targets = {
    r["node_id"]
    for r in original["rows"]
    if fused or (r["status"] == "counted" and r["op"].split(".")[1] in selected)
  }
  assert len(targets) == (4 if fused else 9)
  for i, edge in enumerate(graph.edges):
    if edge.dst_node not in targets:
      continue
    graph.edges.pop(i)
    for copies in (0, 2):
      if copies:
        graph.edges.extend([edge, edge])
      changed = report(graph)
      for old, row in zip(original["rows"], changed["rows"], strict=True):
        if row["node_id"] == edge.dst_node:
          assert row["status"] == "unknown" and row["reason"].startswith("unverified_")
          assert "traced" not in row and "traced_other" not in row
          assert row.get("traced_flops") is None
        else:
          assert row == old
      if copies:
        del graph.edges[-2:]
    graph.edges.insert(i, edge)
  assert report(graph) == original


@pytest.mark.parametrize("width", [4, 6])
@pytest.mark.parametrize("bias", [False, True])
def test_masked_cpu_attention_and_dense_reference(width, bias):
  from torch.utils._python_dispatch import TorchDispatchMode

  class Attention(torch.nn.Module):
    def forward(self, q, k, v, mask):
      return torch.nn.functional.scaled_dot_product_attention(q, k, v, mask)

  calls = []

  class Observe(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      calls.append(str(func))
      return func(*args, **(kwargs or {}))

  generator = torch.Generator().manual_seed(771)
  q, k, v = (
    torch.randn(1, 2, n, d, dtype=torch.float64, generator=generator)
    for n, d in ((3, 4), (5, 4), (5, width))
  )
  keep = torch.tensor([[True, False, True, False, False], [False] * 5, [True] * 5])
  mask = torch.zeros_like(keep, dtype=q.dtype).masked_fill(~keep, -torch.inf) if bias else keep
  args = (q, k, v, mask)
  with Observe():
    actual = Attention()(*args)
  # A fully masked query contributes zero even though dense reference work covers the row.
  scores = ((q @ k.transpose(-2, -1)) / 2).masked_fill(~keep, -torch.inf)
  weights = (scores - scores.amax(-1, keepdim=True)).exp().masked_fill(~keep, 0)
  expected = (weights / weights.sum(-1, keepdim=True).clamp_min(1)) @ v
  torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
  assert any("attention" in op for op in calls) or calls.count("aten.bmm.default") == 2
  graph = trace_nn_module(Attention(), tuple(t.to("meta") for t in args), model_id="masked")
  counts = verify.sdpa_work(graph)["traced"]
  # Six rows. Four comparisons and adds, five each of scale, shift and division.
  assert counts == {
    "matrix_flops": 60 * (4 + width),
    "scalar_flops": 6 * (19 + 5 * bias),
    "exp": 30,
    "comparisons": 24,
  }


def test_norm_and_activation_cpu_reference():
  import math

  class Block(torch.nn.Module):
    def forward(self, x, w, b):
      f = torch.nn.functional
      z = f.layer_norm(x, (3,), w, b, 1e-5)
      return z, f.silu(z), f.gelu(z), f.gelu(z, approximate="tanh")

  args = tuple(
    torch.tensor(x, dtype=torch.float64)
    for x in ([[1, 1, 1], [-1, 2, 3]], [2, -1, 0.5], [-0.2, 0, 0.25])
  )
  actual = Block()(*args)
  x, w, b = [t.tolist() for t in args]
  values = []
  for row in x:
    center = sum(row) / 3
    variance = sum((v - center) ** 2 for v in row) / 3
    values.extend(
      (v - center) / math.sqrt(variance + 1e-5) * w[i] + b[i] for i, v in enumerate(row)
    )
  for output, formula in zip(
    actual,
    (
      lambda a: a,
      lambda a: a / (1 + math.exp(-a)),
      lambda a: a * (1 + math.erf(a / math.sqrt(2))) / 2,
      lambda a: a * (1 + math.tanh(math.sqrt(2 / math.pi) * (a + 0.044715 * a**3))) / 2,
    ),
    strict=True,
  ):
    expected = torch.tensor([formula(a) for a in values], dtype=torch.float64).reshape(2, 3)
    torch.testing.assert_close(output, expected, rtol=0, atol=1e-12)
  graph = trace_nn_module(Block(), tuple(t.to("meta") for t in args), model_id="block")
  report = verify.operator_work(graph)
  assert [r["traced_flops"] for r in report["rows"]] == [44, 18, 24, 48]
  assert report["traced_other"] == {"rsqrt": 2, "exp": 6, "erf": 6, "tanh": 6}


@pytest.mark.parametrize("keys,length", [(8, 8), (14, 1)])
@pytest.mark.parametrize("last", [0, 1])
def test_indexer_cpu_dispatch_and_logical_volume(keys, length, last):
  from torch.utils._python_dispatch import TorchDispatchMode
  from transformers.cache_utils import DynamicCompressedLayer
  from transformers.models.deepseek_v32.modeling_deepseek_v32 import (
    prepare_indexer_keys,
    select_indexer_tokens,
  )

  calls = []

  class Observe(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      out = func(*args, **(kwargs or {}))
      if func == torch.ops.aten.scatter_add_.default:
        calls.append(("scatter", args[3].numel()))
      if func == torch.ops.aten.index_put_.default:
        # Include both index vectors and the payload, excluding the resident cache.
        calls.append(("write", sum(i.nbytes for i in args[1]) + args[2].nbytes, args[2].nbytes))
      if func == torch.ops.aten.topk.default:
        calls.append(("select", args[0].nbytes, sum(t.nbytes for t in out)))
      if func == torch.ops.aten.searchsorted.Tensor:
        calls.append(("search", args[0].nbytes + args[1].nbytes, out.nbytes))
      return out

  bits = [int(i % 3 != 1) for i in range(keys - 1)] + [last]
  counts = torch.tensor([[0, *bits]]).cumsum(1)
  values = torch.arange(1, keys + 1, dtype=torch.bfloat16).view(1, keys, 1).expand(1, keys, 128)
  scores = torch.arange(keys, dtype=torch.float32).view(1, 1, keys).expand(1, length, keys)
  cache = DynamicCompressedLayer()
  if length == 1:
    past = prepare_indexer_keys(values[:, :-1], counts[:, :-1])
    cache.update_compressed_states(past, counts[:, :-1], keys - 1)
  with Observe():
    new = prepare_indexer_keys(values[:, -length:], counts)
    present = cache.update_compressed_states(new, counts, length)
    selected = select_indexer_tokens(scores, counts, 2048)
  visible = [i for i, b in enumerate(bits) if b]
  assert present[0, :, 0].tolist() == [i + 1 for i in visible] + [0] * (keys - len(visible))
  chosen = visible[::-1] if last else []
  assert selected[0, -1].tolist() == chosen + [-1] * (2048 - len(chosen))
  expected: list[tuple] = [("scatter", 128 * length)]
  if length == 1:
    expected.append(("write", 2 * 8 + 128 * 2, 128 * 2))
  expected.extend(
    [
      ("select", 4 * length * keys, 12 * length * keys),
      ("search", 8 * (keys + 1 + 2048 * length), 4 * 2048 * length),
    ]
  )
  assert calls == expected


def test_sdpa_work(attention):
  graph = attention.model_copy(deep=True)
  nodes = [n for n in graph.nodes if n.op == "aten.scaled_dot_product_attention.default"]
  assert len(nodes) == 4
  nodes[0].repeat_count = 3
  before = graph.model_dump_json()
  report = verify.sdpa_work(graph)
  assert graph.model_dump_json() == before
  assert report["counts"] == {"match": 4, "mismatch": 0, "unknown": 0}
  # 30 scores, six softmax groups. Only the first mask adds a floating bias.
  assert [row["traced"]["scalar_flops"] for row in report["rows"]] == [144, 84, 114, 114]
  assert report["traced"] == {
    "matrix_flops": 2400,
    "scalar_flops": 456,
    "exp": 120,
    "comparisons": 96,
  }
  assert report["expanded"] == {
    "matrix_flops": 3600,
    "scalar_flops": 744,
    "exp": 180,
    "comparisons": 144,
  }
  assert all(row["recorded_flops"] == 600 for row in report["rows"])
  assert not any("attention" in row["op"] for row in verify.operator_work(graph)["rows"])


@pytest.mark.parametrize(
  "query,key,value,gqa,groups,expected",
  [
    ((1, 2), (3, 2), (3, 2), False, 18, 1800),
    ((1, 1), (1, 4), (1, 4), False, 12, 1200),
    ((2, 2), (1, 2), (1, 2), False, 12, 1200),
    ((1, 2), (1, 2), (3, 2), False, 6, 1320),
    ((1, 4), (3, 2), (3, 2), True, 36, 3600),
  ],
)
def test_sdpa_broadcast_matches_cpu_products(query, key, value, gqa, groups, expected):
  from torch.utils.flop_counter import FlopCounterMode

  class Attention(torch.nn.Module):
    def forward(self, q, k, v):
      return torch.nn.functional.scaled_dot_product_attention(q, k, v, enable_gqa=gqa)

  # Unequal Q and V widths expose the two separate matrix products on CPU.
  args = torch.zeros(*query, 3, 4), torch.zeros(*key, 5, 4), torch.zeros(*value, 5, 6)
  with FlopCounterMode(display=False) as counter:
    output = Attention()(*args)
  assert counter.get_total_flops() == expected
  graph = trace_nn_module(Attention(), tuple(x.to("meta") for x in args), model_id="broadcast")
  assert graph.outputs[0].shape == list(output.shape)
  assert graph.summary.full_flops == expected
  if not gqa:
    assert sum(traced_products(graph).values()) == expected
  work = verify.sdpa_work(graph)
  assert work["counts"] == {"match": 1, "mismatch": 0, "unknown": 0}
  assert work["traced"] == {
    "matrix_flops": expected,
    "scalar_flops": groups * 19,
    "exp": groups * 5,
    "comparisons": groups * 4,
  }


def test_sdpa_work_conflicts_and_unknowns(attention):
  raw = attention.model_dump()
  node = next(n for n in raw["nodes"] if n["op"] == "aten.scaled_dot_product_attention.default")
  q, k, v, mask = node["inputs"]
  (out,) = node["outputs"]
  for candidate in (
    dict(node, flops=0),
    dict(node, flops=601),
    dict(node, outputs=[dict(out, shape=[1, 2, 3, 4])]),
    dict(node, outputs=[dict(out, dtype="float16")]),
    dict(node, inputs=[q, k, dict(v, shape=[1, 2, 4, 6]), mask]),
    dict(node, inputs=[q, dict(k, dtype="float16"), v, mask]),
    dict(node, inputs=[q, k, v, dict(mask, shape=[3, 6])]),
    dict(node, inputs=[q, k, v, dict(mask, dtype="int32")]),
    dict(node, inputs=[dict(q, shape=[2, 2, 3, 4]), k, v]),
    dict(node, inputs=[q, dict(k, shape=[1, 3, 5, 4]), v]),
  ):
    report = verify.sdpa_work(GraphIR.model_validate(dict(raw, nodes=[candidate])))
    (row,) = report["rows"]
    assert row["status"] == "mismatch" and row["reason"]
    assert not report["expanded"] and not report["traced"]
  for candidate in (
    *({key: val for key, val in node.items() if key != field} for field in ("flops", "attrs")),
    dict(node, repeat_count=0),
    dict(node, inputs=[q, k]),
    dict(node, inputs=[q, k, dict(v, shape=[1, 1, 5, 6])], attrs={"enable_gqa": "True"}),
    dict(node, outputs=[]),
    dict(node, inputs=[dict(q, shape=[1, 2, -1, 4]), k, v]),
    dict(node, inputs=[q, k, v], attrs={"arg_4": "0.2"}),
    dict(node, attrs={"scale": "1e999"}),
    dict(node, attrs={"scale": "true"}),
    dict(node, attrs={"arg_5": "True"}),
    dict(node, attrs={"other": "1"}),
    dict(node, attrs={"enable_gqa": "yes"}),
  ):
    report = verify.sdpa_work(GraphIR.model_validate(dict(raw, nodes=[candidate])))
    (row,) = report["rows"]
    assert row["status"] == "unknown" and row["reason"]
    assert not report["expanded"] and not report["traced"]


@pytest.fixture(scope="module")
def differences():
  class Differences(torch.nn.Module):
    def forward(self, x, y, i, mask):
      return x - y, x - 2, x / y, x / 2, i - 3, i / 2, mask / mask, torch.sub(x, y, alpha=2)

  inputs = (
    torch.ones(2, 1),
    torch.ones(3),
    torch.ones(2, 3, dtype=torch.int64),
    torch.ones(2, 3, dtype=torch.bool),
  )
  eager = Differences()(*inputs)
  assert [t.dtype for t in eager[4:7]] == [torch.int64, torch.float32, torch.float32]
  with torch.device("meta"):
    return trace_nn_module(Differences(), tuple(t.to("meta") for t in inputs), model_id="diff")


def test_subtraction_and_true_division(differences):
  graph = differences.model_copy(deep=True)
  first = next(n for n in graph.nodes if n.op == "aten.sub.Tensor")
  first.repeat_count = 3
  before = graph.model_dump_json()
  work = verify.operator_work(graph)
  assert graph.model_dump_json() == before
  assert [r["traced_flops"] for r in work["rows"]] == [6, 2, 6, 2, 0, 6, 6, None]
  assert work["counts"] == {"counted": 6, "non_floating": 1, "unknown": 1, "already_counted": 0}
  assert work["rows"][-1]["reason"] == "unsupported_attributes"
  assert (work["traced_subtotal"], work["expanded_subtotal"]) == (28, 40)
  assert not work["traced_other"] and not work["expanded_other"]
  assert verify.elementwise_flops(graph)["rows"] == []
  first.flops = 6
  assert verify.operator_work(graph)["expanded_subtotal"] == 22


def test_subtraction_and_division_require_replayable_operands(differences):
  sub = next(n.model_dump() for n in differences.nodes if n.op == "aten.sub.Tensor")
  div = next(n.model_dump() for n in differences.nodes if n.op == "aten.div.Tensor")
  x, y = sub["inputs"]
  out = div["outputs"][0]
  # Meta promotes mixed Boolean subtraction, while eager kernels reject it.
  with pytest.raises((RuntimeError, NotImplementedError)):
    torch.sub(torch.ones(2, 1), torch.ones(3, dtype=torch.bool))
  assert_unknown(
    differences,
    [
      dict(sub, inputs=[x, dict(y, dtype="bool")]),
      dict(sub, inputs=[dict(x, dtype="bool"), y]),
      dict(sub, attrs={"alpha": "-1"}),
      dict(
        sub,
        inputs=[dict(x, dtype="int32"), dict(y, dtype="int32")],
        attrs={"alpha": "1.0"},
        outputs=[dict(out, dtype="int32")],
      ),
      dict(div, attrs={"rounding_mode": "'floor'"}),
      dict(div, attrs={"arg_1": "2"}),
      dict(div, inputs=[x], attrs={"arg_1": "true"}),
      dict(div, inputs=[x], attrs={"arg_1": "1e999"}),
      dict(div, inputs=[x]),
      dict(div, inputs=[x, y, y]),
      dict(div, inputs=[dict(x, shape=[2, 4]), y]),
      dict(div, outputs=[dict(out, dtype="int64")]),
      dict(div, outputs=[dict(out, shape=[2, 1])]),
    ],
  )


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
    assert "softplus_bounds" not in row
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


@pytest.fixture(scope="module")
def negation():
  class Sign(torch.nn.Module):
    def forward(self, x, indices):
      return -x, -indices

  args = torch.ones(2, 3, dtype=torch.bfloat16), torch.arange(4)
  graph = trace_nn_module(Sign(), tuple(x.to("meta") for x in args), model_id="sign")
  assert [t.shape for t in graph.outputs] == [list(t.shape) for t in Sign()(*args)]
  return graph


def test_negation_keeps_sign_changes_separate(negation):
  graph = negation.model_copy(deep=True)
  node = next(n for n in graph.nodes if n.op == "aten.neg.default")
  node.repeat_count = 3
  work = verify.operator_work(graph)
  assert [r["status"] for r in work["rows"]] == ["counted", "non_floating"]
  assert work["traced_subtotal"] == work["expanded_subtotal"] == 0
  assert work["traced_other"] == {"neg": 6} and work["expanded_other"] == {"neg": 18}
  assert not verify.elementwise_flops(graph)["rows"]
  node.flops = 1
  work = verify.operator_work(graph)
  assert work["counts"]["already_counted"] == 1 and not work["expanded_other"]


def test_negation_requires_evidence(negation):
  node = next(n.model_dump() for n in negation.nodes if n.op == "aten.neg.default")
  (x,), (y,) = node["inputs"], node["outputs"]
  assert_unknown(
    negation,
    [
      dict(node, inputs=[x, x]),
      dict(node, inputs=[dict(x, dtype="bool")], outputs=[dict(y, dtype="bool")]),
      dict(node, inputs=[dict(x, shape=[-1, 3])]),
      dict(node, outputs=[dict(y, shape=[3, 2])]),
      dict(node, outputs=[dict(y, dtype="float16")]),
      dict(node, attrs={"arg_1": "1"}),
      dict(node, repeat_count=0),
      {k: v for k, v in node.items() if k != "flops"},
    ],
  )


@pytest.mark.parametrize("tokens,prefix,batch", [(3, 0, 2), (8, 0, 1), (1, 2, 2), (1, 13, 1)])
def test_qwen3_rotary_negation_and_attention_scaling_match_cpu(tokens, prefix, batch):
  from torch.utils._python_dispatch import TorchDispatchMode
  from transformers import Qwen3Config, Qwen3ForCausalLM

  from llm_dag_tracer import trace_model

  class CountSigns(TorchDispatchMode):
    elements = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      result = func(*args, **(kwargs or {}))
      if func == torch.ops.aten.neg.default and result.is_floating_point():
        self.elements += result.numel()
      return result

  config = Qwen3Config(
    vocab_size=128,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    dtype="float32",
  )
  mode = "decode" if prefix else "prefill"
  width = prefix + tokens
  per_token = 3 * 2 * 2 * 16 * 4  # layers, K and V, KV heads, head width, FP32

  def check_cache(cache, length):
    assert cache.get_seq_length() == length
    states = [t for layer in cache.layers for t in (layer.keys, layer.values)]
    assert len(states) == 6 and all(t.shape == (batch, 2, length, 16) for t in states)
    assert sum(t.nbytes for t in states) == batch * length * per_token

  with torch.no_grad():
    model = Qwen3ForCausalLM(config).eval()
    past = None
    if prefix:
      past = model(torch.zeros(batch, prefix, dtype=torch.long), use_cache=True).cache
      check_cache(past, prefix)
    with CountSigns() as signs:
      result = model(torch.zeros(batch, tokens, dtype=torch.long), cache=past, use_cache=True)
    check_cache(result.cache, width)
  # Half the rotary channels on Q and K, before grouped keys are repeated.
  assert signs.elements == batch * 3 * (4 + 2) * tokens * 8
  folded, full = (
    trace_model(
      config,
      mode=mode,
      batch_size=batch,
      seq_len=tokens,
      cache_len=prefix,
      enrich=False,
      fold_layers=fold,
    )
    for fold in (True, False)
  )
  work, reference = verify.operator_work(folded), verify.operator_work(full)
  assert work["expanded_other"]["neg"] == reference["traced_other"]["neg"] == signs.elements
  assert work["traced_other"]["neg"] * 3 == signs.elements
  assert work["expanded_subtotal"] == reference["traced_subtotal"] > 0
  # Q, K, V, O and three MLP matrices per layer, then one vocabulary projection.
  linear = batch * tokens * (3 * (64 * (64 + 32 + 32 + 64) + 3 * 64 * 128) + 64 * 128)
  rows = batch * 3 * 4 * tokens
  products = 2 * rows * width * 16  # QK and AV both use the query head count
  assert folded.summary.full_flops == full.summary.traced_flops == 2 * (linear + products)
  expected = {
    "matrix_flops": 2 * products,
    "scalar_flops": rows * (4 * width - 1),
    "exp": rows * width,
    "comparisons": rows * (width - 1),
  }
  assert verify.sdpa_work(folded)["expanded"] == verify.sdpa_work(full)["traced"] == expected
  cache = folded.summary.kv_cache
  assert cache == full.summary.kv_cache
  if mode == "decode":
    assert cache and cache.total_bytes_per_token == per_token and cache.fixed_state_bytes == 0
  else:
    assert cache is None
  node = next(n for n in folded.nodes if n.op == "aten.scaled_dot_product_attention.default")
  node.flops += 1
  assert verify.sdpa_work(folded)["counts"]["mismatch"] == 1
  node.model_fields_set.discard("flops")
  incomplete = verify.sdpa_work(folded)
  assert incomplete["counts"]["unknown"] == 1 and not incomplete["expanded"]


@pytest.fixture(scope="module")
def special_functions():
  class Functions(torch.nn.Module):
    def forward(self, x, i, mask):
      return x.sin(), x.cos(), i.log(), mask.sqrt(), i.exp(), i.tanh(), i.rsqrt()

  args = (
    torch.ones(2, 3, dtype=torch.bfloat16),
    torch.ones(4, dtype=torch.int32),
    torch.ones((), dtype=torch.bool),
  )
  eager = Functions()(*args)
  with torch.device("meta"):
    graph = trace_nn_module(Functions(), tuple(t.to("meta") for t in args), model_id="special")
  assert [(t.shape, t.dtype) for t in graph.outputs] == [
    (list(t.shape), str(t.dtype).removeprefix("torch.")) for t in eager
  ]
  return graph


def test_explicit_special_functions_keep_separate_units(special_functions):
  graph = special_functions.model_copy(deep=True)
  sine = next(n for n in graph.nodes if n.op == "aten.sin.default")
  sine.repeat_count = 3
  before = graph.model_dump_json()
  report = verify.operator_work(graph)
  assert graph.model_dump_json() == before
  assert report["counts"]["counted"] == 7
  assert report["traced_subtotal"] == report["expanded_subtotal"] == 0
  expected = {"sin": 6, "cos": 6, "log": 4, "sqrt": 1, "exp": 4, "tanh": 4, "rsqrt": 4}
  assert report["traced_other"] == expected
  assert report["expanded_other"] == dict(expected, sin=18)
  assert verify.elementwise_flops(graph)["rows"] == []
  sine.flops = 1
  report = verify.operator_work(graph)
  assert "sin" not in report["expanded_other"] and report["counts"]["already_counted"] == 1


def test_special_functions_require_known_shapes_and_dtypes(special_functions):
  graph = special_functions.model_copy(deep=True)
  node = next(n for n in graph.nodes if n.op == "aten.log.default")
  raw = node.model_dump()
  x, y = raw["inputs"][0], raw["outputs"][0]
  assert_unknown(
    graph,
    [
      dict(raw, inputs=[x, x]),
      dict(raw, attrs={"arg_1": "1"}),
      dict(raw, repeat_count=0),
      dict(raw, inputs=[dict(x, shape=[-1])]),
      dict(raw, outputs=[dict(y, shape=[1, 4])]),
      dict(raw, outputs=[dict(y, dtype="int32")]),
      dict(raw, inputs=[dict(x, dtype="unknown")]),
      {k: v for k, v in raw.items() if k != "attrs"},
    ],
  )
  graph.nodes = [node]
  node.inputs[0].shape = node.outputs[0].shape = [0, 3]
  report = verify.operator_work(graph)
  assert report["counts"]["counted"] == 1 and report["expanded_other"] == {"log": 0}


@pytest.fixture(scope="module")
def nonlinear():
  class Nonlinear(torch.nn.Module):
    def forward(self, x, weight, bias):
      f = torch.nn.functional
      return (
        f.layer_norm(x, (3,), weight, bias),
        f.layer_norm(x, (2, 3)),
        f.layer_norm(x, (3,), weight),
        f.layer_norm(x, (3,), None, bias),
        torch.linalg.vector_norm(x, dim=-1, keepdim=True),
        x.rsqrt(),
        x**2,
        x**3.0,
        x.softmax(-1, dtype=torch.float64),
        f.gelu(x),
        f.gelu(x, approximate="tanh"),
        f.silu(x),
        x.sigmoid(),
        x.tanh(),
        x.relu(),
        x.exp(),
      )

  with torch.device("meta"):
    args = (torch.empty(2, 3), torch.empty(3), torch.empty(3))
    return trace_nn_module(Nonlinear(), args, model_id="nonlinear")


def test_non_linear_arithmetic_separates_calls_and_comparisons(nonlinear):
  report = verify.operator_work(nonlinear)
  expected = [44, 31, None, None, 10, 0, 6, 12, 16, 24, 48, 18, 12, 0, 0, 0]
  assert [row["traced_flops"] for row in report["rows"]] == expected
  assert report["traced_subtotal"] == report["expanded_subtotal"] == sum(filter(None, expected))
  assert (
    report["traced_other"]
    == report["expanded_other"]
    == {
      "rsqrt": 9,
      "sqrt": 2,
      "exp": 24,
      "erf": 6,
      "tanh": 12,
      "comparisons": 10,
    }
  )
  assert report["counts"]["counted"] == 14 and report["counts"]["unknown"] == 2
  for row in report["rows"][2:4]:
    assert row["reason"] == "ambiguous_affine" and "traced_other" not in row
  assert verify.elementwise_flops(nonlinear)["rows"] == []


def test_softmax_axis_and_special_calls_expand_with_repeats(nonlinear):
  graph = nonlinear.model_copy(deep=True)
  node = next(n for n in graph.nodes if n.op == "aten.softmax.int")
  graph.nodes = [n for n in graph.nodes if n.kind == "input" or n is node]
  node.attrs["arg_1"] = "0"
  node.repeat_count = 4
  work = verify.operator_work(graph)
  (row,) = work["rows"]
  assert row["traced_flops"] == 15 and row["expanded_flops"] == 60
  assert work["traced_other"] == row["traced_other"] == {"exp": 6, "comparisons": 3}
  assert work["expanded_other"] == row["expanded_other"] == {"exp": 24, "comparisons": 12}
  node.flops = 123
  work = verify.operator_work(graph)
  assert work["counts"]["already_counted"] == 1
  assert not work["expanded_other"] and work["expanded_subtotal"] == 0


def test_non_linear_replay_requires_valid_parameters_and_operands(nonlinear):
  def first(op):
    return next(n.model_dump() for n in nonlinear.nodes if n.op == "aten." + op)

  layer = first("layer_norm.default")
  x, w, b = layer["inputs"]
  candidates = [
    dict(layer, inputs=[x, dict(w, shape=[1]), b]),
    dict(layer, inputs=[x, w, dict(b, dtype="int64")]),
    dict(layer, inputs=[x, w, b, b]),
    dict(layer, outputs=[dict(x, shape=[3, 2])]),
    dict(layer, outputs=[dict(x, dtype="float16")]),
    dict(layer, attrs={}),
  ]
  for op, bad in (
    ("layer_norm.default", {"arg_1": "[2]"}),
    ("layer_norm.default", {"arg_1": "[true]"}),
    ("layer_norm.default", {"arg_4": "NaN"}),
    ("layer_norm.default", {"arg_4": "-1"}),
    ("layer_norm.default", {"arg_5": "yes"}),
    ("pow.Tensor_Scalar", {"arg_1": "0.5"}),
    ("linalg_vector_norm.default", {"arg_1": "1"}),
    ("linalg_vector_norm.default", {"arg_2": "[2]"}),
    ("softmax.int", {"arg_1": "-3"}),
    ("softmax.int", {"arg_2": "int64"}),
    ("gelu.default", {"approximate": "'other'"}),
    ("silu.default", {"arg_1": "2"}),
    ("exp.default", {"alpha": "0"}),
  ):
    node = first(op)
    candidates.append(dict(node, attrs={**node["attrs"], **bad}))
  assert_unknown(nonlinear, candidates)


def test_matching_meta_output_does_not_prove_dtype_support(reductions, nonlinear):
  scan = next(
    n for n in reductions.nodes if n.op == "aten.cumsum.default" and n.inputs[0].dtype == "bool"
  )
  assert scan.outputs[0].dtype == "int64"
  row = next(r for r in verify.operator_work(reductions)["rows"] if r["node_id"] == scan.id)
  assert row["status"] == "non_floating"
  softmax = next(n for n in nonlinear.nodes if n.op == "aten.softmax.int")
  for graph, node, key, dtype in (
    (reductions, scan, "dtype", "bool"),
    (nonlinear, softmax, "arg_2", "int64"),
  ):
    candidate = node.model_dump()
    candidate["attrs"][key] = dtype
    candidate["outputs"][0]["dtype"] = dtype
    assert_unknown(graph, [candidate])


def test_layer_norm_float_affine_with_reduced_precision_inputs():
  class Norm(torch.nn.Module):
    def forward(self, x, weight, bias):
      return torch.layer_norm(x, [3], weight, bias)

  weight = torch.ones(3)
  for dtype in (torch.float16, torch.bfloat16):
    x = torch.ones(2, 3, dtype=dtype)
    eager = torch.layer_norm(x, [3], weight, weight)
    assert eager.shape == x.shape and eager.dtype == dtype
    graph = trace_nn_module(
      Norm(), tuple(t.to("meta") for t in (x, weight, weight)), model_id="mixed"
    )
    report = verify.operator_work(graph)
    assert report["traced_subtotal"] == 44
    assert report["traced_other"] == {"rsqrt": 2}


def test_audit_partitions_paths_repeats_and_fused_work(attention):
  graph = attention.model_copy(deep=True)
  nodes = [n for n in graph.nodes if n.op == "aten.scaled_dot_product_attention.default"]
  nodes[0].repeat_count = 3
  nodes[1].flops += 2
  extra = nodes[0].model_copy(deep=True)
  extra.op, extra.id, extra.flops, extra.repeat_count = "custom.kernel", "opaque", 12, 2
  graph.nodes.append(extra)
  ops = [n for n in graph.nodes if n.kind == "op"]
  graph.summary.num_ops = len(ops)
  graph.summary.traced_flops = sum(n.flops for n in ops)
  graph.summary.full_flops = sum(n.flops * (n.repeat_count or 0) for n in ops)
  measured = audit([("tiny", graph)])
  assert measured["recorded_flops"] == graph.summary.full_flops
  assert measured["recorded_expert_bmm"] == {}
  assert measured["paths"] == 1
  assert sum(measured["nodes"].values()) == len(ops)
  assert measured["nodes"]["layout"] > 0
  assert measured["nodes"]["opaque"] == 2
  assert measured["nodes"]["sdpa"] == 3
  assert measured["sdpa"]["exp"] == 5 * 30
  assert measured["scalar_flops"] == 0
  row = next(r for r in measured["operators"] if r["category"] == "sdpa")
  assert row["paths"] == {f"tiny/{graph.model.component}/prefill": 5 * 36}
  assert row["expanded_outputs"] == 5 * 36
  assert row["expanded_nodes"] == 5
  assert row["nodes"] == 3
  with pytest.raises(ValueError, match="duplicate"):
    audit([("tiny", graph), ("tiny", graph)])


@pytest.mark.parametrize("mode,queries,keys", [("prefill", 8, 8), ("decode", 1, 17)])
def test_bloom_attention_output_work(mode, queries, keys):
  from test_upstream import public_config

  from llm_dag_tracer import trace_model

  folded, full = (
    trace_model(
      public_config("bloom-560m"),
      mode=mode,
      seq_len=8,
      cache_len=16,
      fold_layers=fold,
      enrich=False,
    )
    for fold in (True, False)
  )
  assert folded.summary.full_flops == full.summary.traced_flops
  work, reference = verify.operator_work(folded), verify.operator_work(full)
  assert work["expanded_subtotal"] == reference["traced_subtotal"]
  assert work["expanded_other"] == reference["traced_other"]
  fused = verify.sdpa_work(folded)["expanded"]
  assert fused == verify.sdpa_work(full)["traced"]
  scores = 24 * 16 * queries * keys
  if any(n.op == "aten.baddbmm.default" for n in folded.nodes):
    for report, layers in ((work, 1), (reference, 24)):
      rows = [r for r in report["rows"] if r["op"] == "aten.baddbmm.default"]
      assert len(rows) == layers
      assert sum(r["expanded_flops"] for r in rows) == 2 * scores
    assert not fused.get("matrix_flops")
  else:
    assert fused["matrix_flops"] == 4 * scores * 64
    assert not any(r["op"] == "aten.baddbmm.default" for r in work["rows"])


def test_router_topk_includes_group_calls_on_every_original_layer():
  from pathlib import Path

  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import trace_model

  cfg = AutoConfig.from_pretrained(Path(__file__).parent / "fixtures/configs/dots1.json")
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, batch_size=2, seq_len=3, enrich=False)
  first, group, final = [n for n in graph.nodes if n.op == "aten.topk.default"]
  census = audit([("dots", graph)])
  row = next(r for r in census["operators"] if r["op"] == first.op)
  assert row["expanded_work"]["flops"] is None
  # Rank two per group, select one group, then choose two of the four experts.
  assert row["expanded_work"]["candidates"] == 3 * 6 * (4 + 2 + 4)
  assert row["expanded_work"]["selected_pairs"] == 3 * 6 * (4 + 1 + 2)
  assert census["recorded_expert_bmm"]["dots/text/prefill"]["expanded_assignments"] == 3 * 6 * 2
  assert [(r["id"], r["repeat_count"], r["selected_pairs"]) for r in row["calls"]] == [
    (first.id, 3, 24),
    (group.id, 3, 6),
    (final.id, 3, 12),
  ]
  check_router_work(model, graph)
  for node, key, value in (
    (group, "op", "aten.sort.default"),
    (first, "namespace", "model/layers.0/mlp/gate"),
    (group, "repeat_count", 2),
    (first, "attrs", dict(first.attrs, arg_4="False")),
    (model.model.layers[-1].mlp.gate, "topk_group", 2),
    (model.model.layers[-1].mlp, "gate", torch.nn.Identity()),
  ):
    old = getattr(node, key)
    setattr(node, key, value)
    with pytest.raises(ValueError, match="topk"):
      check_router_work(model, graph)
    setattr(node, key, old)
  check_router_work(model, graph)


def test_indexer_work_uses_original_layer_count():
  from test_generative_cohort import indexed_config

  from llm_dag_tracer import trace_model

  graph = trace_model(indexed_config(index_topk=3), mode="decode", cache_len=5, enrich=False)
  (group,) = graph.layer_folding.mappings
  assert group.original_layer_indices == [0, 1]
  ops = {"aten.topk.default", "aten.searchsorted.Tensor", "aten.index_put_.default"}
  nodes = [n for n in graph.nodes if n.op in ops]
  assert {n.op for n in nodes} == ops
  clean = audit([("indexed", graph)])
  for node in nodes:
    assert node.flops == 0 and node.repeat_count == 2
    node.repeat_count = 1
    with pytest.raises(ValueError, match=node.id):
      audit([("indexed", graph)])
    node.repeat_count = 2
  group.repeat_count = 1
  with pytest.raises(ValueError, match="repeat"):
    audit([("indexed", graph)])
  group.repeat_count = 2
  for invalid in (0, 2):
    group.original_layer_indices[1] = invalid
    with pytest.raises(ValueError, match="repeat"):
      audit([("indexed", graph)])
  group.original_layer_indices[1] = 1
  assert audit([("indexed", graph)]) == clean


def test_opaque_work_distinguishes_items_from_output_volume():
  from torch.utils._python_dispatch import TorchDispatchMode
  from torch.utils.flop_counter import FlopCounterMode

  class CountOutput(TorchDispatchMode):
    elements = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      result = func(*args, **(kwargs or {}))
      if func in (torch.ops.aten.mul.Tensor, torch.ops.aten.add.Tensor):
        self.elements += result.numel()
      return result

  class Ops(torch.nn.Module):
    def forward(self, scores, boundaries, items, dest, batch, slots, values, bias, q, k):
      return (
        torch.topk(scores, 2),
        torch.searchsorted(boundaries, items, out_int32=True, right=True),
        dest.index_put_((batch, slots), values),
        torch.baddbmm(bias, q, k, beta=1.0, alpha=0.125),
      )

  args = (
    torch.arange(10, dtype=torch.float32).reshape(2, 5),
    torch.arange(8).reshape(2, 4),
    torch.tensor([[1, 2, 4], [3, 6, 7]]),
    torch.zeros(2, 6, 8),
    torch.tensor([[0], [1]]),
    torch.tensor([[2], [5]]),
    torch.ones(8),
    torch.ones(2, 1, 3),
    torch.ones(2, 4, 5),
    torch.ones(2, 5, 3),
  )
  with FlopCounterMode(display=False) as counter:
    (_, ids), positions, written, result = Ops()(*args)
  assert ids.numel() == 4 and positions.numel() == 6 and written.count_nonzero() == 16
  assert result.numel() == 24 and counter.get_total_flops() == 240
  graph = trace_nn_module(
    Ops(), tuple(t.to("meta") for t in args), model_id="opaque", granularity="aten"
  )
  nodes = [n for n in graph.nodes if n.kind == "op"]
  for node in nodes:
    node.repeat_count = 3
  graph.summary.full_flops = 720

  with CountOutput() as scalar_counter:
    decomposed = args[-2].bmm(args[-1]) * 0.125 + args[-3]
  torch.testing.assert_close(result, decomposed)
  assert scalar_counter.elements == 48

  def measure(scalar=3 * scalar_counter.elements):
    report = audit([("tiny", graph)])
    assert report["recorded_flops"] == 720 and report["scalar_flops"] == scalar
    return {row["op"]: row["expanded_work"] for row in report["operators"]}

  expected = {
    "aten.topk.default": {
      "candidates": 30,
      "selected_pairs": 12,
      "flops": None,
      "argument_bytes": 3 * args[0].nbytes,
      "result_bytes": 3 * ids.numel() * (args[0].element_size() + ids.element_size()),
    },
    "aten.searchsorted.Tensor": {
      "boundaries": 24,
      "queries": 18,
      "flops": None,
      "argument_bytes": 3 * (args[1].nbytes + args[2].nbytes),
      "result_bytes": 3 * positions.nbytes,
    },
    "aten.index_put_.default": {
      "indexed_elements": 48,
      "flops": None,
      "argument_bytes": 3 * sum(t.nbytes for t in args[4:7]),
      "result_bytes": 3 * int(written.count_nonzero()) * written.element_size(),
    },
    "aten.baddbmm.default": {
      "recorded_matrix_flops": 720,
      "output_additions": 72,
      "output_scales": 72,
      "flops": None,
    },
  }
  assert measure() == expected
  for node in nodes:
    node.flops += 1
    graph.summary.traced_flops += 1
    graph.summary.full_flops += 3
    with pytest.raises(ValueError, match=node.id):
      measure()
    node.flops -= 1
    graph.summary.traced_flops -= 1
    graph.summary.full_flops -= 3
    edge = next(e for e in graph.edges if e.dst_node == node.id)
    graph.edges.remove(edge)
    with pytest.raises(ValueError, match=node.id):
      measure()
    graph.edges.append(edge)
    original = node.outputs[0].shape[-1]
    node.outputs[0].shape[-1] += 1
    with pytest.raises(ValueError, match=node.id):
      measure()
    node.outputs[0].shape[-1] = original
  assert measure() == expected
  product = next(n for n in nodes if n.op == "aten.baddbmm.default")
  for attrs, scales in (({"alpha": "0.5", "beta": "2"}, 144), ({}, 0)):
    product.attrs = attrs
    assert measure(72 + scales)[product.op] == {**expected[product.op], "output_scales": scales}
  for bad in ("true", "1e999", "0"):
    product.attrs = {"alpha": bad}
    with pytest.raises(ValueError, match=product.id):
      measure()


@pytest.mark.parametrize("change", ["dtype", "self"])
def test_opaque_volume_needs_real_operands(change):
  class Top(torch.nn.Module):
    def forward(self, scores):
      return scores.topk(3)

  graph = trace_nn_module(
    Top(), (torch.empty(2, 3, device="meta"),), model_id="top", granularity="aten"
  )
  node = next(n for n in graph.nodes if n.op == "aten.topk.default")
  edge = next(e for e in graph.edges if e.dst_node == node.id)
  source = next(n for n in graph.nodes if n.id == edge.src_node)
  if change == "dtype":
    source.outputs[0].dtype = edge.dtype = node.inputs[0].dtype = node.outputs[0].dtype = "future"
  else:
    edge.src_node = node.inputs[0].source_node_id = node.id
  with pytest.raises(ValueError, match=node.id):
    audit([("unknown", graph)])


def test_baddbmm_rejects_incomplete_or_conflicting_evidence():
  class Product(torch.nn.Module):
    def forward(self, bias, q, k):
      return torch.baddbmm(bias, q, k, alpha=0.5)

  args = tuple(torch.empty(2, *shape, device="meta") for shape in [(1, 3), (4, 5), (5, 3)])
  clean = trace_nn_module(Product(), args, model_id="scores", granularity="aten")
  assert verify.operator_work(clean)["traced_subtotal"] == 48
  assert not verify.elementwise_flops(clean)["rows"]
  for change in (
    lambda g, n: n.inputs.pop(),
    lambda g, n: n.model_fields_set.discard("attrs"),
    lambda g, n: n.attrs.update(beta="0"),
    lambda g, n: n.attrs.update(alpha="true"),
    lambda g, n: n.attrs.update(beta="1e999"),
    lambda g, n: n.attrs.update(scale="1"),
    lambda g, n: setattr(n, "flops", 288),
    lambda g, n: setattr(n.inputs[1], "dtype", "float16"),
    lambda g, n: setattr(n.outputs[0], "shape", [2, 3, 4]),
    lambda g, n: g.edges.append(g.edges[0]),
    *(lambda g, n, i=i: g.edges.pop(i) for i in range(3)),
  ):
    graph = clean.model_copy(deep=True)
    node = next(n for n in graph.nodes if n.op == "aten.baddbmm.default")
    change(graph, node)
    report = verify.operator_work(graph)
    assert report["expanded_subtotal"] == 0
    (row,) = report["rows"]
    assert row["status"] == "unknown" and row["traced_flops"] is row["expanded_flops"] is None


@pytest.mark.parametrize("counter", ["traced_flops", "full_flops"])
def test_audit_reconciles_each_path(attention, counter):
  graph = attention.model_copy(deep=True)
  value = getattr(graph.summary, counter)
  setattr(graph.summary, counter, value + 1)
  other = attention.model_copy(deep=True)
  setattr(other.summary, counter, value - 1)
  with pytest.raises(ValueError, match=f"{counter}.*first/"):
    audit([("first", graph), ("second", other)])
  setattr(graph.summary, counter, value)
  graph.summary.model_fields_set.discard(counter)
  with pytest.raises(ValueError, match=counter):
    audit([("first", graph)])


@pytest.mark.parametrize("missing", ["repeat", "counter", "size", "output"])
def test_audit_requires_complete_denominator(attention, missing):
  graph = attention.model_copy(deep=True)
  node = next(n for n in graph.nodes if n.kind == "op")
  if missing == "repeat":
    node.repeat_count = 0
  elif missing == "counter":
    node.model_fields_set.discard("flops")
  elif missing == "size":
    node.outputs[0].shape[-1] = -1
  else:
    node.outputs.clear()
  with pytest.raises(ValueError, match=node.id):
    audit([("tiny", graph)])


def test_audit_rejects_missing_or_displaced_inputs(tmp_path, monkeypatch):
  graph = tmp_path / "input.json"
  report = tmp_path / "report.json"
  graph.write_bytes(b"graph")
  report.write_bytes(b"report")
  root = tmp_path / "inputs"
  monkeypatch.delenv("TRACER_AUDIT_GRAPHS", raising=False)
  capture([graph], report.read_bytes())
  assert not root.exists()
  monkeypatch.setenv("TRACER_AUDIT_GRAPHS", str(root))
  capture([graph], report.read_bytes())
  (saved,) = root.glob("*/*.json")
  assert saved.read_bytes() == graph.read_bytes()
  report.write_bytes(b"changed")
  with pytest.raises(ValueError, match="changed export"):
    list(replay(tmp_path / "unused", root, [report]))


@pytest.fixture(scope="module", params=["module", "aten"])
def projections(request):
  class Pair(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.biased = torch.nn.Linear(3, 5)
      self.bare = torch.nn.Linear(3, 5, bias=False)

    def forward(self, x):
      return self.biased(x), self.bare(x) + self.biased.bias

  pair = Pair().eval()
  x = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
  with torch.no_grad():
    pair.bare.weight.copy_(pair.biased.weight)
    fused, explicit = pair(x)
    torch.testing.assert_close(fused, explicit)
  return trace_nn_module(
    pair.to("meta"), (x.to("meta"),), model_id="pair", granularity=request.param
  )


@pytest.mark.parametrize("granularity", ["module", "aten"])
def test_bias_work_requires_bound_inputs(granularity):
  class Biased(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.proj = torch.nn.Linear(3, 4)
      self.conv = torch.nn.Conv1d(4, 4, 2, groups=4, padding=1)

    def forward(self, x, bias, w):
      return self.conv(self.proj(x).T.unsqueeze(0)), torch.addmm(bias, x, w)

  with torch.device("meta"):
    graph = trace_nn_module(
      Biased().eval(),
      (torch.ones(5, 3), torch.ones(4), torch.ones(3, 4)),
      model_id="bias",
      granularity=granularity,
    )
  original = verify.operator_work(graph)
  assert original["expanded_subtotal"] == 20 + 24 + 20
  assert len(original["rows"]) == 3

  def rejected(index):
    report = verify.operator_work(graph)
    row = report["rows"][index]
    assert row["status"] == "unknown"
    assert row["expanded_flops"] is row["traced_flops"] is None
    assert report["expanded_subtotal"] == 64 - original["rows"][index]["expanded_flops"]
    report["rows"][index] = original["rows"][index]
    assert report["rows"] == original["rows"]

  for index, row in enumerate(original["rows"]):
    node = next(n for n in graph.nodes if n.id == row["node_id"])
    for port, tensor in enumerate(node.inputs):
      if tensor.role == "weight":
        weight = next(w for w in graph.weights if w.id == tensor.weight_id)
        graph.weights.remove(weight)
        rejected(index)
        graph.weights.append(weight)
      else:
        edge = next(e for e in graph.edges if e.dst_node == node.id and e.dst_port == port)
        graph.edges.remove(edge)
        rejected(index)
        graph.edges.extend([edge, edge])
        rejected(index)
        graph.edges.pop()
    assert verify.operator_work(graph) == original


def test_linear_bias_counts_only_additions(projections):
  before = projections.model_dump_json()
  work = verify.operator_work(projections)
  assert projections.model_dump_json() == before
  assert projections.summary.full_flops == 2 * 2 * 4 * 3 * 5 * 2
  assert verify.elementwise_flops(projections)["expanded_subtotal"] == 40
  assert work["expanded_subtotal"] == 80
  assert [r["traced_flops"] for r in work["rows"]] == [40, 40]
  assert not work["expanded_other"]
  assert not verify.sdpa_work(projections)["rows"]


def test_linear_bias_requires_one_exact_matrix_counter(projections):
  node = next(n for n in projections.nodes if len(n.inputs) == 3 and n.kind == "op")
  raw = node.model_dump()
  x, weight, bias = raw["inputs"]
  (out,) = raw["outputs"]
  assert_unknown(
    projections,
    [
      dict(raw, flops=0),
      dict(raw, flops=raw["flops"] + 40),
      dict(raw, flops=-1),
      dict(raw, repeat_count=None),
      dict(raw, repeat_count=0),
      dict(raw, attrs={"collapsed_ops": "aten.linear.default, aten.add.Tensor"}),
      dict(raw, attrs={"aten_op": "aten.addmm.default"}),
      dict(raw, inputs=[x, weight, bias, bias]),
      dict(raw, inputs=[dict(x, shape=[2, -1, 3]), weight, bias]),
      dict(raw, inputs=[x, dict(weight, shape=[3, 5]), bias]),
      dict(raw, inputs=[x, weight, dict(bias, shape=[1])]),
      dict(raw, inputs=[x, weight, dict(bias, shape=[1, 5])]),
      dict(raw, inputs=[x, weight, dict(bias, dtype="float16")]),
      dict(raw, outputs=[dict(out, dtype="float16")]),
      dict(raw, outputs=[dict(out, shape=[4, 2, 5])]),
      dict(
        raw,
        inputs=[dict(t, dtype="int32") for t in (x, weight, bias)],
        outputs=[dict(out, dtype="int32")],
      ),
      *({k: v for k, v in raw.items() if k != field} for field in ("attrs", "flops")),
    ],
  )


@pytest.mark.parametrize("tokens,prefix,batch", [(8, 0, 2), (1, 13, 1)])
def test_qwen2_linear_bias_matches_cpu_and_full_depth(tokens, prefix, batch):
  from transformers import Qwen2Config, Qwen2ForCausalLM

  from llm_dag_tracer import trace_model

  config = Qwen2Config(
    vocab_size=128,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    dtype="float32",
  )
  observed = []

  def check_projection(layer, inputs, output):
    (x,) = inputs
    torch.testing.assert_close(output, (x @ layer.weight.T) + layer.bias)
    observed.append(output.numel())

  with torch.no_grad():
    model = Qwen2ForCausalLM(config).eval()
    past = None
    if prefix:
      past = model(torch.zeros(batch, prefix, dtype=torch.long), use_cache=True).cache
    for module in model.modules():
      if isinstance(module, torch.nn.Linear) and module.bias is not None:
        module.register_forward_hook(check_projection)
    model(torch.zeros(batch, tokens, dtype=torch.long), cache=past, use_cache=True)
  expected = batch * tokens * 3 * (64 + 32 + 32)
  assert len(observed) == 9 and sum(observed) == expected
  folded, full = (
    trace_model(
      config,
      mode="decode" if prefix else "prefill",
      batch_size=batch,
      seq_len=tokens,
      cache_len=prefix,
      enrich=False,
      fold_layers=fold,
    )
    for fold in (True, False)
  )
  for graph, count in ((folded, 3), (full, 9)):
    report = verify.operator_work(graph)
    biases = [r for r in report["rows"] if r["op"] == "nn.Linear"]
    assert len(biases) == count
    assert sum(r["traced_flops"] for r in biases) == expected * count // 9
    assert sum(r["expanded_flops"] for r in biases) == expected
  assert (
    verify.operator_work(folded)["expanded_subtotal"]
    == verify.operator_work(full)["traced_subtotal"]
  )
  assert verify.sdpa_work(folded)["expanded"] == verify.sdpa_work(full)["traced"]
  assert folded.summary.full_flops == full.summary.traced_flops


@pytest.mark.parametrize("granularity", ["module", "aten"])
@pytest.mark.parametrize("groups,stride,dilation", [(1, 1, 1), (2, 2, 1), (4, 1, 2)])
def test_conv1d_bias_and_matrix_are_separate(granularity, groups, stride, dilation):
  layer = torch.nn.Conv1d(4, 8, 3, groups=groups, padding=2, stride=stride, dilation=dilation)
  net = torch.nn.Sequential(layer)
  x = torch.arange(2 * 4 * 9, dtype=torch.float32).reshape(2, 4, 9) / 32
  no_bias = torch.nn.functional.conv1d(x, layer.weight, None, stride, 2, dilation, groups)
  assert layer.bias is not None
  torch.testing.assert_close(net(x), no_bias + layer.bias[None, :, None])
  graph = trace_nn_module(net.to("meta"), (x.to("meta"),), model_id="conv", granularity=granularity)
  node = next(n for n in graph.nodes if n.kind == "op")
  assert node.op == ("nn.Conv1d" if granularity == "module" else "aten.conv1d.default")
  additions = no_bias.numel()
  assert graph.summary.full_flops == node.flops == 2 * (4 // groups) * 3 * additions
  node.repeat_count = 3
  before = graph.model_dump_json()
  work = verify.operator_work(graph)
  assert work["traced_subtotal"] == additions
  assert work["expanded_subtotal"] == 3 * additions
  assert graph.model_dump_json() == before and not verify.elementwise_flops(graph)["rows"]
  raw = node.model_dump()
  inputs = raw["inputs"]
  out = raw["outputs"][0]
  attrs = raw["attrs"]
  assert_unknown(
    graph,
    [
      dict(raw, flops=0),
      dict(raw, flops=node.flops + additions),
      dict(raw, inputs=[*inputs[:2], dict(inputs[2], shape=[1, 8])]),
      dict(raw, inputs=[*inputs[:2], dict(inputs[2], dtype="float16")]),
      dict(raw, attrs=dict(attrs, collapsed_ops="aten.conv1d.default, aten.relu.default")),
      dict(raw, attrs=dict(attrs, arg_6="3")),
      dict(raw, attrs=dict(attrs, arg_6="true")),
      dict(raw, attrs=dict(attrs, arg_3="[0]")),
      dict(raw, attrs=dict(attrs, arg_5="[1,2]")),
      dict(raw, attrs=dict(attrs, arg_4="[-1]")),
      dict(raw, outputs=[dict(out, shape=[2, 8, 99])]),
    ],
  )
  if groups > 1:
    assert_unknown(graph, [dict(raw, attrs={k: v for k, v in attrs.items() if k != "arg_6"})])
  node.inputs.pop()
  assert not verify.operator_work(graph)["rows"]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
def test_clamp_positive_infinity_attribute(dtype):
  class Bound(torch.nn.Module):
    def forward(self, x):
      return x.clamp(0.0, float("inf"))

  x = torch.tensor([-torch.inf, -1, 0, 1, torch.inf, torch.nan], dtype=dtype)
  expected = torch.minimum(torch.maximum(x, x.new_tensor(0)), x.new_tensor(torch.inf))
  torch.testing.assert_close(Bound()(x), expected, equal_nan=True)
  graph = trace_nn_module(Bound(), (x.to("meta"),), model_id="bound", granularity="aten")
  node = next(n for n in graph.nodes if n.op == "aten.clamp.default")
  assert node.attrs == {"arg_1": "0.0", "arg_2": "inf"}
  node.repeat_count = 3
  work = verify.operator_work(graph)
  assert work["traced_other"] == {"comparisons": 12}
  assert work["expanded_other"] == {"comparisons": 36}
  assert work["expanded_subtotal"] == 0 and work["counts"]["counted"] == 1
  raw = node.model_dump()
  assert_unknown(
    graph,
    [
      dict(raw, attrs={"arg_1": value, "arg_2": "inf"})
      for value in ("inf", "-inf", "1e999", "1e39", "null")
    ]
    + [
      dict(
        raw,
        inputs=[dict(raw["inputs"][0], dtype="int32")],
        outputs=[dict(raw["outputs"][0], dtype="int32")],
        attrs={"arg_1": "0", "arg_2": "inf"},
      )
    ],
  )


def test_clamp_comparisons_and_weight_updates():
  class Clamp(torch.nn.Module):
    def forward(self, x, i):
      return x.clamp(-64504.0, 64504.0), i.clamp(0, 7)

  x = torch.tensor([-65504.0, 0.0, 65504.0], dtype=torch.float16)
  i = torch.tensor([-1, 3, 8], dtype=torch.int32)
  bounded, ids = Clamp()(x, i)
  expected = torch.minimum(torch.maximum(x, x.new_tensor(-64504.0)), x.new_tensor(64504.0))
  torch.testing.assert_close(bounded, expected)
  assert ids.tolist() == [0, 3, 7]
  graph = trace_nn_module(Clamp(), (x.to("meta"), i.to("meta")), model_id="clamp")
  node = next(n for n in graph.nodes if n.op == "aten.clamp.default")
  node.repeat_count = 4
  work = verify.operator_work(graph)
  assert work["traced_other"] == {"comparisons": 6}
  assert work["expanded_other"] == {"comparisons": 24}
  assert work["expanded_subtotal"] == 0 and work["counts"]["non_floating"] == 1
  raw = node.model_dump()
  assert_unknown(
    graph,
    [
      dict(raw, attrs={"arg_1": "-1", "arg_2": bound})
      for bound in (
        "-inf",
        "+inf",
        "Infinity",
        "nan",
        "1e999",
        "false",
        "65536",
        "-2",
        "null",
        "[1]",
      )
    ]
    + [dict(raw, attrs={"arg_1": "0"}), dict(raw, outputs=[dict(raw["outputs"][0], shape=[1, 3])])],
  )
  node.op = "aten.div_.Tensor"
  node.attrs = {"arg_1": "2"}
  node.inputs[0].role = "weight"
  assert audit([("control", graph)])["nodes"]["weight_update"] == 1
  node.inputs[0].role = "activation"
  assert audit([("control", graph)])["nodes"]["arithmetic_gap"] == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_square_and_inplace_residual(dtype):
  class Residual(torch.nn.Module):
    def forward(self, x, w):
      product = x @ w
      return product.add_(x.square()), product

  x = torch.arange(6, dtype=dtype).reshape(2, 3)
  w = torch.eye(3, dtype=dtype)
  result, alias = Residual()(x, w)
  assert result.data_ptr() == alias.data_ptr()
  torch.testing.assert_close(result, x + x * x)
  graph = trace_nn_module(
    Residual(), (x.to("meta"), w.to("meta")), model_id="residual", granularity="aten"
  )
  square = next(n for n in graph.nodes if n.op == "aten.square.default")
  add = next(n for n in graph.nodes if n.op == "aten.add_.Tensor")
  square.repeat_count = add.repeat_count = 3
  work = verify.operator_work(graph)
  assert [r["traced_flops"] for r in work["rows"]] == [6, 6]
  assert work["expanded_subtotal"] == 36 and not work["expanded_other"]
  assert not verify.elementwise_flops(graph)["rows"]
  add.flops = 6
  assert verify.operator_work(graph)["counts"]["already_counted"] == 1
  add.flops = 0
  dest, other = add.inputs
  for field, bad in (
    ("role", "weight"),
    ("role", "buffer"),
    ("weight_id", "w"),
    ("source_node_id", None),
  ):
    old = getattr(dest, field)
    setattr(dest, field, bad)
    assert verify.operator_work(graph)["rows"][-1]["status"] == "unknown"
    setattr(dest, field, old)
  producer = next(n for n in graph.nodes if n.id == dest.source_node_id)
  old_op, producer.op = producer.op, "aten.expand.default"
  assert verify.operator_work(graph)["rows"][-1]["status"] == "unknown"
  producer.op = old_op
  other.shape = [2, 2, 3]
  add.outputs[0].shape = [2, 2, 3]
  assert verify.operator_work(graph)["rows"][-1]["status"] == "unknown"
  raw = square.model_dump()
  assert_unknown(
    graph,
    [
      dict(raw, attrs={"arg_1": "3"}),
      dict(raw, outputs=[dict(raw["outputs"][0], dtype="float16")]),
      dict(raw, inputs=[dict(raw["inputs"][0], dtype="bool")]),
    ],
  )


def test_softplus_requires_a_bound_operand():
  class Rates(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.rate = torch.nn.Parameter(torch.ones(3, device="meta"))

    def forward(self, x):
      return torch.nn.functional.softplus(x), torch.nn.functional.softplus(self.rate)

  graph = trace_nn_module(
    Rates(), (torch.empty(4, device="meta"),), model_id="rates", granularity="aten"
  )
  sites = [node for node in graph.nodes if node.op == "aten.softplus.default"]
  dynamic = next(node for node in sites if node.inputs[0].role == "activation")
  fixed = next(node for node in sites if node.inputs[0].role == "weight")

  def check(missing=None):
    report = verify.operator_work(graph)
    assert report["expanded_other"] == {
      "comparisons": sum(n.inputs[0].shape[0] for n in sites if n is not missing)
    }
    for row in report["rows"]:
      if missing is not None and row["node_id"] == missing.id:
        assert row["reason"] == "unverified_softplus_input"
        assert "softplus_bounds" not in row
      else:
        assert row["reason"] == "data_dependent_softplus"

  check()
  edge = next(e for e in graph.edges if e.dst_node == dynamic.id)
  graph.edges.remove(edge)
  check(dynamic)
  graph.edges.extend([edge, edge])
  check(dynamic)
  graph.edges.pop()
  edge.shape = [3]
  check(dynamic)
  edge.shape = [4]
  original = edge.src_node
  dynamic.inputs[0].source_node_id = edge.src_node = dynamic.id
  check(dynamic)
  dynamic.inputs[0].source_node_id = edge.src_node = original
  weight = graph.weights.pop()
  check(fixed)
  graph.weights.append(weight)
  check()


@pytest.mark.parametrize("beta,threshold", [(1.0, 20.0), (2.0, 2.0)])
def test_softplus_unknown_branch_work(beta, threshold):
  import math

  class Softplus(torch.nn.Module):
    def forward(self, x):
      return torch.nn.functional.softplus(x, beta=beta, threshold=threshold)

  edge = threshold / beta
  values = [edge - 1, edge, edge + 1]
  x = torch.tensor(values, dtype=torch.float64)
  y = Softplus()(x)
  # Equality stays on the nonlinear side. The last element takes the identity branch.
  assert y[1] > edge and y[2] == x[2]
  expected = [math.log1p(math.exp(beta * v)) / beta for v in values[:2]] + [values[2]]
  torch.testing.assert_close(y, torch.tensor(expected, dtype=x.dtype), atol=1e-14, rtol=0)
  graph = trace_nn_module(Softplus(), (x.to("meta"),), model_id="softplus", granularity="aten")
  node = next(n for n in graph.nodes if n.op == "aten.softplus.default")
  node.repeat_count = 4
  work = verify.operator_work(graph)
  (row,) = work["rows"]
  assert row["status"] == "unknown" and row["reason"] == "data_dependent_softplus"
  assert row["traced_flops"] is row["expanded_flops"] is None
  assert work["traced_other"] == {"comparisons": 3}
  assert work["expanded_other"] == {"comparisons": 12}
  for name, n in (("traced", 3), ("expanded", 12)):
    bounds = row["softplus_bounds"][name]
    assert bounds["exp"] == bounds["log1p"] == [0, n]
    assert bounds["scalar_flops"] == ([0, 0] if beta == 1 else [n, 2 * n])
    for offset, count in ((2, 0), (0, 2), (-2, 3)):
      inputs = x + offset
      outputs = Softplus()(inputs)
      nonlinear = int((outputs != inputs).sum()) * (n // 3)
      assert nonlinear == count * (n // 3)
      flops = 0 if beta == 1 else n + nonlinear
      assert bounds["scalar_flops"][0] <= flops <= bounds["scalar_flops"][1]
  census = audit([("control", graph), ("second", graph)])
  assert census["nodes"]["arithmetic_gap"] == 2
  assert census["conditional"]["softplus"] == {
    "nodes": 2,
    "expanded_nodes": 8,
    "scalar_flops": [0, 0] if beta == 1 else [24, 48],
    "exp": [0, 24],
    "log1p": [0, 24],
  }
  node.flops = 3
  with pytest.raises(ValueError, match="conditional"):
    audit([("wrong", graph)])
  node.flops = 0
  original = node.attrs.copy()
  node.attrs["arg_1"] = "0"
  assert not audit([("invalid", graph)])["conditional"]
  node.attrs = original
  raw = node.model_dump()
  assert_unknown(
    graph,
    [
      dict(raw, attrs={"arg_1": "0"}),
      dict(raw, repeat_count=0),
      {k: v for k, v in raw.items() if k != "attrs"},
      dict(raw, attrs={"arg_1": "true"}),
      dict(raw, attrs={"arg_2": "1e999"}),
      dict(raw, attrs={"arg_3": "4"}),
      dict(raw, outputs=[dict(raw["outputs"][0], shape=[4])]),
      dict(raw, inputs=[dict(raw["inputs"][0], dtype="int64")]),
    ],
  )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_addmm_and_pool_work(dtype):
  from torch.utils.flop_counter import FlopCounterMode

  class Project(torch.nn.Module):
    def forward(self, bias, x, w, audio):
      return torch.addmm(bias, x, w), torch.nn.functional.avg_pool1d(audio, 2, 2)

  args = tuple(
    torch.arange(n, dtype=dtype).view(shape)
    for n, shape in [(5, (5,)), (6, (2, 3)), (15, (3, 5)), (24, (2, 3, 4))]
  )
  bias, x, w, audio = args
  with FlopCounterMode(display=False) as counter:
    matrix, pooled = Project()(*args)
  assert counter.get_total_flops() == 60
  torch.testing.assert_close(matrix, x @ w + bias)
  torch.testing.assert_close(pooled, (audio[:, :, ::2] + audio[:, :, 1::2]) / 2)
  graph = trace_nn_module(
    Project(), tuple(t.to("meta") for t in args), model_id="addmm", granularity="aten"
  )
  nodes = [n for n in graph.nodes if n.kind == "op"]
  add, pool = nodes
  assert add.flops == 60 and pool.flops == 0
  add.repeat_count = 4
  report = verify.operator_work(graph)
  assert [r["traced_flops"] for r in report["rows"]] == [10, 24]
  assert report["expanded_subtotal"] == 64 and graph.summary.full_flops == 60
  a, p = (node.model_dump() for node in nodes)
  # A different window and stride can preserve the output length while changing the work.
  pool.attrs = {"arg_1": "[3]", "arg_2": "[1]"}
  assert verify.operator_work(graph)["expanded_subtotal"] == 76
  assert_unknown(
    graph,
    [
      dict(a, flops=70),
      dict(a, flops=0),
      dict(a, attrs={"beta": "0"}),
      dict(a, attrs={"alpha": "2"}),
      dict(a, inputs=a["inputs"][1:]),
      dict(a, inputs=[dict(a["inputs"][0], shape=[1, 5]), *a["inputs"][1:]]),
      dict(a, inputs=[a["inputs"][0], a["inputs"][2], a["inputs"][1]]),
      dict(p, attrs={**p["attrs"], "arg_3": "[1]"}),
      dict(p, attrs={"arg_1": "[0]"}),
      dict(p, attrs={"arg_1": "[4]", "arg_2": "[1]"}),
      {k: v for k, v in p.items() if k != "attrs"},
    ],
  )


@pytest.mark.parametrize("gather", [True, False])
def test_routing_division(gather):
  class Route(torch.nn.Module):
    def forward(self, x):
      values, ids = x.topk(2, dim=-1)
      scores = x.gather(1, ids) if gather else values
      return scores.div_(scores.sum(-1, keepdim=True))

  scores = torch.tensor([[1.0, 3.0, 2.0], [2.0, 1.0, 5.0]])
  torch.testing.assert_close(Route()(scores), torch.tensor([[3 / 5, 2 / 5], [5 / 7, 2 / 7]]))
  graph = trace_nn_module(Route(), (scores.to("meta"),), model_id="route", granularity="aten")
  op = next(n for n in graph.nodes if n.op == "aten.div_.Tensor")
  op.repeat_count = 3
  assert verify.operator_work(graph)["expanded_subtotal"] == 14
  target = op.inputs[0]
  for key, bad in (
    ("source_output_index", 1),
    ("source_node_id", None),
    ("role", "weight"),
    ("shape", [2, 1]),
  ):
    old = getattr(target, key)
    setattr(target, key, bad)
    assert verify.operator_work(graph)["counts"]["unknown"] == 1
    setattr(target, key, old)


def test_rotary_complex_work():
  class Rotate(torch.nn.Module):
    def forward(self, r, angle, x):
      phase = torch.polar(r, angle)
      return x * (phase * 1.25)

  r = torch.tensor([0.5, 1.5, 2.0])
  a = torch.tensor([-0.5, 0.0, 0.2])
  x = torch.complex(torch.arange(6.0).reshape(2, 3), torch.ones(2, 3))
  c, s = r * a.cos() * 1.25, r * a.sin() * 1.25
  ref = torch.complex(x.real * c - x.imag * s, x.imag * c + x.real * s)
  torch.testing.assert_close(Rotate()(r, a, x), ref)
  graph = trace_nn_module(
    Rotate(), tuple(t.to("meta") for t in (r, a, x)), model_id="rotate", granularity="aten"
  )
  report = verify.operator_work(graph)
  assert [row["traced_flops"] for row in report["rows"]] == [6, 6, 36]
  assert report["expanded_other"] == {"sin": 3, "cos": 3}
  polar, scale, mul = [n.model_dump() for n in graph.nodes if n.kind == "op"]
  assert_unknown(
    graph,
    [
      dict(polar, inputs=polar["inputs"][:1]),
      dict(polar, outputs=[dict(polar["outputs"][0], dtype="complex128")]),
      dict(scale, attrs={}),
      dict(scale, attrs={"arg_1": "false"}),
      dict(mul, inputs=[dict(mul["inputs"][0], dtype="float32"), mul["inputs"][1]]),
      dict(mul, outputs=[dict(mul["outputs"][0], shape=[3])]),
    ],
  )


def test_recurrent_and_router_work():
  class Ops(torch.nn.Module):
    def forward(self, x, y):
      return (
        1 - x,
        torch.maximum(x, y),
        torch.max(x, -1),
        x.abs(),
        x.sign(),
        x.clamp_min(0.5),
        x.reciprocal(),
        2.0**x,
        torch.pow(x, y),
      )

  x = torch.tensor([[1.0, 2.0, 3.0], [-3.0, -1.0, -2.0]])
  y = torch.tensor([1.0, 0.0, 2.0])
  rev, peak, (maxima, indices), absolute, sign, lower, inverse, pow2, powers = Ops()(x, y)
  torch.testing.assert_close(rev + x, torch.ones_like(x))
  torch.testing.assert_close(peak, torch.where(x > y, x, y))
  assert maxima.tolist() == [3, -1] and indices.tolist() == [2, 1]
  torch.testing.assert_close(sign * absolute, x)
  torch.testing.assert_close(lower, torch.where(x < 0.5, 0.5, x))
  torch.testing.assert_close(inverse * x, torch.ones_like(x))
  torch.testing.assert_close(pow2, torch.exp2(x))
  torch.testing.assert_close(powers, torch.stack((x[:, 0], torch.ones(2), x[:, 2].square()), 1))
  graph = trace_nn_module(
    Ops(), (x.to("meta"), y.to("meta")), model_id="comparisons", granularity="aten"
  )
  report = verify.operator_work(graph)
  assert report["counts"]["counted"] == 9
  assert report["expanded_subtotal"] == 12
  assert report["expanded_other"] == {"comparisons": 16, "abs": 6, "sign": 6, "pow": 12}
  nodes = [n.model_dump() for n in graph.nodes if n.kind == "op"]
  reverse, maximum, reduce = nodes[:3]
  assert_unknown(
    graph,
    [
      dict(reverse, attrs={}),
      dict(reverse, attrs={"arg_1": "1", "alpha": "2"}),
      dict(maximum, inputs=maximum["inputs"][:1]),
      dict(reduce, outputs=reduce["outputs"][:1]),
      dict(reduce, outputs=[reduce["outputs"][0], dict(reduce["outputs"][1], dtype="float32")]),
      dict(reduce, attrs={"arg_1": "2"}),
      dict(nodes[-2], attrs={"arg_0": "inf"}),
      *(dict(node, outputs=[dict(node["outputs"][0], shape=[1])]) for node in nodes),
    ],
  )
