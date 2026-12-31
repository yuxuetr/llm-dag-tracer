"""Synthetic V3.2 decoder checks against independent FP64 prefixes."""

from contextlib import ExitStack, contextmanager

import attention_numerics as a
import pytest
import test_yarn_numerics as yarn
import torch
from recurrent_numerics import NumericalConflict, rms
from test_attention_numerics import YARN_SPARSE, use_rounded_phases
from torch.overrides import TorchFunctionMode

pinned_yarn = yarn.pinned_yarn


def sparse_inputs(pinned, seed, budget):
  assert (pinned.index_n_heads, pinned.index_head_dim, pinned.index_topk) == (64, 128, 2048)
  model, weights, ids, grid = yarn.wide_decoder(pinned, seed, index_topk=budget)
  positions = torch.tensor([tuple(range(163830, 163840)), YARN_SPARSE])
  mask = torch.tensor([[1, 0, 0, 1, 1, 1, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1, 1, 1, 1]])
  return model, weights, ids, grid, positions, mask


@contextmanager
def observe_index(model):
  scores, columns = [], []

  class IndexScores(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
      if func is torch.Tensor.topk:
        scores.append(args[0].clone())
      return func(*args, **(kwargs or {}))

  with ExitStack() as stack:
    for layer in model.model.layers:
      stack.enter_context(
        layer.self_attn.indexer.register_forward_hook(
          lambda module, args, out: columns.append(out.clone())
        )
      )
    with IndexScores():
      yield scores, columns


def check_selection(name, actual, selected, scores, visible, budget):
  if actual is None or selected is None:
    raise ValueError(f"{name}: missing selection")
  if (
    actual.dtype != torch.float32
    or actual.shape != scores.shape
    or not torch.allclose(actual.double(), scores, atol=2e-6, rtol=2e-5)
  ):
    raise NumericalConflict(f"{name}.scores")
  expected = torch.arange(visible.size(-1)).expand_as(visible).masked_fill(~visible, -1)
  expected = expected.sort(descending=True).values
  expected = torch.nn.functional.pad(expected, (0, budget - expected.size(-1)), value=-1)
  if selected.dtype != torch.int32 or not torch.equal(
    selected.sort(descending=True).values, expected
  ):
    raise NumericalConflict(f"{name}.columns")


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("seed", [789, 790])
@torch.no_grad()
def test_sparse_indexer(pinned_yarn, seed, monkeypatch):
  model, weights, ids, grid, pos, mask = sparse_inputs(pinned_yarn, seed, 3)
  use_rounded_phases(monkeypatch, grid)
  layer = weights.model.layers[0]
  x = rms(weights.model.embed_tokens.weight[ids], weights.config.rms_norm_eps)
  x = x * layer.input_layernorm.weight
  target, scores, visible = a.indexed_selection(layer.self_attn, weights.config, x, pos, mask)
  assert scores.dtype == target.dtype == torch.float64
  assert visible[:, -1].sum(1).tolist() == [3, 3]
  with observe_index(model) as (calls, columns):
    out = model(ids, attention_mask=mask, position_ids=pos, use_cache=True)
  assert len(calls) == len(columns) == 2
  keys = out.cache.layers[0].compressed_states["indexer"]
  a.compare("indexer_0", keys, target)

  def check(actual=calls[0], selected=columns[0]):
    check_selection("index_0", actual, selected, scores, visible, 3)

  check()
  with pytest.raises(ValueError, match="missing"):
    check(None)
  with pytest.raises(ValueError, match="missing"):
    check(selected=None)
  for value in (float("nan"), float("inf"), 0.5):
    changed = calls[0].clone()
    changed[0, -1, 0] = value
    with pytest.raises(NumericalConflict, match="scores"):
      check(changed)
  with pytest.raises(NumericalConflict, match="scores"):
    check(calls[0].masked_fill(scores.isneginf(), 0))
  with pytest.raises(NumericalConflict, match="columns"):
    check(selected=columns[0].flip(0))
  check()
  selector = getattr(layer.self_attn.indexer, "selector", layer.self_attn.indexer)
  selector.weights_proj.weight.zero_()
  with pytest.raises(ValueError, match="ambiguous"):
    a.indexed_selection(layer.self_attn, weights.config, x, pos, mask)


def check_outputs(stage, observed, expected, mask):
  for name in (*a.cache_states(expected), "logits", "probabilities_0", "probabilities_1"):
    field = f"{stage}.{name}"
    actual = observed.get(name)
    if name.startswith("indexer_"):
      # Unlike the MLA states, compact keys occupy a contiguous prefix of each row.
      a.compare(field, actual, expected[name])
    else:
      a.compare_tokens(field, actual, expected[name], mask, torch.float32)
    if name.startswith("probabilities_"):
      visible = expected[f"visible_{name[-1]}"][:, None].expand_as(actual)
      valid = mask[:, -actual.size(2) :].bool()
      if not torch.equal((actual != 0).transpose(1, 2)[valid], visible.transpose(1, 2)[valid]):
        raise NumericalConflict(f"{field}: wrong visible keys")


def eager_step(model, cache, history, tokens, positions, mask, expected):
  stage = f"prefix.{mask.size(1)}"
  with observe_index(model) as (calls, columns):
    out = model(
      tokens,
      cache=cache,
      position_ids=positions,
      attention_mask=mask,
      use_cache=True,
      output_attentions=True,
    )
  assert out.cache is cache and len(out.attentions) == len(cache.layers) == 2
  assert len(calls) == len(columns) == 2, f"{stage}: missing or repeated indexer"
  observed = {"logits": out.logits}
  for i, layer in enumerate(cache.layers):
    check_selection(
      f"{stage}.index_{i}",
      calls[i],
      columns[i],
      expected[f"index_scores_{i}"],
      expected[f"visible_{i}"],
      model.config.index_topk,
    )
    observed[f"kv_latent_{i}"] = layer.keys
    observed[f"k_rope_{i}"] = layer.values
    observed[f"indexer_{i}"] = layer.compressed_states["indexer"]
    observed[f"probabilities_{i}"] = out.attentions[i]
  cache.check_chunk(stage, history, observed, tokens.size(1), 2)
  check_outputs(stage, observed, expected, mask)
  return {k: t.clone() for k, t in a.cache_states(observed).items()}, observed


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("budget", [3, 2048])
@pytest.mark.parametrize("seed", [789, 790])
@torch.no_grad()
def test_sparse_prefix(pinned_yarn, budget, seed, monkeypatch):
  model, weights, ids, grid, pos, mask = sparse_inputs(pinned_yarn, seed, budget)
  use_rounded_phases(monkeypatch, grid)
  cache = a.ObservedCache(model.config)
  history = {}
  start = 0
  for end in (3, 5, 8, 9, 10):
    prefix = mask[:, :end].contiguous()
    expected = a.reference(weights, ids[:, :end], prefix, pos[:, :end], start)
    history, observed = eager_step(
      model, cache, history, ids[:, start:end], pos[:, start:end], prefix, expected
    )
    if end == 10:
      count = [3, 3] if budget == 3 else [8, 7]
      for i in range(2):
        assert expected[f"visible_{i}"].sum(-1).flatten().tolist() == count
    start = end

  assert len(history) == 6
  for name, original in observed.items():
    changed = original.clone()
    changed[0, ..., -1, 0] += 1
    with pytest.raises(NumericalConflict, match=name):
      check_outputs("final", {**observed, name: changed}, expected, mask)
    with pytest.raises(ValueError, match=name):
      check_outputs("final", {**observed, name: None}, expected, mask)
  check_outputs("final", observed, expected, mask)
