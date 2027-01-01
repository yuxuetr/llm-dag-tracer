"""Synthetic V3.2 decoder checks against independent FP64 prefixes."""

import math
from contextlib import ExitStack, contextmanager, nullcontext

import attention_numerics as a
import pytest
import test_yarn_numerics as yarn
import torch
from recurrent_numerics import NumericalConflict, rms
from test_attention_numerics import YARN_SPARSE, use_rounded_phases
from torch.overrides import TorchFunctionMode

pinned_yarn = yarn.pinned_yarn


def sparse_inputs(pinned, seed, budget, dtype=torch.float32, cast=False):
  assert (pinned.index_n_heads, pinned.index_head_dim, pinned.index_topk) == (64, 128, 2048)
  model, weights, ids, grid = yarn.wide_decoder(pinned, seed, dtype, cast, index_topk=budget)
  positions = torch.tensor([tuple(range(163830, 163840)), YARN_SPARSE])
  mask = torch.tensor([[1, 0, 0, 1, 1, 1, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1, 1, 1, 1]])
  return model, weights, ids, grid, positions, mask


@contextmanager
def observe_index(model):
  scores, columns = [], []
  active = False

  def begin(module, args):
    nonlocal active
    active = True

  def finish(module, args, out):
    nonlocal active
    active = False
    columns.append(out.clone())

  class IndexScores(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
      if active and func is torch.Tensor.topk:
        scores.append(args[0].clone())
      return func(*args, **(kwargs or {}))

  with ExitStack() as stack:
    for layer in model.model.layers:
      indexer = layer.self_attn.indexer
      stack.enter_context(indexer.register_forward_pre_hook(begin))
      stack.enter_context(indexer.register_forward_hook(finish))
    with IndexScores():
      yield scores, columns


def check_scores(name, actual, scores):
  if (
    actual.dtype != torch.float32
    or actual.shape != scores.shape
    or not torch.allclose(actual.double(), scores, atol=2e-6, rtol=2e-5)
  ):
    raise NumericalConflict(f"{name}.scores")


def check_selection(name, actual, selected, scores, visible, budget):
  if actual is None or selected is None:
    raise ValueError(f"{name}: missing selection")
  check_scores(name, actual, scores)
  check_columns(name, selected, visible, budget)


def check_columns(name, selected, visible, budget):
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


def check_outputs(stage, observed, expected, mask, *, export=False):
  probabilities = () if export else ("probabilities_0", "probabilities_1")
  mixture = ()
  if not export and "expert_ids_1" in expected:
    mixture = (
      "router_logits_1",
      "expert_ids_1",
      "expert_weights_1",
      "shared_1",
      "routed_1",
      "moe_1",
    )
    if "dispatch" not in observed:
      raise ValueError(f"{stage}: missing expert dispatch")
  for name in (*a.cache_states(expected), "logits", *probabilities, *mixture):
    field = f"{stage}.{name}"
    actual = observed.get(name)
    if name.startswith("indexer_"):
      # Unlike the MLA states, compact keys occupy a contiguous prefix of each row.
      a.compare(field, actual, expected[name])
      for row, length in enumerate(mask.sum(1).tolist()):
        if actual[row, length:].count_nonzero():
          raise NumericalConflict(f"{field}: nonzero unused index slots")
    else:
      a.compare_tokens(field, actual, expected[name], mask, torch.float32)
    if name.startswith("probabilities_"):
      visible = expected[f"visible_{name[-1]}"][:, None].expand_as(actual)
      valid = mask[:, -actual.size(2) :].bool()
      if not torch.equal((actual != 0).transpose(1, 2)[valid], visible.transpose(1, 2)[valid]):
        raise NumericalConflict(f"{field}: wrong visible keys")


class IndexedCache(a.ObservedCache):
  """Check V3.2 compact writes separately from the physical MLA slots."""

  def __init__(self, config):
    super().__init__(config)
    self.index_writes = []

  def update_compressed_states(
    self, states, layer_idx, attention_mask, query_length, *args, **kwargs
  ):
    # Each row appends at its prior valid count. The two masks need not agree.
    offsets = attention_mask[:, -query_length - 1].tolist()
    incoming = states.clone()
    read = super().update_compressed_states(
      states, layer_idx, attention_mask, query_length, *args, **kwargs
    )
    self.index_writes.append((layer_idx, offsets, incoming, read.clone()))
    return read

  def check_chunk(self, stage, history, observed, count, layers):
    super().check_chunk(stage, history, observed, count, layers)
    if [i for i, *_ in self.index_writes] != list(range(layers)):
      raise NumericalConflict(f"{stage}: missing or reordered compact write")
    for i, offsets, incoming, read in self.index_writes:
      name = f"indexer_{i}"
      prior = history.get(name)
      past = prior.size(1) if prior is not None else 0
      expected = incoming.new_zeros(incoming.size(0), past + count, incoming.size(-1))
      for row, start in enumerate(offsets):
        if start:
          assert prior is not None
          expected[row, :start] = prior[row, :start]
        expected[row, start : start + count] = incoming[row]
      for role, value in (("read", read), ("write", observed[name])):
        if value.dtype != expected.dtype or not torch.equal(value, expected):
          raise NumericalConflict(f"{stage}.{name}: changed compact {role}")
    self.index_writes.clear()


def read_states(cache):
  observed = {}
  for i, layer in enumerate(cache.layers):
    observed[f"kv_latent_{i}"] = layer.keys
    observed[f"k_rope_{i}"] = layer.values
    observed[f"indexer_{i}"] = layer.compressed_states["indexer"]
  return observed


def eager_step(model, cache, history, tokens, positions, mask, expected):
  stage = f"prefix.{mask.size(1)}"
  observed = {}
  with ExitStack() as stack, observe_index(model) as (calls, columns):
    if "expert_ids_1" in expected:
      a.observe_mixture(stack, model.model.layers[1].mlp, tokens, observed)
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
  observed.update(logits=out.logits, **read_states(cache))
  for i in range(2):
    check_selection(
      f"{stage}.index_{i}",
      calls[i],
      columns[i],
      expected[f"index_scores_{i}"],
      expected[f"visible_{i}"],
      model.config.index_topk,
    )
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
  cache = IndexedCache(model.config)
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


class IndexAttention(a.ExportAttention):
  """Observe compact keys at the two supported V3.2 scoring operators."""

  def __init__(self, *, routed_layer=None):
    super().__init__()
    self.mixture = a.ExportMixture(layer=routed_layer) if routed_layer is not None else None
    self.keys = []
    self.scores = []
    self.ranks = []

  def __torch_function__(self, func, types, args=(), kwargs=None):
    out = super().__torch_function__(func, types, args, kwargs)
    aten = torch.ops.aten
    if func is aten.matmul.default and args[0].size(-1) == 128 and not a.is_fake(out):
      self.keys.append(args[1].squeeze(1).transpose(-1, -2).clone())
    if func is aten.einsum.default and args[0] == "bqhd,bkd->bqhk" and not a.is_fake(out):
      self.keys.append(args[1][1].clone())
    # The next layer reads its compact keys before ranking. Its topk belongs to the indexer.
    if self.mixture is not None and len(self.calls) == len(self.keys) == self.mixture.layer + 1:
      self.mixture.observe(func, args, out)
    elif func is aten.topk.default and not a.is_fake(args[0]):
      self.scores.append(args[0].clone())
      self.ranks.append(out[1].clone())
    return out

  def physical_columns(self, stage, i, mask, *, budget=3):
    rank = self.ranks[i]
    batch, end = mask.shape
    width = min(budget, end)
    # Observe raw topk before V3.2 discards masked scores and pads to the budget.
    # Derive the compact support from the prefix independently of the score checks.
    count = mask.sum(-1) * mask[:, -1]
    if (
      rank.dtype != torch.long
      or rank.shape != (batch, 1, width)
      or (rank < 0).any()
      or (rank >= end).any()
      or (rank.sort().values.diff(dim=-1) == 0).any()
    ):
      raise NumericalConflict(f"{stage}.indexer_{i}: invalid rank")
    keep = rank < count[:, None, None]
    if not torch.equal(keep[:, 0].sum(-1), count.clamp_max(budget)):
      raise NumericalConflict(f"{stage}.indexer_{i}: invalid rank")
    physical = torch.arange(end).expand_as(mask).masked_fill(~mask.bool(), end).sort().values
    columns = physical[:, None].gather(-1, rank).int().masked_fill(~keep, -1)
    return torch.nn.functional.pad(columns, (0, budget - width), value=-1)

  def check_step(self, stage, history, results, expected, mask, *, block=None):
    if len(self.keys) != 2 or len(self.scores) != 2 or len(self.ranks) != 2:
      raise ValueError(f"{stage}: missing or repeated index reads")
    states = {
      name: results[f"present_{name}"]
      for name in a.cache_states(expected)
      if f"present_{name}" in results
    }
    check_outputs(stage, {**states, "logits": results.get("logits")}, expected, mask, export=True)
    self.errors(stage, expected, mask, torch.float32, 2, gain=1 + 0.1 * math.log(40))
    self.check_cache(stage, history, results)
    for i, read in enumerate(self.keys):
      name = f"indexer_{i}"
      if self.mixture is not None:
        check_selection(
          f"{stage}.{name}",
          self.scores[i],
          self.physical_columns(stage, i, mask),
          expected[f"index_scores_{i}"],
          expected[f"visible_{i}"],
          3,
        )
      else:
        check_scores(f"{stage}.{name}", self.scores[i], expected[f"index_scores_{i}"])
      if read.dtype != torch.float32 or not torch.equal(read, states[name]):
        raise NumericalConflict(f"{stage}.{name}: wrong index read")
      for row, length in enumerate(mask[:, :-1].sum(1).tolist()):
        if not torch.equal(read[row, :length], history[name][row, :length]):
          raise NumericalConflict(f"{stage}.{name}: changed compact history")
    if "expert_ids_0" in expected or "expert_ids_1" in expected:
      if self.mixture is None or block is None:
        raise ValueError(f"{stage}: missing expert dispatch")
      self.mixture.errors(stage, block, expected, mask, torch.float32)
    return states


def replay_indexed(case, model, stage, tokens, positions, prefix, grid, history):
  prepared = a.prepare_export(case, model, stage, tokens.size(0), 3, prefix.size(1) - 1)
  torch.testing.assert_close(
    prepared.wrapper.get_buffer("m.model.rotary_emb.inv_freq"), grid, rtol=0, atol=0
  )
  inputs = {
    "input_ids": tokens,
    "attention_mask": prefix,
    "position_ids": positions,
    **{f"past_{k}": v for k, v in history.items()},
  }
  layer = model.config.mlp_layer_types.index("sparse") if case in a.ROUTED_INDEX else None
  with IndexAttention(routed_layer=layer) as attention:
    outputs = a.replay_program(prepared, inputs, stage, 128)
  results = dict(zip(prepared.output_names, outputs, strict=True))
  assert len(results) == len(outputs) == 7
  return attention, results


def export_step(case, model, stage, tokens, positions, prefix, grid, history, expected):
  attention, results = replay_indexed(case, model, stage, tokens, positions, prefix, grid, history)
  present = attention.check_step(stage, history, results, expected, prefix)
  return present, attention, results


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize(
  "budget,case", [(3, "mla_sparse_yarn_wide"), (2048, "mla_index_yarn_wide")]
)
@pytest.mark.parametrize("seed", [789, 790])
@torch.no_grad()
def test_sparse_export(pinned_yarn, budget, case, seed, monkeypatch):
  model, weights, ids, grid, pos, mask = sparse_inputs(pinned_yarn, seed, budget)
  use_rounded_phases(monkeypatch, grid)
  cache = IndexedCache(model.config)
  history = {}
  start = 0
  for end in (3, 5, 8):
    prefix = mask[:, :end].contiguous()
    expected = a.reference(weights, ids[:, :end], prefix, pos[:, :end], start)
    history, _ = eager_step(
      model, cache, history, ids[:, start:end], pos[:, start:end], prefix, expected
    )
    start = end

  for end in (9, 10):
    stage = f"decode.{end - 8}"
    prefix = mask[:, :end].contiguous()
    expected = a.reference(weights, ids[:, :end], prefix, pos[:, :end], end - 1, include_sdpa=True)
    present, attention, results = export_step(
      case,
      model,
      stage,
      ids[:, end - 1 : end],
      pos[:, end - 1 : end],
      prefix,
      grid,
      history,
      expected,
    )
    if end == 9:
      history = present

  def check(values=results):
    attention.check_step(stage, history, values, expected, prefix)

  for name in history:
    port = f"present_{name}"
    with pytest.raises(ValueError, match=name):
      check({k: v for k, v in results.items() if k != port})
    with pytest.raises(NumericalConflict, match=name):
      check({**results, port: results[port].flip(0)})
  read = attention.keys[-1]
  read[0, -1, 0] = 1e-8
  with pytest.raises(NumericalConflict, match="indexer_1.*unused"):
    check({**results, "present_indexer_1": read})
  read[0, -1, 0] = 0
  old = history["indexer_1"]
  history["indexer_1"] = old.flip(0)
  with pytest.raises(NumericalConflict, match="indexer_1.*history"):
    check()
  history["indexer_1"] = old
  read = attention.keys.pop()
  with pytest.raises(ValueError, match="index reads"):
    check()
  attention.keys.append(read.flip(0))
  with pytest.raises(NumericalConflict, match="indexer_1"):
    check()
  attention.keys[-1] = read
  args, options, result = attention.calls[1]
  attention.calls[1] = ((*args[:3], ~args[3]), options, result)
  with pytest.raises(NumericalConflict, match="sdpa_1.mask"):
    check()
  attention.calls[1] = (args, options, result)
  check()


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_sparse_export_settings(pinned_yarn, monkeypatch):
  model, *_ = sparse_inputs(pinned_yarn, 789, 3)
  for name in ("index_topk", "index_n_heads", "index_head_dim"):
    for bad in (None, float(getattr(model.config, name))):
      with monkeypatch.context() as patch:
        patch.setitem(vars(model.config), name, bad)
        with pytest.raises(ValueError, match=f"decode.{name}"):
          a.prepare_export("mla_sparse_yarn_wide", model, "decode", 2, 3, 8)
  a.prepare_export("mla_sparse_yarn_wide", model, "decode", 2, 3, 8)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("budget", [3, 2048])
@torch.no_grad()
def test_sparse_score_suffix(pinned_yarn, budget, monkeypatch):
  _, weights, ids, grid, pos, mask = sparse_inputs(pinned_yarn, 789, budget)
  use_rounded_phases(monkeypatch, grid)
  layer = weights.model.layers[0]
  x = rms(weights.model.embed_tokens.weight[ids], weights.config.rms_norm_eps)
  args = (layer.self_attn, weights.config, x * layer.input_layernorm.weight, pos, mask)
  keys, scores, visible = a.indexed_selection(*args)
  for start in (2, 8, 9):
    state, suffix, allowed = a.indexed_selection(*args, start=start)
    torch.testing.assert_close(suffix, scores[:, start:])
    assert torch.equal(state, keys) and torch.equal(allowed, visible)


def released_prefix(pinned_yarn, monkeypatch, dtype=torch.float32, cast=False):
  model, weights, _, grid, _, _ = sparse_inputs(pinned_yarn, 789, 2048, dtype, cast)
  use_rounded_phases(monkeypatch, grid)
  ids, pos, mask, cache, history = released_history(model)
  return model, weights, ids, pos, mask, grid, cache, history


def released_tokens(seed):
  ids = torch.randint(2, 127, (1, 2049), generator=torch.Generator().manual_seed(seed))
  pos = torch.arange(163840 - 2049, 163840)[None]
  return ids, pos, torch.ones_like(ids)


def released_history(model, *, observe=None, seed=789):
  ids, pos, mask = released_tokens(seed)
  cache = IndexedCache(model.config)
  history = {}
  # Fill the cache from native chunks without holding all 64 heads' scores at once.
  for start in range(0, 2047, 64):
    end = min(start + 64, 2047)
    tokens = ids[:, start:end]
    with (
      observe_index(model) as (scores, columns),
      observe(end, tokens, mask[:, start:end].bool()) if observe else nullcontext(),
    ):
      out = model(
        tokens,
        cache=cache,
        attention_mask=mask[:, :end],
        position_ids=pos[:, start:end],
        use_cache=True,
        output_attentions=True,
      )
    assert out.cache is cache
    states = read_states(cache)
    stage = f"history.{end}"
    cache.check_chunk(stage, history, states, end - start, 2)
    # Before eviction all physical columns through the current query must be visible.
    if len(scores) != 2 or len(columns) != 2 or out.attentions is None or len(out.attentions) != 2:
      raise ValueError(f"{stage}: missing index observations")
    visible = torch.arange(end) <= torch.arange(start, end)[None, :, None]
    for i in (0, 1):
      field = f"{stage}.indexer_{i}"
      actual, probability = scores[i], out.attentions[i]
      if actual is None or columns[i] is None or probability is None:
        raise ValueError(f"{field}: missing index observations")
      if (
        actual.dtype != torch.float32
        or actual.shape != visible.shape
        or not actual[visible].isfinite().all()
        or not actual[~visible].isneginf().all()
      ):
        raise NumericalConflict(f"{field}.scores")
      check_columns(field, columns[i], visible, model.config.index_topk)
      if (
        probability.dtype != model.dtype
        or not probability.isfinite().all()
        or (probability < 0).any()
        or not torch.equal(probability > 0, visible[:, None].expand(-1, 4, -1, -1))
      ):
        raise NumericalConflict(f"{field}.support")
      name = f"indexer_{i}"
      keys = states[name]
      if keys.shape != (1, end, 128) or keys.dtype != model.dtype:
        raise NumericalConflict(f"history.{end}.{name}: wrong compact state")
      if start and not torch.equal(keys[:, :start], history[name]):
        raise NumericalConflict(f"history.{end}.{name}: changed compact history")
    history = {key: value.clone() for key, value in states.items()}
  return ids, pos, mask, cache, history


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_sparse_released_budget(pinned_yarn, monkeypatch):
  model, weights, ids, pos, mask, grid, cache, history = released_prefix(pinned_yarn, monkeypatch)
  exported = history
  for end in (2048, 2049):
    stage = f"budget.{end}"
    prefix = mask[:, :end]
    expected = a.reference(weights, ids[:, :end], prefix, pos[:, :end], end - 1, include_sdpa=True)
    for i in (0, 1):
      scores = expected[f"index_scores_{i}"]
      visible = expected[f"visible_{i}"]
      assert scores.shape == (1, 1, end) and scores.isfinite().all()
      assert visible.sum() == 2048
      if end == 2049:
        assert (~visible).nonzero()[0, -1] == scores.argmin()
    tokens, positions = ids[:, end - 1 : end], pos[:, end - 1 : end]
    history, _ = eager_step(model, cache, history, tokens, positions, prefix, expected)
    previous = exported
    exported, attention, results = export_step(
      "mla_index_yarn_wide", model, stage, tokens, positions, prefix, grid, previous, expected
    )

  # Substituting the other layer's mask preserves the count of 2048.
  assert not torch.equal(expected["visible_0"], expected["visible_1"])
  for i in (0, 1):
    args, options, result = attention.calls[i]
    other = attention.calls[1 - i][0][3]
    attention.calls[i] = ((*args[:3], other), options, result)
    with pytest.raises(NumericalConflict, match=f"sdpa_{i}.mask"):
      attention.check_step(stage, previous, results, expected, prefix)
    attention.calls[i] = (args, options, result)
  attention.check_step(stage, previous, results, expected, prefix)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("second,first_dense", [("sparse", 2), ("dense", 1), ("sparse", 1)])
@torch.no_grad()
def test_sparse_mlp_schedule(pinned_yarn, second, first_dense, monkeypatch):
  from copy import deepcopy

  from transformers import AutoModelForCausalLM

  _, _, ids, grid, pos, mask = sparse_inputs(pinned_yarn, 789, 3)
  use_rounded_phases(monkeypatch, grid)
  cfg = a.config("mla_sparse_yarn_wide")
  cfg.first_k_dense_replace = first_dense
  cfg.mlp_layer_types = ["dense", second]
  cfg.n_routed_experts, cfg.n_group, cfg.topk_group = 12, 4, 2
  cfg.num_experts_per_tok, cfg.moe_intermediate_size = 3, 24
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(789)
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").eval()
    if second == "sparse":
      model.model.layers[1].mlp.gate.e_score_correction_bias.uniform_(-0.04, 0.04)
  weights = deepcopy(model).double()
  cache = IndexedCache(model.config)
  history = {}
  start = 0
  for end in (8, 9, 10):
    prefix = mask[:, :end].contiguous()
    expected = a.reference(weights, ids[:, :end], prefix, pos[:, :end], start)
    assert ("expert_ids_1" in expected) == (second == "sparse")
    history, observed = eager_step(
      model, cache, history, ids[:, start:end], pos[:, start:end], prefix, expected
    )
    start = end

  if second == "sparse":
    for role in ("router_logits", "expert_ids", "expert_weights", "shared", "routed", "moe"):
      key = f"{role}_1"
      with pytest.raises(NumericalConflict, match=key):
        check_outputs("final", {**observed, key: observed[key] + 1}, expected, mask)
      with pytest.raises(ValueError, match=key):
        check_outputs("final", {**observed, key: None}, expected, mask)
    with pytest.raises(ValueError, match="dispatch"):
      check_outputs("final", {k: v for k, v in observed.items() if k != "dispatch"}, expected, mask)
    check_outputs("final", observed, expected, mask)
  for invalid in (None, ["dense"], ["dense", "unknown"]):
    with monkeypatch.context() as patch:
      patch.setitem(vars(weights.config), "mlp_layer_types", invalid)
      with pytest.raises(ValueError, match="mlp_layer_types"):
        a.reference(weights, ids, mask, pos, 9)
  a.reference(weights, ids, mask, pos, 9)


def ranking(name, actual, columns, support, scores, visible, mask, budget):
  """Validate the observed selection before comparing it with the FP64 decision."""
  if actual is None or columns is None or support is None:
    raise ValueError(f"{name}: missing selection")
  valid = mask[:, -scores.size(1) :].bool()
  finite = scores.isfinite()
  if (
    actual.dtype != torch.float32
    or actual.shape != scores.shape
    or not actual[finite].isfinite().all()
    or not actual[~finite].isneginf().all()
  ):
    raise NumericalConflict(f"{name}.scores")
  if (
    columns.dtype != torch.int32
    or columns.shape != (*valid.shape, budget)
    or (columns < -1).any()
    or (columns >= mask.size(1)).any()
  ):
    raise NumericalConflict(f"{name}.columns")
  hits = torch.zeros_like(visible, dtype=torch.int32)
  hits.scatter_add_(-1, columns.clamp_min(0).long(), (columns != -1).int())
  chosen = hits.bool()
  if (
    (hits > 1).any()
    or (chosen & ~mask[:, None].bool()).any()
    or not torch.equal(hits.sum(-1), finite.sum(-1).clamp_max(budget))
  ):
    raise NumericalConflict(f"{name}.columns")
  if (
    support.dtype != torch.bool
    or support.shape != (mask.size(0), 4, *visible.shape[1:])
    or not torch.equal(support.transpose(1, 2)[valid], chosen[valid][:, None].expand(-1, 4, -1))
  ):
    raise NumericalConflict(f"{name}.support")

  # Compare every retained score with every rejected one, including contenders
  # outside the original boundary pair. Empty or unfilled rows have no cutoff.
  tied = torch.zeros_like(valid)
  overlap = torch.zeros_like(valid)
  for row, keep in enumerate(mask.bool()):
    n = int(keep.sum())
    measured, target = actual[row, :, :n], scores[row, :, :n]
    picked = chosen[row, :, keep]
    if (picked & ~measured.isfinite()).any():
      raise NumericalConflict(f"{name}.columns")
    if n <= budget:
      continue
    last = measured.masked_fill(~picked, math.inf).amin(-1)
    first = measured.masked_fill(picked, -math.inf).amax(-1)
    if (first > last).any():
      raise NumericalConflict(f"{name}: wrong winner")
    tied[row] = last == first
    preferred = visible[row, :, keep]
    error = (measured - target).abs().masked_fill(~target.isfinite(), 0)
    lower = (target - error).masked_fill(~preferred, math.inf).amin(-1)
    upper = (target + error).masked_fill(preferred, -math.inf).amax(-1)
    overlap[row] = lower <= upper
  return tied, overlap, (chosen != visible).any(-1)


def test_sparse_ranking_faults():
  mask = torch.tensor([[1, 0, 1, 1, 1]])
  scores = torch.tensor([[[8, 5, 4, 1, -math.inf]]], dtype=torch.float64)
  visible = torch.tensor([[[True, False, True, False, False]]])
  ids = torch.tensor([[[0, 2]]], dtype=torch.int32)

  original = scores.float()

  def check(values=original, columns: torch.Tensor | None = ids, support=visible):
    return ranking(
      "index", values, columns, support[:, None].expand(-1, 4, -1, -1), scores, visible, mask, 2
    )

  assert check() == (False, False, False)
  # Moving the lowest candidate down can still make its upper bound overlap.
  moved = scores.float()
  moved[..., 3] = -4
  assert check(moved) == (False, True, False)
  tied = scores.float()
  tied[..., 2] = 5
  other = torch.tensor([[[0, 3]]], dtype=torch.int32)
  swap = visible.clone()
  swap[..., [2, 3]] = torch.tensor([False, True])
  assert check(tied) == (True, True, False)
  assert check(tied, other, swap) == (True, True, True)
  with pytest.raises(NumericalConflict, match="winner"):
    check(scores.float(), other, swap)
  with pytest.raises(NumericalConflict, match="support"):
    check(support=swap)
  for wrong in (0, -1, -2, 1, 5):
    with pytest.raises(NumericalConflict, match="columns"):
      check(columns=ids.masked_fill(ids == 2, wrong))
  for bad in (math.nan, math.inf, -math.inf):
    with pytest.raises(NumericalConflict, match="scores"):
      check(scores.float().masked_fill(scores == 4, bad))
  with pytest.raises(NumericalConflict, match="scores"):
    check(scores.float().clamp_min(0))
  with pytest.raises(ValueError, match="missing"):
    check(columns=None)
  assert check() == (False, False, False)


# Zero-based (layer, row, query, removed physical column, added physical column).
CHANGES = {
  (791, torch.bfloat16, True): [(1, 1, 9, 7, 5)],
  (793, torch.bfloat16, True): [(1, 1, 7, 7, 2)],
  (794, torch.bfloat16, False): [(0, 1, 8, 7, 5), (1, 1, 8, 7, 6)],
  (795, torch.bfloat16, True): [(1, 1, 6, 1, 5)],
  (797, torch.bfloat16, True): [(1, 1, 9, 9, 5)],
  (799, torch.bfloat16, False): [(1, 0, 7, 6, 5)],
  (799, torch.bfloat16, True): [(1, 0, 7, 6, 5)],
  (799, torch.float16, False): [(1, 1, 7, 6, 1)],
}


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype,cast", yarn.LOW_PRECISION)
@pytest.mark.parametrize("seed", range(789, 801))
@torch.no_grad()
def test_sparse_ranking(pinned_yarn, seed, dtype, cast, monkeypatch):
  model, weights, ids, grid, pos, mask = sparse_inputs(pinned_yarn, seed, 3, dtype, cast)
  use_rounded_phases(monkeypatch, grid)
  ref = a.reference(weights, ids, mask, pos, 0)
  changes = []
  logits = None
  for ends in ((10,), (3, 5, 8, 9, 10)):
    cache = None
    start = 0
    found = []
    for end in ends:
      prefix = mask[:, :end].contiguous()
      with observe_index(model) as (scores, columns):
        y = model(
          ids[:, start:end],
          position_ids=pos[:, start:end],
          attention_mask=prefix,
          cache=cache,
          use_cache=True,
          output_attentions=True,
        )
      cache = y.cache
      assert len(scores) == len(columns) == len(y.attentions) == 2
      for i in (0, 1):
        target = ref[f"visible_{i}"][:, start:end, :end]
        tied, overlap, changed = ranking(
          f"layer.{i}",
          scores[i],
          columns[i],
          y.attentions[i] > 0,
          ref[f"index_scores_{i}"][:, start:end, :end],
          target,
          prefix,
          3,
        )
        assert not tied.any()
        assert not (changed & ~overlap).any()
        for row, query in changed.nonzero().tolist():
          before = target[row, query]
          after = y.attentions[i][row, 0, query] > 0
          found.append(
            (
              i,
              row,
              query + start,
              (before & ~after).nonzero().item(),
              (after & ~before).nonzero().item(),
            )
          )
      if len(ends) == 1:
        logits = y.logits[:, -2:]
      start = end
    changes.append(sorted(found))
  assert changes[0] == changes[1] == CHANGES.get((seed, dtype, cast), [])

  if seed == 794 and dtype == torch.bfloat16 and not cast:
    # Diagnostic only. Condition the second layer on a single observed reversal.
    select = a.indexed_selection

    def intervene(attn, *args, **kwargs):
      keys, score, visible = select(attn, *args, **kwargs)
      if attn is weights.model.layers[0].self_attn:
        visible[1, 8, [5, 7]] = torch.tensor([True, False])
      return keys, score, visible

    monkeypatch.setattr(a, "indexed_selection", intervene)
    conditioned = a.reference(weights, ids, mask, pos, 0)
    assert conditioned["visible_1"][1, 8].nonzero().flatten().tolist() == [1, 2, 6]
    assert logits is not None
    assert (logits - ref["logits"][:, -2:]).abs().max() > 0.18
    assert (logits - conditioned["logits"][:, -2:]).abs().max() < 0.003164


def precision_step(
  stage, history, observed, scores, columns, supports, expected, mask, dtype, decisions, *, budget=3
):
  path, end = stage.split(".")
  count = observed["logits"].size(1)
  start = int(end) - count
  errors = {}
  assert len(scores) == len(columns) == len(supports) == 2
  for i in (0, 1):
    name = f"{stage}.index_scores_{i}"
    target = expected[f"index_scores_{i}"]
    tied, overlap, changed = ranking(
      name, scores[i], columns[i], supports[i], target, expected[f"visible_{i}"], mask, budget
    )
    for row, query in (tied | overlap | changed).nonzero().tolist():
      status = "tie" if tied[row, query] else "changed" if changed[row, query] else "overlap"
      decisions[path, i, row, start + query] = status
    finite = target.isfinite()
    errors[name] = a.precision_error(scores[i][finite], target[finite], name)
    field = f"indexer_{i}"
    keys = observed[field]
    for row, length in enumerate(mask[:, :start].sum(1).tolist()):
      if length and not torch.equal(keys[row, :length], history[field][row, :length]):
        raise NumericalConflict(f"{stage}.{field}: changed compact history")
  for field, value in observed.items():
    valid = mask
    if field.startswith("indexer_"):
      valid = torch.arange(mask.size(1)) < mask.sum(1, keepdim=True)
      if value[~valid].count_nonzero():
        raise NumericalConflict(f"{stage}.{field}: nonzero unused index slots")
    name = f"{stage}.{field}"
    errors[name] = a.compare_tokens(name, value, expected[field], valid, dtype)
  return errors


def export_precision_step(
  stage, trace, results, exported, expected, prefix, dtype, decisions, *, budget=3
):
  if any(len(records) != 2 for records in (trace.keys, trace.scores, trace.ranks, trace.calls)):
    raise ValueError(f"{stage}: missing or repeated index or attention observations")
  # A missing input must not silently remove its matching output from the check.
  for i in (0, 1):
    for role in ("indexer", "kv_latent", "k_rope"):
      name = f"{role}_{i}"
      if exported.get(name) is None:
        raise ValueError(f"{stage}: missing past_{name}")
  for port in ("logits", *(f"present_{k}" for k in exported)):
    if results.get(port) is None:
      raise ValueError(f"{stage}: missing {port}")
  trace.check_cache(stage, exported, results)
  present = {k: results[f"present_{k}"] for k in exported}
  selected, supports = [], []
  for i, (args, _, _) in enumerate(trace.calls):
    # Both selector implementations promote cache keys before the dot product.
    if trace.keys[i].dtype != torch.float32 or not torch.equal(
      trace.keys[i], present[f"indexer_{i}"].float()
    ):
      raise NumericalConflict(f"{stage}.indexer_{i}: wrong index read")
    selected.append(trace.physical_columns(stage, i, prefix, budget=budget))
    assert args[3].shape == (prefix.size(0), 1, 1, prefix.size(1))
    if args[3][~prefix[:, -1].bool()].any():
      raise NumericalConflict(f"{stage}.index_scores_{i}.support: visible key on padding")
    supports.append(args[3].expand(-1, 4, -1, -1))
  measured = {**present, "logits": results["logits"]}
  errors = precision_step(
    stage,
    exported,
    measured,
    trace.scores,
    selected,
    supports,
    expected,
    prefix,
    dtype,
    decisions,
    budget=budget,
  )
  if all(value == "overlap" for value in decisions.values()):
    errors.update(trace.errors(stage, expected, prefix, dtype, 2, gain=1 + 0.1 * math.log(40)))
  return errors, present


@torch.no_grad()
def sparse_precision(pinned, seed, dtype, cast):
  model, weights, ids, grid, pos, mask = sparse_inputs(pinned, seed, 3, dtype, cast)
  cache = IndexedCache(model.config)
  history, exported, errors, decisions = {}, {}, {}, {}
  start = 0
  for end in (3, 5, 8, 9, 10):
    stage = f"native.{end}"
    prefix = mask[:, :end].contiguous()
    tokens, positions = ids[:, start:end], pos[:, start:end]
    with pytest.MonkeyPatch.context() as patch:
      use_rounded_phases(patch, grid)
      expected = a.reference(
        weights, ids[:, :end], prefix, pos[:, :end], start, include_sdpa=end > 8
      )
    with observe_index(model) as (scores, columns):
      y = model(
        tokens,
        position_ids=positions,
        attention_mask=prefix,
        cache=cache,
        use_cache=True,
        output_attentions=True,
      )
    assert y.cache is cache and len(cache.layers) == len(y.attentions) == 2
    states = read_states(cache)
    cache.check_chunk(stage, history, states, end - start, 2)
    observed = {
      **states,
      "logits": y.logits,
      "probabilities_0": y.attentions[0],
      "probabilities_1": y.attentions[1],
    }
    errors.update(
      precision_step(
        stage,
        history,
        observed,
        scores,
        columns,
        [p > 0 for p in y.attentions],
        expected,
        prefix,
        dtype,
        decisions,
      )
    )
    history = {k: v.clone() for k, v in states.items()}
    if end == 8:
      exported = history
    if end > 8:
      stage = f"export.{end}"
      trace, results = replay_indexed(
        "mla_sparse_yarn_wide", model, stage, tokens, positions, prefix, grid, exported
      )
      step, exported = export_precision_step(
        stage, trace, results, exported, expected, prefix, dtype, decisions
      )
      errors.update(step)
    start = end
  # One changed decision can alter later layers and every subsequent cache read.
  if any(value != "overlap" for value in decisions.values()):
    return {}, decisions
  return errors, decisions


def check_sparse_errors(dtype, errors):
  # T1022. Keep the two paths separate even where their rounded limits coincide.
  if dtype not in (torch.float16, torch.bfloat16):
    raise ValueError("uncalibrated sparse precision")
  half = dtype == torch.float16
  native: dict[str, tuple[float, float]] = {"logits": (2, 4)}
  exported: dict[str, tuple[float, float]] = {"logits": (2 if half else 1, 4)}
  for i in (0, 1):
    for limits in (native, exported):
      limits[f"index_scores_{i}"] = (0.125, 8)
      limits[f"kv_latent_{i}"] = (8, 2)
    native[f"indexer_{i}"] = (16 if half else 8, 2)
    native[f"k_rope_{i}"] = (2, 2)
    native[f"probabilities_{i}"] = (0.5, 1)
    exported[f"indexer_{i}"] = (16, 2)
    exported[f"k_rope_{i}"] = exported[f"sdpa_{i}.key_rope"] = (1 if half else 2, 2)
    exported[f"sdpa_{i}.query_rope"] = (1, 2 if half else 4)
    for role in ("query_nope", "key_nope", "value"):
      exported[f"sdpa_{i}.{role}"] = (1, 2)
    exported[f"sdpa_{i}.context"] = (0.5, 2)
  required = {f"native.{end}.{k}": v for end in (3, 5, 8, 9, 10) for k, v in native.items()}
  required.update({f"export.{end}.{k}": v for end in (9, 10) for k, v in exported.items()})
  yarn.check_measurements(dtype, errors, required)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype,cast", yarn.LOW_PRECISION)
@pytest.mark.parametrize("seed", range(801, 804))
def test_sparse_calibration(pinned_yarn, seed, dtype, cast):
  errors, decisions = sparse_precision(pinned_yarn, seed, dtype, cast)
  assert not any(status == "tie" for status in decisions.values())
  changed = {key for key, status in decisions.items() if status == "changed"}
  if seed == 803 and dtype == torch.bfloat16:
    assert changed == {
      ("native", 0, 0, 7),
      ("native", 1, 0, 7),
      ("native", 1, 0, 8),
      ("native", 1, 0, 9),
      ("export", 1, 0, 8),
      ("export", 1, 0, 9),
    }
    assert not errors
  else:
    assert not changed
    assert len(errors) == 97
    check_sparse_errors(dtype, errors)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sparse_precision_limits(pinned_yarn, dtype, monkeypatch):
  errors, _ = sparse_precision(pinned_yarn, 801, dtype, False)
  check_sparse_errors(dtype, errors)
  for field, row in errors.items():
    missing = errors.copy()
    del missing[field]
    with pytest.raises(ValueError, match="fields"):
      check_sparse_errors(dtype, missing)
    for key, bad in (
      ("device", "cuda"),
      ("dtype", "torch.float64"),
      ("absolute", math.nan),
      ("relative", math.inf),
      ("absolute", False),
      ("relative", -1.0),
    ):
      with pytest.raises(ValueError, match=field):
        check_sparse_errors(dtype, {**errors, field: {**row, key: bad}})
  for field, limit in (
    ("native.8.indexer_1", 8 if dtype == torch.bfloat16 else 16),
    ("export.9.indexer_1", 16),
    ("native.10.index_scores_0", 0.125),
    ("export.10.sdpa_0.context", 0.5),
  ):
    bound = limit * torch.finfo(dtype).eps
    row = {**errors[field], "absolute": bound}
    check_sparse_errors(dtype, {**errors, field: row})
    with pytest.raises(ValueError, match=field):
      check_sparse_errors(
        dtype, {**errors, field: {**row, "absolute": math.nextafter(bound, math.inf)}}
      )
  with pytest.raises(ValueError, match="uncalibrated"):
    check_sparse_errors(torch.float32, errors)

  replay = replay_indexed

  def corrupt(*args):
    trace, results = replay(*args)
    if fault == "unused":
      results["present_indexer_0"][0, -1, 0] = 1e-4
      trace.keys[0] = results["present_indexer_0"].float()
    elif fault == "missing":
      del results["present_indexer_1"]
    elif fault == "history":
      results["present_indexer_1"][1, 0, 0] += 1
      trace.keys[1] = results["present_indexer_1"].float()
    elif fault == "rank":
      trace.ranks[0][0, 0, 0] = -1
    return trace, results

  monkeypatch.setitem(globals(), "replay_indexed", corrupt)
  for fault, reason in (
    ("unused", "indexer_0: nonzero"),
    ("history", "indexer_1: changed"),
    ("missing", "missing present_indexer_1"),
    ("rank", "indexer_0: invalid rank"),
  ):
    with pytest.raises(ValueError, match=reason):
      sparse_precision(pinned_yarn, 801, dtype, False)
  fault = None
  assert sparse_precision(pinned_yarn, 801, dtype, False)[0] == errors


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype,cast", yarn.LOW_PRECISION)
@pytest.mark.parametrize("seed", range(804, 807))
def test_sparse_holdout(pinned_yarn, seed, dtype, cast):
  errors, decisions = sparse_precision(pinned_yarn, seed, dtype, cast)
  expected = set()
  if dtype == torch.bfloat16:
    if seed == 804:
      expected.update({("native", 1, 0, 9), ("export", 1, 0, 9)})
    if cast and seed in (804, 805):
      expected.add(("native", 0, 1, 6))
    if seed == 806:
      expected.update({("native", 0, 0, 7), ("native", 1, 0, 7)})
  assert "tie" not in decisions.values()
  assert {key for key, status in decisions.items() if status == "changed"} == expected
  if expected:
    assert not errors
  else:
    check_sparse_errors(dtype, errors)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_sparse_routed_export(pinned_yarn, monkeypatch):
  from copy import deepcopy
  from functools import partial

  from transformers import AutoModelForCausalLM

  _, _, ids, grid, pos, mask = sparse_inputs(pinned_yarn, 789, 3)
  use_rounded_phases(monkeypatch, grid)
  case = "mla_routed_yarn_wide"
  cfg = a.config(case)
  assert cfg.first_k_dense_replace == 2 and cfg.mlp_layer_types == ["dense", "sparse"]
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(789)
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").eval()
    block = model.model.layers[1].mlp
    block.gate.e_score_correction_bias.uniform_(-0.04, 0.04)
  weights = deepcopy(model).double()
  prefix = mask[:, :8].contiguous()
  cache = IndexedCache(model.config)
  expected = a.reference(weights, ids[:, :8], prefix, pos[:, :8], 0)
  history, _ = eager_step(model, cache, {}, ids[:, :8], pos[:, :8], prefix, expected)
  for end in (9, 10):
    stage = f"decode.{end}"
    prefix = mask[:, :end].contiguous()
    expected = a.reference(weights, ids[:, :end], prefix, pos[:, :end], end - 1, include_sdpa=True)
    prior = history
    trace, results = replay_indexed(
      case, model, stage, ids[:, end - 1 : end], pos[:, end - 1 : end], prefix, grid, history
    )

    check = partial(trace.check_step, stage, prior, results, expected, prefix, block=block)

    history = check()
    assert len(history) == 6
    assert len(trace.scores) == 2
    assert trace.mixture is not None
    router = trace.mixture.calls
    assert len(router["topk"]) == 3
    assert expected["expert_ids_1"].shape == (2, 1, 3)
    for value, reason in (
      (trace.ranks[0], "indexer_0"),
      (router["topk"][0][1], "group"),
      (router["topk"][2][1], "expert_ids_1"),
      (router["reduce"][0][1], "sum_1"),
      (router["topk"][1][1], "group_ids_1"),
      (results["present_indexer_1"], "indexer_1"),
    ):
      original = value.clone()
      value.fill_(0)
      with pytest.raises(NumericalConflict, match=reason):
        check()
      value.copy_(original)
    routed, shared, combined = router["add"][0]
    router["add"][0] = (routed, torch.zeros_like(shared), combined)
    with pytest.raises(NumericalConflict, match="shared_1"):
      check()
    router["add"][0] = (routed, shared, combined)
    last = router["topk"].pop()
    with pytest.raises(ValueError, match="missing MoE topk"):
      check()
    router["topk"].append(last)
    assert check().keys() == history.keys()

  with monkeypatch.context() as patch:
    patch.setitem(vars(model.config), "mlp_layer_types", ["dense", "dense"])
    with pytest.raises(NumericalConflict, match="mlp_layer_types"):
      a.prepare_export(case, model, "decode", 2, 3, 8)


def test_sparse_short_ranks():
  mask = torch.tensor([[0, 1, 0, 1], [0, 1, 1, 0]])
  trace = IndexAttention()
  trace.ranks = [torch.tensor([[[1, 0, 3]], [[2, 3, 1]]])]
  assert trace.physical_columns("export.4", 0, mask).tolist() == [[[3, 1, -1]], [[-1, -1, -1]]]
  # Raw top-k indices must be distinct and in range even for discarded scores.
  for row, damaged in ((0, [1, 2, 3]), (1, [2, 2, 1]), (1, [2, 3, 4]), (1, [-1, 1, 2])):
    original = trace.ranks[0].clone()
    trace.ranks[0][row, 0] = torch.tensor(damaged)
    with pytest.raises(NumericalConflict, match="indexer_0: invalid rank"):
      trace.physical_columns("export.4", 0, mask)
    trace.ranks[0] = original
  trace.ranks[0] = trace.ranks[0][:, :, :2]
  with pytest.raises(NumericalConflict, match="indexer_0: invalid rank"):
    trace.physical_columns("export.4", 0, mask)


def test_sparse_released_ranks():
  mask = torch.ones(1, 2051, dtype=torch.long)
  mask[0, [1, 20]] = 0
  trace = IndexAttention()
  trace.ranks = [torch.arange(1, 2049).view(1, 1, -1)]
  columns = trace.physical_columns("export", 0, mask, budget=2048)
  assert columns.flatten().tolist() == [i for i in range(2, 2051) if i != 20]
  trace.ranks[0][0, 0, -1] = 2049
  with pytest.raises(NumericalConflict, match="invalid rank"):
    trace.physical_columns("export", 0, mask, budget=2048)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype,cast", yarn.LOW_PRECISION)
@torch.no_grad()
def test_sparse_released_precision(pinned_yarn, dtype, cast, monkeypatch):
  model, weights, ids, pos, mask, grid, cache, history = released_prefix(
    pinned_yarn, monkeypatch, dtype, cast
  )
  exported = history
  decisions = {}
  for end in (2048, 2049):
    stage = f"native.{end}"
    prefix = mask[:, :end]
    tokens, positions = ids[:, end - 1 : end], pos[:, end - 1 : end]
    expected = a.reference(weights, ids[:, :end], prefix, pos[:, :end], end - 1, include_sdpa=True)
    with observe_index(model) as (scores, columns):
      out = model(
        tokens,
        cache=cache,
        attention_mask=prefix,
        position_ids=positions,
        use_cache=True,
        output_attentions=True,
      )
    assert out.cache is cache and len(out.attentions) == 2
    states = read_states(cache)
    cache.check_chunk(stage, history, states, 1, 2)
    observed = {
      **states,
      "logits": out.logits,
      "probabilities_0": out.attentions[0],
      "probabilities_1": out.attentions[1],
    }
    native = precision_step(
      stage,
      history,
      observed,
      scores,
      columns,
      [p > 0 for p in out.attentions],
      expected,
      prefix,
      dtype,
      decisions,
      budget=2048,
    )
    history = {name: value.clone() for name, value in states.items()}
    stage = f"export.{end}"
    previous = exported
    trace, results = replay_indexed(
      "mla_index_yarn_wide", model, stage, tokens, positions, prefix, grid, previous
    )
    step, exported = export_precision_step(
      stage, trace, results, previous, expected, prefix, dtype, decisions, budget=2048
    )
    assert len(native) == 11 and len(step) == 21
    assert not decisions
    for i, dropped in enumerate((1712, 1586)):
      assert torch.equal(columns[i].sort().values, trace.ranks[i].int().sort().values)
      missing = (~expected[f"visible_{i}"][0, 0]).nonzero().flatten().tolist()
      assert missing == ([] if end == 2048 else [dropped])

  def check():
    return export_precision_step(
      stage, trace, results, previous, expected, prefix, dtype, {}, budget=2048
    )

  # The other layer has the same support size but a different omitted column.
  for i in (0, 1):
    ranks = trace.ranks[i]
    trace.ranks[i] = trace.ranks[1 - i]
    with pytest.raises(NumericalConflict, match=f"index_scores_{i}.support"):
      check()
    args, kwargs, output = trace.calls[i]
    trace.calls[i] = ((*args[:3], trace.calls[1 - i][0][3]), kwargs, output)
    with pytest.raises(NumericalConflict, match=f"index_scores_{i}: wrong winner"):
      check()
    trace.ranks[i] = ranks
    trace.calls[i] = (args, kwargs, output)
  assert check()[0] == step
