"""Positive and single-change controls for offline decoder numerics."""

from contextlib import contextmanager

import pytest
import torch
from attention_numerics import ExportAttention
from recurrent_numerics import NumericalConflict


@pytest.mark.parametrize(
  "family,prefix",
  [(f, n) for f in ("llama", "qwen2", "qwen3") for n in (1, 6, 17)]
  + [("mistral", n) for n in (2, 3, 5)],
)
def test_dense_decoder(family, prefix):
  from attention_numerics import check_decoder

  errors = check_decoder(family, prefix)
  assert set(errors) == {
    f"{stage}.{name}"
    for stage in ("prefill", "decode.1", "decode.2")
    for name in (
      "key_0",
      "value_0",
      "probabilities_0",
      "key_1",
      "value_1",
      "probabilities_1",
      "logits",
    )
  }
  assert max(errors.values()) < 1e-5


@pytest.mark.parametrize(
  "case, fault, field",
  [
    ("qwen2", "q_proj", "prefill.probabilities_0"),
    ("qwen2", "k_proj", "prefill.key_0"),
    ("qwen2", "v_proj", "prefill.value_0"),
    ("mistral", "window", "prefill.probabilities_0"),
    ("mistral", "position", "decode.1.key_0"),
    ("mistral", "missing", "decode.1.value_0"),
  ],
)
def test_dense_decoder_faults(case, fault, field, monkeypatch):
  import attention_numerics as a

  model, ids = a.fixture(case, 5)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  clean = a.check_decoder(case, 5)
  attn = model.model.layers[0].self_attn

  def change(_, args, kwargs):
    if fault == "window" and kwargs["attention_mask"].shape[-2] == 5:
      # Make the first evicted key visible to the final prefill query.
      mask = kwargs["attention_mask"].clone()
      mask[..., -1, -4] = 0
      kwargs["attention_mask"] = mask
    if fault == "position" and kwargs["cache"] is not None:
      kwargs["position_ids"] = kwargs["position_ids"] + 1

  def omit(_, args, result):
    if result.logits.size(1) == 1:
      result.cache.layers[0].values = None

  if case == "qwen2":
    projection = getattr(attn, fault)
    assert torch.count_nonzero(projection.bias)
    hook = projection.register_forward_hook(lambda m, args, out: out - m.bias)
  elif fault == "missing":
    hook = model.register_forward_hook(omit)
  else:
    target = attn if fault == "window" else model
    hook = target.register_forward_pre_hook(change, with_kwargs=True)
  with hook, pytest.raises(ValueError, match=field) as error:
    a.check_decoder(case, 5)
  assert isinstance(error.value, NumericalConflict) == (fault != "missing")
  assert a.check_decoder(case, 5) == clean


def test_shared_attention_scale_evades_prefix_check(monkeypatch):
  import attention_numerics as a

  model, ids = a.fixture("qwen3", 6)
  model.model.layers[0].self_attn.scaling *= 2
  with torch.no_grad():
    whole = model(ids[:, :7], use_cache=True)
    first = model(ids[:, :6], use_cache=True)
    step = model(ids[:, 6:7], cache=first.cache, use_cache=True)
    torch.testing.assert_close(step.logits, whole.logits[:, -1:], atol=2e-6, rtol=2e-5)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  with pytest.raises(NumericalConflict, match="prefill.probabilities_0"):
    a.check_decoder("qwen3", 6)


def test_wrong_group_mapping(monkeypatch):
  from attention_numerics import check_decoder
  from transformers.models.llama import modeling_llama

  monkeypatch.setattr(modeling_llama, "repeat_kv", lambda x, n: x.repeat(1, n, 1, 1))
  with pytest.raises(NumericalConflict, match="prefill.probabilities_0"):
    check_decoder("llama", 6)


def test_missing_probabilities_are_unavailable(monkeypatch):
  import attention_numerics as a

  model, ids = a.fixture("qwen3", 6)

  def omit(module, args, result):
    result.attentions = None

  model.register_forward_hook(omit)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  with pytest.raises(ValueError, match="prefill.probabilities_0: missing") as info:
    a.check_decoder("qwen3", 6)
  assert not isinstance(info.value, NumericalConflict)


@pytest.mark.parametrize("case", ["qwen2_padded", "mistral_padded"])
@pytest.mark.parametrize("prefix", [2, 3, 5])
def test_padded_decoder(case, prefix, monkeypatch):
  import attention_numerics as a

  model, ids = a.fixture(case, prefix)
  mask, positions = a.layout(case, ids)
  assert mask.nonzero().size(0) == ids.numel() - 2
  assert (mask == 0).nonzero().tolist() == [[0, 0], [1, prefix - 1]]
  assert ids[mask == 0].all()
  assert positions[:, prefix].tolist() == [prefix + 2, prefix + 9]
  if case == "qwen2_padded":
    assert model.model.layers[0].self_attn.q_proj.bias.count_nonzero()
  lengths = []

  def inspect(module, args, out):
    if len(lengths) == 1:
      for probabilities in out.attentions:
        assert not probabilities[1, :, 0, -2].count_nonzero()
        assert (probabilities[1, :, 0, -3] > 0).all()
    lengths.append([layer.keys.size(-2) for layer in out.cache.layers])

  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  with model.register_forward_hook(inspect):
    errors = a.check_decoder(case, prefix)
  assert len(errors) == 21
  retained = [2] * 3 if case == "mistral_padded" else range(prefix, prefix + 3)
  assert lengths == [[n, n] for n in retained]


@pytest.mark.parametrize("case", ["qwen2_padded", "mistral_padded"])
@pytest.mark.parametrize(
  "fault,field",
  [
    ("mask", "probabilities_0"),
    ("positions", "key_0"),
    ("eviction", "value_1"),
    ("missing", "value_1"),
  ],
)
def test_padded_decoder_fault(case, fault, field, monkeypatch):
  import attention_numerics as a

  model, ids = a.fixture(case, 5)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  clean = a.check_decoder(case, 5)

  def change(module, args, kwargs):
    if kwargs["cache"] is not None:
      if fault == "mask":
        mask = kwargs["attention_mask"].clone()
        mask[1, 4] = 1
        kwargs["attention_mask"] = mask
      if fault == "positions":
        kwargs["position_ids"] = kwargs["position_ids"].flip(0)

  def change_cache(module, args, output):
    if output.logits.size(1) == 1:
      layer = output.cache.layers[1]
      layer.values = None if fault == "missing" else layer.values.roll(1, 2)

  hook = (
    model.register_forward_pre_hook(change, with_kwargs=True)
    if fault in ("mask", "positions")
    else model.register_forward_hook(change_cache)
  )
  with hook, pytest.raises(ValueError, match=f"decode.1.{field}") as error:
    a.check_decoder(case, 5)
  assert isinstance(error.value, NumericalConflict) == (fault != "missing")
  assert a.check_decoder(case, 5) == clean


@pytest.mark.parametrize("prefix", [3, 4, 5, 9, 17])
def test_mixed_window(prefix):
  from attention_numerics import check_decoder

  errors = check_decoder("qwen3_window", prefix)
  assert len(errors) == 21
  assert max(errors.values()) < 1e-5


@pytest.mark.parametrize(
  "fault,field",
  [
    ("mask", "prefill.probabilities_0"),
    ("positions", "decode.1.key_0"),
    ("eviction", "decode.1.value_0"),
    ("window", "prefill.probabilities_0"),
  ],
)
def test_mixed_window_detects_one_change(monkeypatch, fault, field):
  import attention_numerics as a

  model, ids = a.fixture("qwen3_window", 9)

  def change(module, args, kwargs):
    if fault == "mask":
      kwargs["attention_mask"] = torch.ones_like(kwargs["attention_mask"])
    if fault == "positions" and kwargs["cache"] is not None:
      kwargs["position_ids"] = kwargs["position_ids"].flip(0)

  def observe(module, args, result):
    if fault == "eviction" and result.logits.size(1) == 1:
      layer = result.cache.layers[0]
      layer.values = layer.values.roll(1, 2)

  if fault == "window":

    def change_mask(module, args, kwargs):
      mask = kwargs["attention_mask"].clone()
      mask[..., -1, -5] = 0
      kwargs["attention_mask"] = mask

    model.model.layers[0].self_attn.register_forward_pre_hook(change_mask, with_kwargs=True)
  model.register_forward_pre_hook(change, with_kwargs=True)
  model.register_forward_hook(observe)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  with pytest.raises(NumericalConflict, match=field):
    a.check_decoder("qwen3_window", 9)


@pytest.mark.parametrize(
  "case", ["mla_complex", "mla_direct", "mla_direct_pairs", "mla_rank", "mla_rank_pairs"]
)
@pytest.mark.parametrize("prefix", [1, 7, 17])
def test_mla_cache_and_expansion(case, prefix):
  from attention_numerics import check_decoder

  errors = check_decoder(case, prefix)
  assert len(errors) == 33
  assert max(errors.values()) < 1e-5
  for stage in ("prefill", "decode.1", "decode.2"):
    for field in ("kv_latent", "k_rope", "expanded_key", "expanded_value", "probabilities"):
      assert all(f"{stage}.{field}_{i}" in errors for i in (0, 1))


@pytest.mark.parametrize(
  "fault,field",
  [
    ("layout", "k_rope"),
    ("query", "probabilities"),
    ("latent", "kv_latent"),
    ("expansion", "expanded_value"),
  ],
)
def test_mla_single_change(monkeypatch, fault, field):
  import attention_numerics as a
  from transformers.models.deepseek_v3 import modeling_deepseek_v3 as impl

  model, ids = a.fixture("mla_rank_pairs", 7)
  attn = model.model.layers[0].self_attn
  if fault == "layout":
    monkeypatch.setattr(impl, "apply_rotary_pos_emb_interleave", impl.apply_rotary_pos_emb)
  elif fault == "query":
    attn.q_b_proj.register_forward_hook(lambda m, args, y: y.roll(1, -1))
  elif fault == "latent":
    attn.kv_a_layernorm.register_forward_hook(lambda m, args, y: y.flip(-1))
  else:
    expand = impl.DeepseekV3Attention.expand_kv

    def swap(self, *args, **kwargs):
      k, v = expand(self, *args, **kwargs)
      return k, v.flip(1)

    monkeypatch.setattr(impl.DeepseekV3Attention, "expand_kv", swap)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  with pytest.raises(NumericalConflict, match=f"prefill.{field}_0"):
    a.check_decoder("mla_rank_pairs", 7)


@pytest.mark.parametrize("case", ["moe", "moe_raw"])
@pytest.mark.parametrize("prefix", [1, 7, 17])
def test_grouped_moe_paths(case, prefix):
  from attention_numerics import check_decoder

  errors = check_decoder(case, prefix)
  assert len(errors) == 51
  for stage in ("prefill", "decode.1", "decode.2"):
    assert errors[f"{stage}.expert_ids_1"] == 0
    for name in ("router_logits", "expert_weights", "routed", "shared", "moe"):
      assert errors[f"{stage}.{name}_1"] < 1e-5


@pytest.mark.parametrize(
  "fault,field",
  [
    ("group", "expert_ids"),
    ("bias", "expert_ids"),
    ("corrected_weights", "expert_weights"),
    ("scale", "expert_weights"),
    ("routed", "routed"),
    ("shared", "shared"),
    ("sum", "moe"),
    ("reorder", None),
  ],
)
def test_grouped_moe_single_change(monkeypatch, fault, field):
  import attention_numerics as a

  model, ids = a.fixture("moe", 17)
  block = model.model.layers[1].mlp
  if fault == "group":
    block.gate.topk_group = block.gate.num_group
  elif fault == "bias":
    # Drop the choice bias only in the native forward, after capturing weights.
    def zero_bias(module, args):
      module.e_score_correction_bias.zero_()

    block.gate.register_forward_pre_hook(zero_bias)
  elif fault in ("corrected_weights", "scale", "reorder"):

    def update(module, args, out):
      logits, weights, indices = out
      if fault == "reorder":
        return logits, weights.flip(1), indices.flip(1)
      if fault == "scale":
        return logits, weights / module.routed_scaling_factor, indices
      corrected = (logits.sigmoid() + module.e_score_correction_bias).gather(1, indices)
      return (
        logits,
        corrected / corrected.sum(-1, keepdim=True) * module.routed_scaling_factor,
        indices,
      )

    block.gate.register_forward_hook(update)
  else:
    target = {"routed": block.experts, "shared": block.shared_experts, "sum": block}[fault]
    target.register_forward_hook(lambda module, args, out: torch.zeros_like(out))
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  if field is None:
    assert len(a.check_decoder("moe", 17)) == 51
  else:
    with pytest.raises(NumericalConflict, match=f"prefill.{field}_1"):
      a.check_decoder("moe", 17)


@pytest.mark.parametrize("cutoff", ["group", "expert"])
def test_ambiguous_cutoff_is_unavailable(monkeypatch, cutoff):
  import attention_numerics as a

  model, ids = a.fixture("moe", 7)
  gate = model.model.layers[1].mlp.gate
  with torch.no_grad():
    gate.weight.zero_()
    gate.e_score_correction_bias.zero_()
    if cutoff == "expert":
      # Groups 0 and 1 win clearly, then experts 2 and 3 tie for the last slot.
      gate.e_score_correction_bias[:4] = torch.tensor([0.4, 0.3, 0.2, 0.2])
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  with pytest.raises(ValueError, match=f"ambiguous {cutoff}") as info:
    a.check_decoder("moe", 7)
  assert not isinstance(info.value, NumericalConflict)


@pytest.mark.parametrize(
  "case",
  [
    "llama",
    "qwen2",
    "mistral",
    "qwen2_padded",
    "mistral_padded",
    "qwen3_window",
    "mla_complex",
    "mla_direct",
    "mla_rank_pairs",
    "moe",
  ],
)
def test_export_vs_reference(case):
  from attention_numerics import check_export

  errors = check_export(case, 7)
  key, value = (
    ("key", "value")
    if case in ("llama", "qwen2", "mistral", "qwen2_padded", "mistral_padded", "qwen3_window")
    else ("kv_latent", "k_rope")
  )
  assert set(errors) == {"prefill.logits", "decode.1.logits", "decode.2.logits"} | {
    f"decode.{i}.present_{name}_{layer}"
    for i in (1, 2)
    for name in (key, value)
    for layer in (0, 1)
  }


@pytest.mark.parametrize(
  "fault,field",
  [
    ("positions", "decode.1.present_key_0"),
    ("mask", "decode.1.present_key_1"),
    ("state", "decode.2.present_kv_latent_0"),
    ("missing", "decode.1.outputs"),
  ],
)
def test_export_rejects_wrong_inputs_and_outputs(monkeypatch, fault, field):
  from attention_numerics import check_export

  from llm_dag_tracer.meta_loader import DecodeWrapper

  forward = DecodeWrapper.forward

  def corrupt(self, ids, mask, positions, *state):
    if fault == "positions":
      positions = torch.full_like(positions, self.cache_len)
    if fault == "mask":
      mask = torch.ones_like(mask)
    outputs = forward(self, ids, mask, positions, *state)
    if fault == "state" and self.cache_len == 8:
      return outputs[0], outputs[1].flip(0), *outputs[2:]
    if fault == "missing":
      return outputs[:-1]
    return outputs

  monkeypatch.setattr(DecodeWrapper, "forward", corrupt)
  with pytest.raises(NumericalConflict, match=field):
    check_export("mla_rank_pairs" if fault == "state" else "qwen3_window", 7)


def test_export_examples_differ_from_live_mask_and_positions(monkeypatch):
  import recurrent_numerics as shared
  from attention_numerics import check_export

  export = shared._export_program

  def inspect(prepared):
    example = dict(zip(prepared.input_names, prepared.example_inputs, strict=True))
    assert (example["attention_mask"] == 1).all()
    if "position_ids" in example:
      assert not example["position_ids"].any()
    return export(prepared)

  monkeypatch.setattr(shared, "_export_program", inspect)
  check_export("qwen3_window", 7)


def test_attention_profile_denominators():
  from attention_numerics import profiles

  cases = list(profiles())
  assert len(cases) == len(set(cases)) == 74
  assert sum(1 for _, _, export, _ in cases if export) == 22
  assert sum(1 for *_, chunks in cases if chunks == (2, 3, 1)) == 8
  assert sum(1 for _, _, export, chunks in cases if export and chunks == (2, 3, 1, 1)) == 8
  for case in ("qwen2_padded", "mistral_padded"):
    assert {profile[1:] for profile in cases if profile[0] == case} == {
      *((n, False, (1, 1)) for n in (2, 3, 5)),
      (7, True, (1, 1)),
      (5, False, (2, 3, 1)),
      (3, True, (2, 3, 1, 1)),
    }
  for family, lengths in (("qwen2", {1, 6, 17}), ("mistral", {2, 3, 5})):
    assert {
      n for f, n, export, steps in cases if f == family and not export and steps == (1, 1)
    } == lengths


def test_attention_report_preserves_unavailable_and_conflicting_cases(monkeypatch):
  import attention_numerics as a

  monkeypatch.setattr(a, "profiles", lambda: [("llama", n, n == 7, (1, 1)) for n in (1, 6, 7)])

  def unavailable(*args):
    raise RuntimeError("operator unavailable")

  def disagree(case, prefix, chunks):
    if prefix == 1:
      return {"prefill.logits": 0.0}
    raise NumericalConflict("decode.2.key_0: mismatch")

  monkeypatch.setattr(a, "check_export", unavailable)
  monkeypatch.setattr(a, "check_decoder", disagree)
  report = a.audit()
  assert report["scope"] == "synthetic_cpu"
  assert len(report["fixture_config_sha256"]["llama"]) == 64
  assert report["counts"] == {"verified": 1, "conflict": 1, "unknown": 1}
  assert "decode.2.key_0" in report["profiles"][1]["reason"]
  assert "operator unavailable" in report["profiles"][2]["reason"]


@pytest.mark.parametrize(
  "case",
  [
    "llama",
    "qwen2",
    "qwen2_padded",
    "mistral",
    "mistral_padded",
    "qwen3_window",
    "mla_rank_pairs",
    "moe",
  ],
)
def test_chunked_decoder(case):
  import attention_numerics as a

  errors = a.check_decoder(case, 5, (2, 3, 1))
  assert {name.split(".logits")[0] for name in errors if name.endswith(".logits")} == {
    "prefill",
    "decode.1",
    "decode.2",
    "decode.3",
  }
  assert max(errors.values()) < 1e-5


@pytest.mark.parametrize("fault", ["swap", "stale", "missing"])
def test_chunked_history(monkeypatch, fault):
  import attention_numerics as a

  model, ids = a.fixture("llama", 5, 6)

  def tamper(module, args, kwargs):
    cache = kwargs["cache"]
    if cache is not None and kwargs["input_ids"].shape[1] == 3:
      layer = cache.layers[0]
      if fault == "swap":
        layer.keys = layer.keys.flip(0)
      else:
        layer.values = layer.values.roll(2, 2)

  def omit(module, args, kwargs, output):
    if kwargs["input_ids"].shape[1] == 3:
      output.cache = None

  if fault == "missing":
    model.register_forward_hook(omit, with_kwargs=True)
  else:
    model.register_forward_pre_hook(tamper, with_kwargs=True)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  with pytest.raises(ValueError if fault == "missing" else NumericalConflict, match="decode.2"):
    a.check_decoder("llama", 5, (2, 3, 1))


@pytest.mark.parametrize(
  "case,per_step",
  [
    ("llama", 7),
    ("qwen2", 7),
    ("mistral", 7),
    ("qwen2_padded", 7),
    ("mistral_padded", 7),
    ("qwen3_window", 7),
    ("mla_rank_pairs", 11),
    ("moe", 17),
  ],
)
def test_chunked_export_handoff(case, per_step, monkeypatch):
  import attention_numerics as a

  model, ids = a.fixture(case, 3, 7)
  actual = {}
  replay = a.replay_program
  roles = ("kv_latent", "k_rope") if case in ("mla_rank_pairs", "moe") else ("key", "value")

  def capture(module, args, output):
    for i, layer in enumerate(output.cache.layers):
      actual[f"{roles[0]}_{i}"] = layer.keys
      actual[f"{roles[1]}_{i}"] = layer.values

  def inspect(prepared, inputs, stage, vocab):
    assert stage in ("decode.3", "decode.4") and len(actual) == 4
    for name, tensor in actual.items():
      assert inputs["past_" + name] is tensor
    result = replay(prepared, inputs, stage, vocab)
    actual.update(
      {
        k.removeprefix("present_"): v
        for k, v in zip(prepared.output_names, result, strict=True)
        if k.startswith("present_")
      }
    )
    return result

  model.register_forward_hook(capture)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  monkeypatch.setattr(a, "replay_program", inspect)
  errors = a.check_export(case, 3, (2, 3, 1, 1))
  assert len(errors) == 3 * per_step + 10
  assert {k for k in errors if k.startswith(("decode.3.", "decode.4."))} == {
    f"decode.{step}.{port}"
    for step in (3, 4)
    for port in ("logits", *(f"present_{name}" for name in actual))
  }
  assert max(errors.values()) < 1e-5


@pytest.mark.parametrize(
  "fault,field",
  [
    ("swap", "decode.3.present_kv_latent_0"),
    ("eviction", "decode.3.present_value_0"),
    ("missing", "decode.4.present_key_1"),
  ],
)
def test_chunked_export_history_controls(monkeypatch, fault, field):
  import attention_numerics as a

  replay = a.replay_program

  def corrupt(prepared, inputs, stage, vocab):
    if stage == "decode.3":
      if fault == "swap":
        inputs["past_kv_latent_0"] = inputs["past_kv_latent_1"]
      elif fault == "eviction":
        inputs["past_value_0"] = inputs["past_value_0"].roll(1, 2)
    result = replay(prepared, inputs, stage, vocab)
    if stage == "decode.4" and fault == "missing":
      return tuple(
        None if k == "present_key_1" else v
        for k, v in zip(prepared.output_names, result, strict=True)
      )
    return result

  monkeypatch.setattr(a, "replay_program", corrupt)
  case = "mla_rank_pairs" if fault == "swap" else "qwen3_window"
  with pytest.raises(ValueError if fault == "missing" else NumericalConflict, match=field) as info:
    a.check_export(case, 3, (2, 3, 1, 1))
  if fault == "missing":
    assert not isinstance(info.value, NumericalConflict)


@pytest.mark.parametrize("case", ["qwen2_padded", "mistral_padded"])
@pytest.mark.parametrize(
  "fault,field",
  [
    ("prompt", "prefill.logits"),
    ("mask", "decode.1.present_key_1"),
    ("position", "decode.2.present_key_0"),
    ("history", "decode.3.present_value_0"),
    ("missing", "decode.4.present_key_1"),
  ],
)
def test_padded_export_fault(case, fault, field, monkeypatch):
  import attention_numerics as a

  replay = a.replay_program
  prefix, chunks = (3, (2, 3, 1, 1)) if fault in ("history", "missing") else (7, (1, 1))

  def corrupt(prepared, inputs, stage, vocab):
    if fault == "prompt" and stage == "prefill":
      assert "position_ids" not in inputs
      inputs["attention_mask"] = inputs["attention_mask"].clone()
      inputs["attention_mask"][0, 0] = 1
    if fault == "mask" and stage == "decode.1":
      inputs["attention_mask"] = inputs["attention_mask"].clone()
      inputs["attention_mask"][1, -2] = 1
    if fault == "position" and stage == "decode.2":
      inputs["position_ids"] = inputs["position_ids"].flip(0)
    if fault == "history" and stage == "decode.3":
      inputs["past_value_0"] = inputs["past_value_0"].roll(1, 2)
    result = replay(prepared, inputs, stage, vocab)
    if fault == "missing" and stage == "decode.4":
      return tuple(
        None if name == "present_key_1" else value
        for name, value in zip(prepared.output_names, result, strict=True)
      )
    return result

  with monkeypatch.context() as patch:
    patch.setattr(a, "replay_program", corrupt)
    with pytest.raises(ValueError, match=field) as error:
      a.check_export(case, prefix, chunks)
    assert isinstance(error.value, NumericalConflict) == (fault != "missing")
  assert len(a.check_export(case, prefix, chunks)) == (11 if prefix == 7 else 31)


def test_chunked_export_report(monkeypatch):
  import attention_numerics as a

  monkeypatch.setattr(a, "profiles", lambda: [("llama", 3, True, (2, 3, 1, 1))])
  (row,) = a.audit()["profiles"]
  assert row["status"] == "verified"
  assert row["comparison"] == "eager_to_export_sdpa_fp32_vs_fp64"
  assert row["decode_chunk_lengths"] == [2, 3, 1, 1]
  assert row["exported_decode_steps"] == [3, 4]
  assert "decode.2.probabilities_1" in row["max_absolute_errors"]
  assert "decode.4.present_key_1" in row["max_absolute_errors"]
  with pytest.raises(ValueError, match="single-token"):
    a.check_export("llama", 3, (2, 3, 1))


@pytest.mark.parametrize("case", ["mla_complex", "mla_direct_pairs", "mla_rank_pairs"])
def test_mla_live_rotary_scale(monkeypatch, case):
  import attention_numerics as a
  from recurrent_numerics import compare

  from llm_dag_tracer.semantics import check_paths
  from llm_dag_tracer.tracer import _export_program, _extract_graph_ir

  reference = a.reference
  targets = []
  rejected = []

  def observe(*args, **kwargs):
    expected = reference(*args, **kwargs)
    targets.append(expected["logits"])
    return expected

  def replay(prepared, inputs, stage, vocab):
    args = tuple(inputs[name] for name in prepared.input_names)
    prepared.example_inputs = tuple(torch.zeros_like(t) for t in args)
    ep, strategy, warnings = _export_program(prepared)
    assert strategy == "export_non_strict"
    decode = "position_ids" in inputs

    def status():
      graph = _extract_graph_ir(
        ep,
        prepared,
        mode="decode" if decode else "prefill",
        granularity="module",
        batch_size=2,
        seq_len=inputs["input_ids"].size(1),
        cache_len=inputs["attention_mask"].size(1) - 1 if decode else 0,
        fold_layers=False,
        export_strategy=strategy,
        warnings=warnings,
      )
      return check_paths(type(graph).model_validate_json(graph.model_dump_json()))[
        "mla_latent_rope"
      ]

    def run():
      ep.graph_module.recompile()
      values = ep.module()(*args)
      return values, values[0] if decode else values

    original, logits = run()
    target = targets.pop()
    compare(stage, logits, target)
    assert status() == "match"
    ops = torch.ops.aten
    producers = (
      (ops.polar.default,) if case == "mla_complex" else (ops.cos.default, ops.sin.default)
    )
    for producer in producers:
      (factor,) = [n for n in ep.graph.nodes if n.target == producer]
      (gain,) = factor.users
      assert gain.target == ops.mul.Tensor and gain.args[1] == 1.0
      gain.update_arg(1, 0.0)
      _, changed = run()
      assert status() == "mismatch"
      with pytest.raises(NumericalConflict, match="maximum absolute error"):
        compare(stage, changed, target)
      gain.update_arg(1, 1.0)
      assert torch.equal(run()[1], logits)
      assert status() == "match"
      rejected.append(stage)
    return original

  monkeypatch.setattr(a, "reference", observe)
  monkeypatch.setattr(a, "replay_program", replay)
  assert len(a.check_export(case, 4)) == 11
  assert len(rejected) == (3 if case == "mla_complex" else 6)


@pytest.mark.parametrize("width", [14, 16], ids=["query", "kv"])
def test_mla_transpose_changes_graph_and_logits(monkeypatch, width):
  import recurrent_numerics as shared
  from attention_numerics import check_export

  from llm_dag_tracer.semantics import check_paths
  from llm_dag_tracer.tracer import _extract_graph_ir

  export = shared._export_program
  observed = []

  def edit(prepared):
    ep, strategy, warnings = export(prepared)

    def status():
      graph = _extract_graph_ir(
        ep,
        prepared,
        mode="prefill",
        granularity="module",
        batch_size=2,
        seq_len=4,
        cache_len=0,
        fold_layers=False,
        export_strategy=strategy,
        warnings=warnings,
      )
      ir = type(graph).model_validate_json(graph.model_dump_json())
      return check_paths(ir)["mla_latent_rope"]

    # Select the first block's projection by its split, excluding the context transpose.
    swaps = [
      n
      for n in ep.graph.nodes
      if n.target == torch.ops.aten.transpose.int
      and n.args[1:] == (1, 2)
      and list(n.meta["val"].shape) == [2, 4, 4, width]
      and any(u.target == torch.ops.aten.split_with_sizes.default for u in n.users)
    ]
    assert len(swaps) == 2
    swap = swaps[0]
    args = prepared.example_inputs
    original = ep.module()(*args)
    assert status() == "match"
    swap.update_arg(2, 1)
    ep.graph_module.recompile()
    assert status() == "mismatch"
    changed = ep.module()(*args)
    assert changed.shape == original.shape
    assert not torch.allclose(changed, original, atol=2e-6, rtol=2e-5)
    swap.update_arg(2, 2)
    ep.graph_module.recompile()
    assert status() == "match"
    assert torch.equal(ep.module()(*args), original)
    observed.append(width)
    swap.update_arg(2, 1)
    ep.graph_module.recompile()
    return ep, strategy, warnings

  monkeypatch.setattr(shared, "_export_program", edit)
  with pytest.raises(NumericalConflict, match="prefill.logits: maximum absolute error"):
    check_export("mla_rank_pairs", 4)
  assert observed == [width]


@torch.no_grad()
def test_whisper_cross_attention_export_handoffs():
  from copy import deepcopy

  from attention_numerics import seq2seq_reference
  from recurrent_numerics import compare
  from transformers import WhisperConfig, WhisperForConditionalGeneration

  from llm_dag_tracer.meta_loader import prepare_meta_model
  from llm_dag_tracer.tracer import _export_program

  cfg = WhisperConfig(
    d_model=32,
    decoder_layers=2,
    encoder_layers=1,
    encoder_attention_heads=2,
    decoder_attention_heads=4,
    decoder_ffn_dim=64,
    encoder_ffn_dim=64,
    max_source_positions=4,
    vocab_size=128,
    bos_token_id=1,
    eos_token_id=2,
    pad_token_id=0,
    decoder_start_token_id=1,
  )
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(657)
    model = WhisperForConditionalGeneration(cfg).eval().float()
    ids = torch.randint(3, 128, (2, 6))
    memory = torch.randn(2, 4, 32)
  weights = deepcopy(model).double()
  # The prefill export returns logits only. Obtain real K/V from the official decoder.
  prefix = model.get_decoder()(input_ids=ids[:, :4], encoder_hidden_states=memory, use_cache=True)
  history = {}
  for name, states in (
    ("", prefix.cache.self_attention_cache),
    ("cross_", prefix.cache.cross_attention_cache),
  ):
    for i, layer in enumerate(states.layers):
      history[f"{name}key_{i}"] = layer.keys
      history[f"{name}value_{i}"] = layer.values
  assert len(history) == 8
  for step in range(3):
    end = 4 + step
    start = end - 1 if step else 0
    logits, expected = seq2seq_reference(weights, ids[:, :end], memory.double())
    if not step:
      compare("prefill.direct", model.proj_out(prefix.last_hidden_state), logits)
    prepared = prepare_meta_model(
      cfg,
      component="decoder",
      mode="decode" if step else "prefill",
      seq_len=end - start,
      cache_len=start,
      batch_size=2,
      fold_layers=False,
    )
    live = prepared.wrapper.get_submodule("m")
    live.load_state_dict(deepcopy(model.state_dict()), assign=True)
    inputs = {"decoder_input_ids": ids[:, start:end], "encoder_hidden_states": memory}
    if step:
      inputs.update({f"past_{name}": t for name, t in history.items()})
    assert set(inputs) == set(prepared.input_names)
    args = tuple(inputs[name] for name in prepared.input_names)
    for t, spec in zip(args, prepared.example_inputs, strict=True):
      assert t.shape == spec.shape and t.dtype == spec.dtype
    prepared.example_inputs = tuple(torch.zeros_like(t) for t in args)
    ep, strategy, warnings = _export_program(prepared)
    assert strategy == "export_non_strict"
    before = [t.clone() for t in args]
    output = ep.module()(*args)
    values = output if step else (output,)
    assert len(values) == (5 if step else 1)
    results = dict(zip(prepared.output_names, values, strict=True))
    target = logits[:, start:]
    compare(f"{step}.logits", results["logits"], target)
    if step:
      for name in history:
        if not name.startswith("cross_"):
          history[name] = results[f"present_{name}"]
    assert expected.keys() == history.keys()
    for name, value in history.items():
      compare(f"{step}.{name}", value, expected[name])
    check_whisper_edit(ep, prepared, strategy, warnings, args, results["logits"], target, start)
    assert all(torch.equal(t, v) for t, v in zip(args, before, strict=True))


def check_whisper_edit(ep, prepared, strategy, warnings, args, original, target, start):
  from recurrent_numerics import compare
  from torch.fx.node import Argument

  from llm_dag_tracer.semantics import check_paths
  from llm_dag_tracer.tracer import _extract_graph_ir

  def status():
    graph = _extract_graph_ir(
      ep,
      prepared,
      mode="decode" if start else "prefill",
      granularity="module",
      batch_size=2,
      seq_len=args[0].size(1),
      cache_len=start,
      fold_layers=False,
      export_strategy=strategy,
      warnings=warnings,
    )
    return check_paths(type(graph).model_validate_json(graph.model_dump_json()))[path]

  def replay():
    ep.graph_module.recompile()
    result = ep.module()(*args)
    return result[0] if start else result

  path = "cross_attention"
  assert status() == "match"
  self_attn, first, _, second = [
    n for n in ep.graph.nodes if n.target == torch.ops.aten.scaled_dot_product_attention.default
  ]
  edits: list[tuple[torch.fx.Node, int | str | None, Argument]]
  if not start:
    # Four query tokens, four source frames and four heads have identical extents.
    swaps = [arg.args[0] for arg in first.args[:3]]
    (context,) = first.users
    (out,) = context.users
    swaps.append(out)
    assert all(n.target == torch.ops.aten.transpose.int for n in swaps)
    multiplier = swaps[0].args[0].args[0]
    assert multiplier.target == torch.ops.aten.mul.Tensor
    edits = [*((n, 2, 1) for n in swaps), (multiplier, 1, 0.0), (first, "scale", 0.0)]
  else:
    edits = [(first, 1, first.args[2]), (second, 2, first.args[2])]
  norm = [n for n in ep.graph.nodes if n.target == torch.ops.aten.layer_norm.default][1]
  swaps = (*norm.args[:2], norm.args[3], norm.args[2], *norm.args[4:])
  edits.extend([(norm, 4, 0.01), (norm, None, swaps)])
  cross_count = len(edits)
  if not start:
    edits.extend([(self_attn, 1, self_attn.args[2]), (self_attn, None, self_attn.args[:3])])
  else:
    key, value = self_attn.args[1:3]
    edits.extend(
      [
        (self_attn, 1, value),
        (key, 0, [value.args[0][0], key.args[0][1]]),
        (value, 0, [value.args[0][0], key.args[0][1]]),
      ]
    )
  for index, (node, port, wrong) in enumerate(edits):
    if index == cross_count:
      path = "decoder_self_attention"
      assert status() == "match"
    saved = node.args, node.kwargs
    if port is None:
      assert isinstance(wrong, tuple)
      node.args = wrong
    elif isinstance(port, str):
      node.update_kwarg(port, wrong)
    else:
      node.update_arg(port, wrong)
    changed = replay()
    assert status() == "mismatch"
    with pytest.raises(NumericalConflict, match="maximum absolute error"):
      compare("changed.logits", changed, target)
    node.args, node.kwargs = saved
    assert torch.equal(replay(), original)
    assert status() == "match"


@torch.no_grad()
def test_bart_cross_attention_cache_replay():
  from transformers import BartConfig

  cfg = BartConfig(
    d_model=32,
    encoder_layers=1,
    decoder_layers=2,
    encoder_attention_heads=2,
    decoder_attention_heads=4,
    encoder_ffn_dim=48,
    decoder_ffn_dim=64,
    vocab_size=128,
    architectures=["BartForConditionalGeneration"],
  )
  replay_seq2seq(cfg)


def t5_numerical_config(family):
  from transformers import AutoConfig

  # A four-token prompt crosses the exact/log boundary and decode reaches the cap.
  return AutoConfig.for_model(
    family,
    d_model=32,
    num_heads=2,
    d_kv=8,
    num_layers=1,
    num_decoder_layers=2,
    d_ff=64,
    vocab_size=128,
    decoder_start_token_id=0,
    relative_attention_num_buckets=4,
    relative_attention_max_distance=4,
  )


@pytest.mark.parametrize(
  "family,seed",
  [("t5", 665), ("mt5", 665), ("mt5", 666), ("mt5", 667), ("umt5", 665), ("longt5", 665)],
)
@torch.no_grad()
def test_t5_fp64_cache_replay(family, seed):
  records = replay_seq2seq(t5_numerical_config(family), seed)
  if family == "mt5":
    assert len(records) == 7
    for name, stages in records.items():
      assert len(stages) == 21
      assert stages["decoder.embed_tokens"]["max"] == 0
      assert stages["decoder.block.0.layer.0.layer_norm"]["max"] > 0
      first = next((s for s in stages if stages[s]["failures"]), None)
      assert first in (None, "lm_head"), (name, first, stages.get(first))
      print(seed, name, first, stages["lm_head"])


@pytest.mark.parametrize("family", ["t5", "mt5", "umt5", "longt5"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("seed", [665, 666, 667, 668, 669, 670])
def test_t5_precision(family, dtype, seed):
  from attention_numerics import t5_precision

  cfg = t5_numerical_config(family)
  report = t5_precision(cfg, seed, dtype)
  assert len(report) == 27
  assert {v["device"] for v in report.values()} == {"cpu"}
  assert {v["dtype"] for v in report.values()} == {str(dtype)}
  # Freeze the next powers of two above twice the 665–667 maxima in epsilon units.
  eps = torch.finfo(dtype).eps
  absolute, relative = (32, 8) if dtype == torch.float32 else (16, 4)

  def within_budget(name, row):
    unit = cfg.d_model**0.5 if family == "mt5" and name.endswith(".logits") else 1
    return row["absolute"] <= absolute * eps * unit and row["relative"] <= relative * eps

  for name, row in report.items():
    assert within_budget(name, row), (name, row)
  if seed >= 668:
    changed = t5_precision(t5_numerical_config(family), seed, dtype, wrong_key=True)
    for stage in ("prefill", "decode.1", "decode.2"):
      for field in ("logits", "key_0"):
        name = f"{stage}.{field}"
        assert not within_budget(name, changed[name]), (name, changed[name])
    assert report == t5_precision(t5_numerical_config(family), seed, dtype)


def replay_seq2seq(cfg, seed=665):
  from copy import deepcopy

  from attention_numerics import mt5_stages, seq2seq_reference
  from recurrent_numerics import compare
  from transformers import AutoModelForSeq2SeqLM

  from llm_dag_tracer.meta_loader import prepare_meta_model
  from llm_dag_tracer.semantics import check_paths
  from llm_dag_tracer.tracer import _export_program, _extract_graph_ir

  def status(export, prepared, start):
    ep, strategy, warnings = export
    graph = _extract_graph_ir(
      ep,
      prepared,
      mode="decode" if start else "prefill",
      granularity="module",
      batch_size=2,
      seq_len=1 if start else 4,
      cache_len=start,
      fold_layers=False,
      export_strategy=strategy,
      warnings=warnings,
    )
    return check_paths(type(graph).model_validate_json(graph.model_dump_json()), t5_config=cfg)

  bart = cfg.model_type == "bart"

  def compare_logits(name, actual, expected):
    # mT5 omits the 1/sqrt(d_model) factor. Keep the same error budget
    # in normalized units on both sides, including the live fault replay.
    if cfg.model_type == "mt5":
      unit = cfg.d_model**0.5
      compare(name, actual / unit, expected / unit)
      # Also retain the unscaled logits check at PyTorch's FP32 tolerance.
      torch.testing.assert_close(actual, expected.float())
      return
    return compare(name, actual, expected)

  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(seed)
    model = AutoModelForSeq2SeqLM.from_config(cfg).eval()
    if bart:
      model.final_logits_bias.uniform_(-0.1, 0.1)
    ids = torch.randint(4, 128, (2, 6))
    memory = torch.randn(2, 5, 32)
  weights = deepcopy(model).double()
  records = {}
  history = {}
  for step in range(3):
    end = 4 + step
    start = end - 1 if step else 0
    output = model(encoder_outputs=(memory,), decoder_input_ids=ids[:, :end], use_cache=True)
    states = {}
    for label, bank in (
      ("", output.cache.self_attention_cache),
      ("cross_", output.cache.cross_attention_cache),
    ):
      for i, layer in enumerate(bank.layers):
        states[f"{label}key_{i}"] = layer.keys
        states[f"{label}value_{i}"] = layer.values
    reference, expected = seq2seq_reference(weights, ids[:, :end], memory.double())
    compare_logits("direct.logits", output.logits, reference)
    if cfg.model_type == "mt5":
      records[f"direct.{end}"] = mt5_stages(
        weights, ids[:, :end], memory, output.logits, model=model, cache=True
      )
    assert states.keys() == expected.keys()
    if not step:
      history = states
    # The prefill wrapper takes equal prompt and memory lengths. For decode
    # seed the official cache from a separate prefix with five source frames.
    context = memory if step else memory[:, :end]
    if not step:
      reference, _ = seq2seq_reference(weights, ids[:, :end], context.double())
      prompt = model(encoder_outputs=(context,), decoder_input_ids=ids[:, :end], use_cache=False)
      compare_logits("prompt.logits", prompt.logits, reference)
      if cfg.model_type == "mt5":
        records["prompt"] = mt5_stages(weights, ids[:, :end], context, prompt.logits, model=model)
    prepared = prepare_meta_model(
      cfg,
      component="decoder",
      mode="decode" if step else "prefill",
      batch_size=2,
      seq_len=context.size(1),
      cache_len=start,
      fold_layers=False,
    )
    prepared.wrapper.get_submodule("m").load_state_dict(deepcopy(model.state_dict()), assign=True)
    inputs = {"decoder_input_ids": ids[:, start:end], "encoder_hidden_states": context}
    if step:
      inputs.update({f"past_{k}": v for k, v in history.items()})
    assert set(inputs) == set(prepared.input_names)
    args = tuple(inputs[n] for n in prepared.input_names)
    for t, spec in zip(args, prepared.example_inputs, strict=True):
      assert t.shape == spec.shape and t.dtype == spec.dtype
    prepared.example_inputs = tuple(torch.zeros_like(t) for t in args)
    export = _export_program(prepared)
    ep, strategy, _ = export
    assert strategy == "export_non_strict"

    def replay(ep=ep, args=args, prepared=prepared, step=step):
      ep.graph_module.recompile()
      values = ep.module()(*args)
      return dict(zip(prepared.output_names, values if step else (values,), strict=True))

    result = replay()
    target = reference[:, start:]
    compare_logits("export.logits", result["logits"], target)
    if cfg.model_type == "mt5":
      records[f"export.{end}"] = mt5_stages(
        weights, ids[:, :end], context, result["logits"], program=ep.module(), args=args
      )
    for name, value in states.items():
      if step and not name.startswith("cross_"):
        history[name] = result["present_" + name]
      torch.testing.assert_close(history[name], value, atol=2e-6, rtol=2e-5)
      compare(name, history[name], expected[name])

    if bart:
      sites = [
        (n, 1, n.args[2])
        for n in ep.graph.nodes
        if n.target == torch.ops.aten.scaled_dot_product_attention.default
      ]
    else:
      from torch.fx import Node

      products = [n for n in ep.graph.nodes if n.target == torch.ops.aten.matmul.default]
      assert len(products) == 8
      sites = []
      for scores, context_product in zip(products[::2], products[1::2], strict=True):
        transpose = scores.args[1]
        assert isinstance(transpose, Node) and transpose.target == torch.ops.aten.transpose.int
        sites.append((transpose, 0, context_product.args[1]))
      paths = status(export, prepared, start)
      assert paths["relative_position_bias"] == paths["t5_block"] == "match"
    for (node, port, replacement), path in zip(
      sites[:2], ("decoder_self_attention", "cross_attention"), strict=True
    ):
      assert status(export, prepared, start)[path] == "match"
      key = node.args[port]
      node.update_arg(port, replacement)
      changed = replay()
      assert status(export, prepared, start)[path] == "mismatch"
      with pytest.raises(NumericalConflict, match="maximum absolute error"):
        compare_logits("changed.logits", changed["logits"], target)
      node.update_arg(port, key)
      restored = replay()
      assert all(torch.equal(value, restored[k]) for k, value in result.items())
      assert status(export, prepared, start)[path] == "match"
  return records


@pytest.mark.parametrize("family", ["t5", "mt5", "umt5", "longt5"])
@pytest.mark.parametrize("base", [False, True])
@torch.no_grad()
def test_t5_cached_decoder_export(family, base):
  from transformers import AutoConfig

  from llm_dag_tracer.meta_loader import prepare_meta_model

  cfg = AutoConfig.for_model(
    family,
    d_model=32,
    d_kv=8,
    num_heads=2,
    num_layers=1,
    num_decoder_layers=2,
    d_ff=64,
    vocab_size=128,
    decoder_start_token_id=0,
  )
  cfg._attn_implementation = "eager"
  check_cached_export(cfg, base)
  with pytest.raises(ValueError, match="decode"):
    prepare_meta_model(cfg, component="text_encoder", mode="decode")


@pytest.mark.parametrize("family", ["m2m_100", "marian", "pegasus_x"])
@pytest.mark.parametrize("base", [False, True])
@torch.no_grad()
def test_translation_cached_decoder_export(family, base):
  from transformers import AutoConfig

  from llm_dag_tracer import trace_model

  cfg = AutoConfig.for_model(
    family,
    d_model=32,
    encoder_layers=1,
    decoder_layers=2,
    encoder_attention_heads=2,
    decoder_attention_heads=4,
    encoder_ffn_dim=48,
    decoder_ffn_dim=64,
    vocab_size=128,
    pad_token_id=0,
    decoder_start_token_id=1,
  )
  if family == "marian":
    cfg.share_encoder_decoder_embeddings = False
    cfg.decoder_vocab_size = 96
  model = check_cached_export(cfg, base)
  reports = []
  for folded in (True, False):
    ir = trace_model(
      cfg.to_dict(),
      component="decoder",
      mode="decode",
      batch_size=2,
      cache_len=3,
      seq_len=5,
      fold_layers=folded,
      enrich=False,
    )
    assert ir.model.resolved_class == type(model).__name__
    assert ir.model.vocab_size == (96 if family == "marian" else 128)
    if family == "marian":
      assert ir.model.config_sources["vocab_size"] == "declared:decoder_vocab_size"
    assert ir.inputs[2].shape == [2, 4, 3, 8] and ir.inputs[4].shape == [2, 4, 5, 8]
    assert ir.outputs[1].shape == [2, 4, 4, 8]
    parent, cache = ir.summary.seq2seq_params, ir.summary.kv_cache
    assert parent and parent.unique == sum(p.numel() for p in model.parameters())
    assert cache and cache.total_bytes_per_token == 512 and cache.fixed_state_bytes == 2560
    reports.append((parent, cache, ir.summary.full_flops))
  assert reports[0] == reports[1]


def check_cached_export(cfg, base):
  from copy import deepcopy

  from transformers import AutoModel, AutoModelForSeq2SeqLM

  from llm_dag_tracer.meta_loader import prepare_meta_model
  from llm_dag_tracer.tracer import _export_program

  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(672)
    model = (AutoModel if base else AutoModelForSeq2SeqLM).from_config(cfg).eval()
    if hasattr(model, "final_logits_bias"):
      model.final_logits_bias.normal_()
    ids = torch.randint(3, model.get_decoder().embed_tokens.num_embeddings, (2, 6))
    memory = torch.randn(2, 4, 32)
  cfg.architectures = [type(model).__name__]
  history = {}
  for end in (4, 5, 6):
    start = end - 1 if end > 4 else 0
    expected = model(encoder_outputs=(memory,), decoder_input_ids=ids[:, :end], use_cache=True)
    prepared = prepare_meta_model(
      cfg,
      component="decoder",
      mode="decode" if start else "prefill",
      batch_size=2,
      seq_len=4,
      cache_len=start,
      fold_layers=False,
    )
    prepared.wrapper.get_submodule("m").load_state_dict(deepcopy(model.state_dict()), assign=True)
    if cfg.model_type == "m2m_100":
      # The sinusoidal table is a non-persistent buffer outside state_dict.
      table = "decoder.embed_positions" if base else "model.decoder.embed_positions"
      positions = prepared.wrapper.get_submodule("m." + table)
      positions.weights = model.get_buffer(table + ".weights").clone()
    inputs = {"decoder_input_ids": ids[:, start:end], "encoder_hidden_states": memory}
    if start:
      inputs.update({"past_" + k: v for k, v in history.items()})
    assert set(inputs) == set(prepared.input_names)
    args = tuple(inputs[name] for name in prepared.input_names)
    for value, spec in zip(args, prepared.example_inputs, strict=True):
      assert value.shape == spec.shape and value.dtype == spec.dtype
    prepared.example_inputs = tuple(torch.zeros_like(t) for t in args)
    ep, strategy, _ = _export_program(prepared)
    assert strategy == "export_non_strict"
    values = ep.module()(*args)
    results = dict(zip(prepared.output_names, values if start else (values,), strict=True))
    role = "last_hidden_state" if base else "logits"
    torch.testing.assert_close(
      results[role], getattr(expected, role)[:, start:], atol=2e-5, rtol=2e-5
    )
    for prefix, bank in (
      ("", expected.cache.self_attention_cache),
      ("cross_", expected.cache.cross_attention_cache),
    ):
      assert len(bank.layers) == 2
      for i, layer in enumerate(bank.layers):
        for name, value in (("key", layer.keys), ("value", layer.values)):
          slot = f"{prefix}{name}_{i}"
          if not start:
            history[slot] = value
          elif not prefix:
            history[slot] = results["present_" + slot]
          torch.testing.assert_close(history[slot], value, atol=2e-5, rtol=2e-5)
  return model


@torch.no_grad()
def test_longt5_transient_global_cpu():
  """Independent FP64 per-query calculation with partial and padded groups."""
  import math

  from transformers import LongT5Config
  from transformers.models.longt5.modeling_longt5 import LongT5TransientGlobalAttention

  cfg = LongT5Config(
    d_model=16,
    d_kv=4,
    num_heads=2,
    local_radius=3,
    global_block_size=3,
    relative_attention_num_buckets=8,
    relative_attention_max_distance=8,
  )
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(696)
    layer = LongT5TransientGlobalAttention(cfg, has_relative_attention_bias=True).eval()
    x = torch.randn(2, 8, 16)
    layer.global_input_layer_norm.weight.uniform_(0.5, 1.5)
  mask = torch.arange(8)[None, :] < torch.tensor([[8], [5]])
  output, _, probs = layer(x, mask=mask.long(), output_attentions=True)
  assert probs.shape == (2, 2, 2, 4, 14)
  changed = x.clone()
  changed[~mask] += 100
  replay = layer(changed, mask=mask.long())[0]
  torch.testing.assert_close(replay[mask], output[mask], atol=0, rtol=0)

  def project(tensor, proj):
    return (tensor @ proj.weight.double().T).view(-1, 2, 4)

  def bucket(offset):
    # Eight bidirectional bins. Distances 0 and 1 are exact, then logarithmic.
    d = abs(offset)
    magnitude = d if d < 2 else min(3, 2 + int(2 * math.log(d / 2, 4)))
    return magnitude + (4 if offset > 0 else 0)

  for b, length in enumerate((8, 5)):
    tokens = x[b, :length].double()
    groups = length // 3
    sums = torch.stack(
      [tokens[3 * j : 3 * j + 3 if j + 1 < groups else length].sum(0) for j in range(groups)]
    )
    norm = sums * (sums.square().mean(-1, keepdim=True) + cfg.layer_norm_epsilon).rsqrt()
    side = norm * layer.global_input_layer_norm.weight.double()
    for i in range(length):
      local = list(range(max(0, i - 3), min(length, i + 4)))
      group = min(i // 3, groups - 1)
      kv = torch.cat((tokens[local], side))
      q = project(tokens[i], layer.q)
      scores = (q * project(kv, layer.k)).sum(-1)
      local_bias = layer.relative_attention_bias.weight[[bucket(j - i) for j in local]]
      global_bias = layer.global_relative_attention_bias.weight[
        [bucket(j - group) for j in range(groups)]
      ]
      weights = (scores + torch.cat((local_bias, global_bias)).double()).softmax(0)
      context = (weights[..., None] * project(kv, layer.v)).sum(0)
      expected = context.flatten() @ layer.o.weight.double().T
      slots = [j - (i // 4 - 1) * 4 for j in local] + list(range(12, 12 + groups))
      full = torch.zeros(2, 14, dtype=torch.float64)
      full[:, slots] = weights.T
      torch.testing.assert_close(probs[b, i // 4, :, i % 4].double(), full, atol=2e-6, rtol=2e-5)
      torch.testing.assert_close(output[b, i].double(), expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("fault", ["ids", "weights", "reorder", "missing"])
def test_dispatch_with_equal_outputs(monkeypatch, fault):
  import attention_numerics as a

  model, ids = a.fixture("moe", 7)
  experts = model.model.layers[1].mlp.experts
  with torch.no_grad():
    experts.down_proj.zero_()

  def change(module, args):
    x, indices, weights = args
    if fault == "ids":
      return x, indices.roll(1, 0), weights
    if fault == "weights":
      return x, indices, weights.flip(1)
    return x, indices.flip(1), weights.flip(1)

  if fault == "missing":
    # Preserve the numerical output while bypassing the expert boundary.
    monkeypatch.setattr(type(experts), "__call__", type(experts).forward)
  else:
    experts.register_forward_pre_hook(change)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  if fault == "reorder":
    assert len(a.check_decoder("moe", 7)) == 51
  elif fault == "missing":
    with pytest.raises(ValueError, match="missing.*dispatch") as err:
      a.check_decoder("moe", 7)
    assert not isinstance(err.value, NumericalConflict)
  else:
    with pytest.raises(NumericalConflict, match=f"dispatch.{fault}"):
      a.check_decoder("moe", 7)


@pytest.mark.parametrize("case", ["moe", "moe_raw"])
@pytest.mark.parametrize("repeat", [False, True])
@torch.no_grad()
def test_measured_expert_work(case, repeat):
  from copy import deepcopy

  import attention_numerics as a
  from torch.utils.flop_counter import FlopCounterMode

  model, ids = a.fixture(case, 7)
  model.set_experts_implementation("eager")
  if repeat:
    # All tokens and their causal histories are identical up to repeated copies.
    ids.fill_(ids[0, 0].item())
  mask, pos = a.layout(case, ids)
  routing = {}
  with FlopCounterMode(display=False) as counter:
    a.eager_prefix(model, deepcopy(model).double(), ids, mask, pos, (7, 1, 1), routing=routing)
  counts = counter.get_flop_counts()
  name = type(model).__name__ + ".model.layers.1.mlp."
  assert list(routing) == ["prefill", "decode.1", "decode.2"]
  per_expert = 3 * 48 * 24
  for stage, row in routing.items():
    tokens = 14 if stage == "prefill" else 2
    hits = row["expert_hits"]
    assert len(hits) == 12 and sum(hits) == 3 * tokens
    unique = sum(n > 0 for n in hits)
    if repeat:
      assert sorted(hits) == [0] * 9 + [tokens] * 3
    elif stage == "prefill":
      assert unique == 9
    assert row["routed_slots_per_token"] == 3 * per_expert
    assert row["routed_unique_params"] == unique * per_expert
    assert row["shared_params"] == 2 * per_expert
    assert row["routed_macs"] == 3 * tokens * per_expert
    assert row["shared_macs"] == 2 * tokens * per_expert
  for branch, field in (("experts", "routed_macs"), ("shared_experts", "shared_macs")):
    assert sum(counts[name + branch].values()) == 2 * sum(r[field] for r in routing.values())


@pytest.mark.parametrize("branch", ["gate", "experts", "shared_experts"])
def test_duplicate_expert_work(monkeypatch, branch):
  import attention_numerics as a

  model, ids = a.fixture("moe", 7)
  block = model.model.layers[1].mlp
  target = getattr(block, branch)

  def duplicate(module, args, output):
    handle.remove()
    module(*args)

  handle = target.register_forward_hook(duplicate)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  with pytest.raises(NumericalConflict, match="duplicate"):
    a.check_decoder("moe", 7)


@pytest.mark.parametrize(
  "case",
  [
    "llama",
    "moe",
    "bamba",
    "qwen2",
    "mistral",
    "qwen3",
    "qwen2_padded",
    "mistral_padded",
    "qwen3_window",
  ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("seed", [717, 718, 719, 720, 721, 722])
def test_causal_precision(case, dtype, seed):
  from attention_numerics import causal_precision

  report = causal_precision(case, seed, dtype)
  padded = case in ("qwen2_padded", "mistral_padded", "qwen3_window")
  if padded:
    other = [10, 11, 11, 12] if case == "qwen3_window" else [10, 11, 12, 12]
    assert report["positions"] == [[[2, 3, 4, 5], other], [[6], [13]], [[7], [14]]]
  else:
    assert report["positions"] == [[[0, 1, 2, 3]] * 2, [[4]] * 2, [[5]] * 2]
  # Frozen from the 717–719 maxima before measuring 720–722.
  limits = {
    "llama": {torch.float32: (4, 4), torch.bfloat16: (2, 2), torch.float16: (1, 2)},
    "qwen2": {torch.float32: (4, 4), torch.bfloat16: (2, 2), torch.float16: (1, 2)},
    "mistral": {torch.float32: (4, 4), torch.bfloat16: (1, 2), torch.float16: (1, 2)},
    "qwen3": {torch.float32: (16, 4), torch.bfloat16: (8, 2), torch.float16: (8, 2)},
    "qwen2_padded": {torch.float32: (2, 4), torch.bfloat16: (2, 2), torch.float16: (1, 2)},
    "mistral_padded": {torch.float32: (4, 4), torch.bfloat16: (1, 2), torch.float16: (1, 2)},
    "qwen3_window": {torch.float32: (16, 4), torch.bfloat16: (8, 2), torch.float16: (8, 4)},
    "moe": {torch.float32: (16, 4), torch.bfloat16: (4, 2), torch.float16: (8, 2)},
    "bamba": {torch.float32: (8, 16), torch.bfloat16: (4, 4), torch.float16: (4, 4)},
  }
  absolute, relative = limits[case][dtype]
  eps = torch.finfo(dtype).eps

  def within(row):
    return row["absolute"] <= absolute * eps and row["relative"] <= relative * eps

  rows = report["errors"]
  dense = padded or case in ("llama", "qwen2", "mistral", "qwen3")
  if dense:
    assert set(rows) == {
      f"{stage}.{field}"
      for stage in ("prefill", "decode.1", "decode.2")
      for field in ("logits", "query_0", "key_0", "value_0", "query_1", "key_1", "value_1")
    }
  else:
    assert len(rows) == 3 * (13 if case == "moe" else 9)
  for name, row in rows.items():
    assert row["device"] == "cpu"
    assert row["dtype"] == str(torch.float32 if "recurrent" in name else dtype)
    assert within(row), (name, row)
  for observed in report["operators"].values():
    for op in ("_softmax", "rsqrt", "mean"):
      assert observed[op] == ["torch.float32"]
    assert set(observed["mm"]) == ({str(dtype), "torch.float32"} if case == "moe" else {str(dtype)})
    assert str(dtype) in observed["bmm"]
    if case in ("qwen2", "qwen2_padded"):
      assert observed["addmm"] == [str(dtype)]
  if seed >= 720:
    changed = causal_precision(case, seed, dtype, erase=True)["errors"]
    cache = {"moe": "kv_latent_0", "bamba": "conv_0"}.get(case, "key_0")
    for step in ("prefill", "decode.1", "decode.2"):
      assert not within(changed[f"{step}.{cache}"])
    # The final logits miss these BF16 erasures even though every key check fails.
    missed = (
      case.removesuffix("_padded") in ("llama", "qwen2", "mistral") and dtype == torch.bfloat16
    )
    assert within(changed["decode.2.logits"]) == missed
    if dense:
      for field in ("query", "value"):
        changed = causal_precision(case, seed, dtype, erase=field)["errors"]
        for step in ("prefill", "decode.1", "decode.2"):
          assert not within(changed[f"{step}.{field}_0"])
          assert changed[f"{step}.key_0"] == rows[f"{step}.key_0"]
          if missed and field == "query" and step != "prefill":
            assert all(
              within(changed[f"{step}.{name}"])
              for name in ("key_0", "value_0", "key_1", "value_1", "logits")
            )
    assert report == causal_precision(case, seed, dtype)


@pytest.mark.parametrize("case", ["qwen2_padded", "mistral_padded", "qwen3_window"])
@pytest.mark.parametrize("fault", ["mask", "length"])
def test_causal_precision_padding(case, fault, monkeypatch):
  from attention_numerics import causal_precision
  from transformers import MistralForCausalLM, Qwen2ForCausalLM, Qwen3ForCausalLM

  cls = {
    "qwen2_padded": Qwen2ForCausalLM,
    "mistral_padded": MistralForCausalLM,
    "qwen3_window": Qwen3ForCausalLM,
  }[case]
  forward = cls.forward
  clean = causal_precision(case, 717, torch.float32)

  def change(module, *args, **kwargs):
    mask = kwargs["attention_mask"]
    gap = 2 if case == "qwen3_window" else 3
    assert (mask == 0).nonzero().tolist() == [[0, 0], [1, gap]]
    if mask.size(1) == 5 and fault == "mask":
      mask[1, gap] = 1
    out = forward(module, *args, **kwargs)
    if mask.size(1) == 5 and fault == "length":
      layer = out.cache.layers[0]
      layer.keys = layer.keys[:, :, 1:]
    return out

  with monkeypatch.context() as patch:
    patch.setattr(cls, "forward", change)
    field = "key_0" if fault == "length" else "probabilities_0"
    with pytest.raises(NumericalConflict, match=f"decode.1.{field}"):
      causal_precision(case, 717, torch.float32)
  assert causal_precision(case, 717, torch.float32) == clean


@pytest.mark.parametrize(
  "case", ["llama", "qwen2", "mistral", "qwen3", "qwen2_padded", "mistral_padded", "qwen3_window"]
)
@pytest.mark.parametrize("layer", [0, 1])
def test_causal_precision_scale(case, layer, monkeypatch):
  import attention_numerics as a

  build = a.AutoModelForCausalLM.from_config
  clean = a.causal_precision(case, 717, torch.bfloat16)

  def change(*args, **kwargs):
    model = build(*args, **kwargs)
    model.model.layers[layer].self_attn.scaling *= 2
    return model

  with monkeypatch.context() as patch:
    patch.setattr(a.AutoModelForCausalLM, "from_config", change)
    with pytest.raises(NumericalConflict, match=f"prefill.probabilities_{layer}.*scale"):
      a.causal_precision(case, 717, torch.bfloat16)
  assert a.causal_precision(case, 717, torch.bfloat16) == clean


@pytest.mark.parametrize("fault", ["missing", "duplicate", "rescale"])
def test_causal_precision_softmax(monkeypatch, fault):
  from attention_numerics import causal_precision
  from torch.nn import functional as F

  softmax = F.softmax
  clean = causal_precision("mistral", 720, torch.float16)

  def change(x, *args, **kwargs):
    if x.size(-2) == 1:
      if fault == "missing":
        return x.float().log_softmax(-1).exp()
      if fault == "duplicate":
        softmax(x, *args, **kwargs)
      else:
        x = x * 2
    return softmax(x, *args, **kwargs)

  with monkeypatch.context() as patch:
    patch.setattr(F, "softmax", change)
    with pytest.raises(ValueError, match="decode.1.probabilities_0") as error:
      causal_precision("mistral", 720, torch.float16)
    assert isinstance(error.value, NumericalConflict) == (fault != "missing")
  assert causal_precision("mistral", 720, torch.float16) == clean


@pytest.mark.parametrize("fault", ["missing", "duplicate", "shift"])
def test_causal_precision_score_input(monkeypatch, fault):
  from attention_numerics import causal_precision

  matmul = torch.matmul

  def change(x, y):
    if x.shape == (2, 4, 1, 12) and y.size(-1) == 5:
      if fault == "missing":
        # Equivalent individual products leave no batched score observation.
        return torch.stack([a @ b for a, b in zip(x.flatten(0, 1), y.flatten(0, 1))]).view(
          2, 4, 1, 5
        )
      if fault == "duplicate":
        matmul(x, y)
      else:
        x = x.flip(0)
    return matmul(x, y)

  clean = causal_precision("qwen2", 717, torch.bfloat16)
  with monkeypatch.context() as patch:
    patch.setattr(torch, "matmul", change)
    if fault == "shift":
      changed = causal_precision("qwen2", 717, torch.bfloat16)["errors"]
      assert changed["decode.1.query_0"]["relative"] > 0.5
      assert changed["decode.1.key_0"] == clean["errors"]["decode.1.key_0"]
    else:
      with pytest.raises(ValueError, match="decode.1.query_0") as error:
        causal_precision("qwen2", 717, torch.bfloat16)
      assert isinstance(error.value, NumericalConflict) == (fault == "duplicate")
  assert causal_precision("qwen2", 717, torch.bfloat16) == clean


@pytest.mark.parametrize("fault", ["missing", "extra"])
def test_causal_precision_cache_evidence(monkeypatch, fault):
  import recurrent_numerics as shared
  from attention_numerics import causal_precision

  states = shared.native_states

  def change(out):
    if out.logits.size(1) == 1 and fault == "missing":
      out.cache.layers[1].values = None
    observed = states(out)
    if out.logits.size(1) == 1 and fault == "extra":
      observed["key_2"] = observed["key_0"]
    return observed

  clean = causal_precision("mistral", 717, torch.bfloat16)
  with monkeypatch.context() as patch:
    patch.setattr(shared, "native_states", change)
    field = "value_1" if fault == "missing" else "key_2"
    with pytest.raises(ValueError, match=f"decode.1.*{field}") as error:
      causal_precision("mistral", 717, torch.bfloat16)
    assert isinstance(error.value, NumericalConflict) == (fault == "extra")
  assert causal_precision("mistral", 717, torch.bfloat16) == clean


def test_bamba_implicit_decode_positions():
  from attention_numerics import causal_precision

  report = causal_precision("bamba", 717, torch.float32, implicit=True)
  rows = report["errors"]
  assert rows["prefill.logits"]["absolute"] < 1e-6
  assert rows["decode.1.value_1"]["absolute"] < 1e-6
  if report["positions"][1:] == [[[0]], [[0]]]:
    assert rows["decode.1.key_1"]["absolute"] > 0.5
    assert rows["decode.2.logits"]["absolute"] > 1e-5
  else:
    assert report["positions"][1:] == [[[4]], [[5]]]
    assert max(row["absolute"] for row in rows.values()) < 1e-5


@pytest.mark.parametrize("case", ["qwen2", "mistral", "qwen3_window", "bamba"])
def test_greedy_context_boundary(case):
  from attention_numerics import greedy_boundary

  original = greedy_boundary(case)
  reverse = greedy_boundary(case, reverse=True)
  assert original["tokens"] == reverse["tokens"][::-1]
  assert original["positions"] == [[i, i + 2] for i in range(6)]
  assert reverse["positions"] == [[i + 2, i] for i in range(6)]
  for report in (original, reverse):
    assert report["full_lengths"] == ([] if case == "mistral" else [3, 4, 5, 6, 7, 8])
    assert report["window_lengths"] == {"qwen3_window": [3] * 6, "mistral": [2] * 6}.get(case, [])
    assert len(report["errors"]) == 2 * 6 * (9 if case == "bamba" else 5)
    assert "boundary.row1.value_1" in report["errors"]


@pytest.mark.parametrize(
  "case,field",
  [
    ("qwen3_window", "key_0"),
    ("qwen3_window", "value_1"),
    ("bamba", "conv_0"),
    ("bamba", "recurrent_2"),
    ("bamba", "positions"),
    ("qwen3_window", "length"),
    ("bamba", "batch"),
    ("qwen2", "key_0"),
    ("qwen2", "length"),
    ("mistral", "value_1"),
    ("mistral", "length"),
  ],
)
def test_greedy_boundary_fault(monkeypatch, case, field):
  from attention_numerics import greedy_boundary
  from recurrent_numerics import native_states
  from transformers import BambaModel, MistralModel, Qwen2Model, Qwen3Model
  from transformers.cache_utils import DynamicLayer

  if field == "positions":
    from transformers.models.bamba.modeling_bamba import BambaRotaryEmbedding

    forward = BambaRotaryEmbedding.forward

    def reset(module, x, position_ids):
      if position_ids.shape == (2, 1) and position_ids.max() == 4:
        position_ids[0] = 0
      return forward(module, x, position_ids)

    monkeypatch.setattr(BambaRotaryEmbedding, "forward", reset)
  else:
    cls = {
      "qwen3_window": Qwen3Model,
      "bamba": BambaModel,
      "mistral": MistralModel,
      "qwen2": Qwen2Model,
    }[case]
    forward = cls.forward

    def swap(module, *args, **kwargs):
      out = forward(module, *args, **kwargs)
      assert out.cache is not None
      if out.cache.get_seq_length(layer_idx=1) == 5:
        layer = out.cache.layers[1]
        assert isinstance(layer, DynamicLayer) and layer.keys is not None
        if field == "length":
          layer.keys = layer.keys[:, :, :-1]
        elif field == "batch":
          layer.keys = torch.cat([layer.keys, layer.keys[:1]])
        else:
          value = native_states(out)[field]
          value.copy_(value.flip(0))
      return out

    monkeypatch.setattr(cls, "forward", swap)
  with pytest.raises(NumericalConflict, match=f"decode.2.*{field}"):
    greedy_boundary(case)
  monkeypatch.undo()
  greedy_boundary(case)


@pytest.mark.parametrize("case", ["qwen2", "mistral"])
@pytest.mark.parametrize("fault", ["missing", "missing_key", "swap"])
def test_greedy_pending_token_cache(case, fault, monkeypatch):
  import recurrent_numerics as shared
  from attention_numerics import greedy_boundary

  states = shared.native_states

  def change(out):
    if out.cache.get_seq_length(layer_idx=1) == 8:
      layer = out.cache.layers[1]
      if fault == "missing_key":
        layer.keys = None
      else:
        layer.values = None if fault == "missing" else layer.values.flip(0)
    return states(out)

  with monkeypatch.context() as patch:
    patch.setattr(shared, "native_states", change)
    field = "key_1" if fault == "missing_key" else "value_1"
    with pytest.raises(ValueError, match=f"boundary.*{field}") as error:
      greedy_boundary(case)
    assert isinstance(error.value, NumericalConflict) == (fault == "swap")
  greedy_boundary(case)


def test_missing_rotary_boundary(monkeypatch):
  from attention_numerics import greedy_boundary
  from transformers.models.bamba.modeling_bamba import BambaRotaryEmbedding

  monkeypatch.setattr(BambaRotaryEmbedding, "__call__", BambaRotaryEmbedding.forward)
  with pytest.raises(ValueError, match="missing.*positions") as err:
    greedy_boundary("bamba")
  assert not isinstance(err.value, NumericalConflict)


MLA_EXPORTS = ("mla_complex", "mla_direct", "mla_direct_pairs", "mla_rank", "mla_rank_pairs")
UNPADDED_GQA = ("llama", "qwen2", "mistral", "qwen3")
PADDED_GQA = ("qwen2_padded", "mistral_padded", "qwen3_window")


@pytest.mark.parametrize(
  "case",
  (*UNPADDED_GQA, *PADDED_GQA, *MLA_EXPORTS, "moe", "moe_raw"),
)
@pytest.mark.parametrize("seed", range(717, 723))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("native", [False, True])
def test_sdpa_precision_handoff(case, dtype, native, seed, monkeypatch):
  import attention_numerics as a

  fixture, replay = a.fixture, a.replay_program
  routed = case in ("moe", "moe_raw")
  mla = case.startswith("mla_") or routed
  roles = ("kv_latent", "k_rope") if mla else ("key", "value")
  history = {}
  stages = []

  def remember(module, args, output):
    for i, layer in enumerate(output.cache.layers):
      if case == "mistral":
        assert layer.keys.shape == layer.values.shape == (2, 2, 2, 16)
      history[f"{roles[0]}_{i}"] = layer.keys
      history[f"{roles[1]}_{i}"] = layer.values

  def sample(*args):
    model, ids = fixture(*args)
    assert model.dtype == torch.float32
    model.register_forward_hook(remember)
    return model, ids

  def inspect(prepared, inputs, stage, vocab):
    stages.append(stage)
    if case in UNPADDED_GQA:
      assert inputs["attention_mask"].eq(1).all()
    if stage != "prefill":
      end = inputs["attention_mask"].size(1)
      if case in UNPADDED_GQA:
        positions = [end - 1] * 2 if native else [end, end + 3]
        assert inputs["position_ids"].flatten().tolist() == positions
      if case == "qwen3_window":
        gap = 6 if native else 5
        assert inputs["attention_mask"].eq(0).nonzero().tolist() == [[0, 0], [1, gap]]
        positions = [end + 1, end + 8] if native else [end, end + 3]
        assert inputs["position_ids"].flatten().tolist() == positions
      for role in (f"{name}_{i}" for name in roles for i in range(2)):
        past = inputs["past_" + role]
        assert past.dtype == dtype
        length = 2 if case in ("mistral", "mistral_padded") else end - 1
        if case in UNPADDED_GQA:
          assert past.shape == (2, 2, length, 12 if case == "qwen2" else 16)
        if case == "qwen3_window":
          if role.endswith("_0"):
            length = 3
          assert past.shape == (2, 2, length, 16)
        assert past.size(-2) == length
        if mla:
          assert past.shape == (2, 1, length, 12 if role.startswith("kv_latent") else 8)
        if native or stage == "decode.2":
          assert past is history[role]
    result = replay(prepared, inputs, stage, vocab)
    if stage != "prefill":
      for name, value in zip(prepared.output_names, result, strict=True):
        if name.startswith("present_"):
          history[name.removeprefix("present_")] = value
    return result

  monkeypatch.setattr(a, "fixture", sample)
  monkeypatch.setattr(a, "replay_program", inspect)
  prefix, chunks = (3, (2, 3, 1, 1)) if native else (7, (1, 1))
  rows = a.check_export(case, prefix, chunks, seed=seed, dtype=dtype)
  assert stages == (["decode.3", "decode.4"] if native else ["prefill", "decode.1", "decode.2"])
  operands = ("query_nope", "query_rope", "key_nope", "key_rope") if mla else ("query", "key")
  calls = {
    f"{stage}.sdpa_{layer}.{role}"
    for stage in stages
    for layer in (0, 1)
    for role in (*operands, "value", "context")
  }
  assert {name for name in rows if ".sdpa_" in name} == calls
  native_count = 43 if mla else 31
  if routed:
    all_stages = ["prefill", "decode.1", "decode.2", "decode.3", "decode.4"] if native else stages
    for stage in all_stages:
      assert rows.pop(f"{stage}.expert_ids_1") == 0
      for role in ("router_logits", "expert_weights"):
        row = rows.pop(f"{stage}.{role}_1")
        assert row["dtype"] == "torch.float32" and row["device"] == "cpu"
      branches = ("routed", "shared", "moe")
      for role in (*branches, "selected") if stage in stages else branches:
        row = rows.pop(f"{stage}.{role}_1")
        assert row["dtype"] == str(dtype) and row["device"] == "cpu"
  assert len(rows) == (native_count if native else 11) + len(calls)
  assert {name for name in rows if ".present_" in name} == {
    f"{stage}.present_{role}_{i}" for stage in stages[-2:] for role in roles for i in range(2)
  }
  assert sum("probabilities_" in name for name in rows) == (6 if native else 0)
  for row in rows.values():
    assert row["dtype"] == str(dtype) and row["device"] == "cpu"
    assert row["absolute"] > 0 and row["relative"] > 0


@pytest.mark.parametrize("fault", ["missing", "dtype", "length", "nonfinite"])
@pytest.mark.parametrize(
  "case,role",
  [
    ("mistral_padded", "key_1"),
    ("mla_rank_pairs", "k_rope_1"),
    ("qwen3_window", "value_0"),
    ("qwen3", "key_1"),
  ],
)
def test_sdpa_precision_output(fault, case, role, monkeypatch):
  import attention_numerics as a

  replay = a.replay_program

  def change(prepared, inputs, stage, vocab):
    result = replay(prepared, inputs, stage, vocab)
    if stage != "decode.3":
      return result
    values = list(result)
    slot = prepared.output_names.index("present_" + role)
    key = values[slot]
    values[slot] = {
      "missing": None,
      "dtype": key.float(),
      "length": key[:, :, 1:],
      "nonfinite": torch.full_like(key, torch.nan),
    }[fault]
    return tuple(values)

  monkeypatch.setattr(a, "replay_program", change)
  with pytest.raises(ValueError, match=f"decode.3.present_{role}") as error:
    a.check_export(case, 3, (2, 3, 1, 1), seed=717, dtype=torch.bfloat16)
  assert isinstance(error.value, NumericalConflict) == (fault in ("dtype", "length"))


@pytest.mark.parametrize("fault", ["scale", "mask", "missing", "extra"])
def test_sdpa_precision_calls(fault, monkeypatch):
  import recurrent_numerics as shared
  from attention_numerics import check_export

  export = shared._export_program
  op = torch.ops.aten.scaled_dot_product_attention.default

  def edit(prepared):
    ep, strategy, warnings = export(prepared)
    nodes = [n for n in ep.graph.nodes if n.target == op]
    assert len(nodes) == 2
    node = nodes[1]
    if fault == "scale":
      node.kwargs = {"scale": 0.5}
    elif fault == "mask":
      # Expose both padded keys and future positions.
      node.update_arg(3, None)
    elif fault == "missing":
      node.target = torch.nn.functional.scaled_dot_product_attention
    else:
      with ep.graph.inserting_before(node):
        extra = ep.graph.call_function(op, node.args, dict(node.kwargs))
        node.update_arg(0, extra)
    ep.graph_module.recompile()
    return ep, strategy, warnings

  monkeypatch.setattr(shared, "_export_program", edit)
  field = f"sdpa_1.{fault}" if fault in ("scale", "mask") else f"{fault} SDPA"
  with pytest.raises(ValueError, match=f"prefill.*{field}") as error:
    check_export("qwen2_padded", 7, seed=717, dtype=torch.bfloat16)
  assert isinstance(error.value, NumericalConflict) == (fault != "missing")


@pytest.mark.parametrize(
  "case,fault,port",
  [
    ("llama", "position", "sdpa_0.query"),
    ("qwen2", "q_proj.bias", "sdpa_0.query"),
    ("qwen2", "k_proj.bias", "sdpa_0.key"),
    ("qwen2", "v_proj.bias", "sdpa_0.value"),
    ("qwen3", "q_norm", "sdpa_0.query"),
    ("qwen3", "k_norm", "sdpa_0.key"),
  ]
  + [
    (case, fault, port)
    for case in ("qwen2_padded", "mistral_padded")
    for fault, port in (
      ("q_proj", "sdpa_0.query"),
      ("k_proj", "sdpa_0.key"),
      ("v_proj", "sdpa_0.value"),
      ("swap", "sdpa_1.value"),
      ("expose", "sdpa_0.mask"),
    )
  ],
)
def test_sdpa_precision_corruption(case, fault, port, monkeypatch):
  import attention_numerics as a

  replay = a.replay_program

  def change(prepared, inputs, stage, vocab):
    if stage == "decode.3":
      if fault == "swap":
        inputs["past_value_1"] = inputs["past_value_1"].flip(0)
      elif fault == "expose":
        inputs["attention_mask"] = torch.ones_like(inputs["attention_mask"])
      elif fault == "position":
        inputs["position_ids"] = inputs["position_ids"] + 1
      elif fault.endswith(".bias"):
        prepared.wrapper.get_parameter(f"m.model.layers.0.self_attn.{fault}").zero_()
      else:
        projection = prepared.wrapper.get_submodule(f"m.model.layers.0.self_attn.{fault}")
        for param in projection.parameters():
          param.zero_()
    return replay(prepared, inputs, stage, vocab)

  def run():
    return a.check_export(case, 3, (2, 3, 1, 1), seed=720, dtype=torch.bfloat16)

  clean = run()
  with monkeypatch.context() as patch:
    patch.setattr(a, "replay_program", change)
    with pytest.raises(NumericalConflict, match=f"decode.3.{port}"):
      run()
  assert run() == clean


@pytest.mark.parametrize("fault", ["missing", "width"])
def test_mla_sdpa_precision_operands(fault, monkeypatch):
  from attention_numerics import check_export

  errors = ExportAttention.errors

  def inspect(self, stage, expected, mask, dtype, layers):
    assert len(self.calls) == 2
    (q, k, v, visible), options, context = self.calls[1]
    assert q.shape == k.shape == (2, 4, 7, 14)
    assert v.shape == context.shape == (2, 4, 7, 10)
    assert visible.shape == (2, 1, 7, 7)
    # Losing one channel must fail before either block is compared.
    key = None if fault == "missing" else k[..., :-1]
    self.calls[1] = ((q, key, v, visible), options, context)
    return errors(self, stage, expected, mask, dtype, layers)

  monkeypatch.setattr(ExportAttention, "errors", inspect)
  with pytest.raises(ValueError, match="prefill.sdpa_1.key:") as err:
    check_export("mla_rank_pairs", 7, seed=717, dtype=torch.bfloat16)
  assert isinstance(err.value, NumericalConflict) == (fault == "width")


@pytest.mark.parametrize(
  "case,role",
  [
    ("mla_rank_pairs", role)
    for role in ("query_nope", "query_rope", "key_nope", "key_rope", "value", "mask", "scale")
  ]
  + [(case, "negate_qk") for case in MLA_EXPORTS],
)
def test_mla_sdpa_precision_edit(case, role, monkeypatch):
  import recurrent_numerics as shared
  from attention_numerics import check_export

  export = shared._export_program
  aten = torch.ops.aten

  def edit(prepared):
    ep, strategy, warnings = export(prepared)
    # Change only the second layer of the first exported decode.
    if prepared.example_inputs[prepared.input_names.index("past_kv_latent_0")].size(-2) == 8:
      node = [n for n in ep.graph.nodes if n.target == aten.scaled_dot_product_attention.default][1]
      if role == "scale":
        node.kwargs = {"scale": 10**-0.5}
      elif role == "mask":
        node.update_arg(3, None)
      elif role == "negate_qk":
        # (-Q)(-K)ᵀ preserves every score while changing both operands.
        with ep.graph.inserting_before(node):
          for index in (0, 1):
            node.update_arg(index, ep.graph.call_function(aten.neg.default, (node.args[index],)))
      else:
        operand, _, block = role.partition("_")
        index = ("query", "key", "value").index(operand)
        original = node.args[index]
        with ep.graph.inserting_before(node):
          if block:
            bounds = (-1, 0, 6) if block == "nope" else (-1, 6, 14)
            part = ep.graph.call_function(aten.slice.Tensor, (original, *bounds))
            zeros = ep.graph.call_function(aten.zeros_like.default, (part,))
            changed = ep.graph.call_function(aten.slice_scatter.default, (original, zeros, *bounds))
          else:
            changed = ep.graph.call_function(aten.zeros_like.default, (original,))
          node.update_arg(index, changed)
      ep.graph_module.recompile()
    return ep, strategy, warnings

  def run():
    return check_export(case, 3, (2, 3, 1, 1), seed=720, dtype=torch.bfloat16)

  clean = run()
  # Negating Q and K preserves the scores but breaks the exact key read
  # before the aggregate error limits on Q are evaluated.
  first = "key_rope: changed history" if role == "negate_qk" else f"{role}:"
  with monkeypatch.context() as patch:
    patch.setattr(shared, "_export_program", edit)
    with pytest.raises(NumericalConflict, match=f"decode.3.sdpa_1.{first}"):
      run()
  assert run() == clean


@pytest.mark.parametrize("role", ["kv_latent_0", "kv_latent_1", "k_rope_0", "k_rope_1"])
@pytest.mark.parametrize("step", [1, 2, 3, 4])
def test_mla_sdpa_precision_retention(role, step, monkeypatch):
  dtype = torch.bfloat16 if step % 2 else torch.float16
  check_retained_entry("mla_rank_pairs", role, step, dtype, -2, monkeypatch)


@pytest.mark.parametrize(
  "case,role,step,slot",
  [
    ("llama3_scaled", "key_0", 1, 0),
    ("llama3_scaled", "value_1", 2, -2),
    ("qwen2_padded", "key_1", 3, -2),
    ("qwen2_padded", "value_0", 4, -3),
    ("qwen3_window", "key_0", 3, -3),
    ("qwen3_window", "value_1", 4, 0),
    ("mistral", "value_0", 3, 0),
    ("mistral", "key_1", 4, 0),
  ],
)
def test_fp32_export_retention(case, role, step, slot, monkeypatch):
  check_retained_entry(case, role, step, torch.float32, slot, monkeypatch)


def check_retained_entry(case, role, step, dtype, slot, monkeypatch):
  import attention_numerics as a

  replay = a.replay_program
  port = "present_" + role

  def drift(prepared, inputs, stage, vocab):
    results = replay(prepared, inputs, stage, vocab)
    if stage != f"decode.{step}":
      return results
    outputs = list(results)
    index = prepared.output_names.index(port)
    cache = outputs[index].clone()
    past = inputs["past_" + role]
    kept = cache.size(-2) - 1
    assert kept > 0 and torch.equal(cache[:, :, :-1], past[:, :, -kept:])
    if case == "qwen2_padded" or (case == "qwen3_window" and step == 3):
      assert not inputs["attention_mask"][1, slot]
    # A retained value is copied, so even one representable step is a change.
    value = cache[1, 0, slot, 0]
    value.copy_(torch.nextafter(value, torch.full_like(value, torch.inf)))
    outputs[index] = cache
    return tuple(outputs)

  monkeypatch.setattr(a, "replay_program", drift)
  prefix, chunks = (7, (1, 1)) if step <= 2 else (3, (2, 3, 1, 1))
  with pytest.raises(NumericalConflict, match=f"decode.{step}.{port}: changed history"):
    a.check_export(case, prefix, chunks, seed=717, dtype=dtype)


def test_sdpa_precision_scope():
  from attention_numerics import check_export

  with pytest.raises(ValueError, match="uncalibrated"):
    check_export("mistral_padded", 6, dtype=torch.bfloat16)
  with pytest.raises(ValueError, match="unsupported"):
    check_export("unknown", 7, dtype=torch.float16)
  for case in (*UNPADDED_GQA, "moe", "moe_raw", "qwen3_window"):
    with pytest.raises(ValueError, match="uncalibrated"):
      check_export(case, 6, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="unsupported"):
      check_export(case, 7, dtype=torch.float64)


# T927 calibration on 717–719. Each pair bounds absolute and relative L2 error
# in epsilon units for unrotated Q, rotated Q, and cache/logit values respectively.
MLA_LIMITS = {
  "mla_complex": {
    torch.float32: ((2, 4), (2, 4), (16, 4)),
    torch.bfloat16: ((0.5, 2), (1, 2), (8, 2)),
    torch.float16: ((1, 2), (1, 2), (4, 2)),
  },
  "mla_direct": {
    torch.float32: ((2, 2), (2, 4), (16, 4)),
    torch.bfloat16: ((1, 2), (1, 2), (4, 2)),
    torch.float16: ((1, 2), (1, 2), (8, 2)),
  },
  "mla_direct_pairs": {
    torch.float32: ((2, 4), (2, 4), (16, 4)),
    torch.bfloat16: ((1, 2), (1, 2), (8, 2)),
    torch.float16: ((1, 2), (1, 2), (4, 2)),
  },
  "mla_rank": {
    torch.float32: ((1, 4), (1, 4), (16, 4)),
    torch.bfloat16: ((0.5, 2), (1, 2), (8, 2)),
    torch.float16: ((0.5, 2), (1, 2), (8, 2)),
  },
  "mla_rank_pairs": {
    torch.float32: ((1, 4), (1, 4), (8, 4)),
    torch.bfloat16: ((1, 2), (1, 2), (4, 2)),
    torch.float16: ((0.5, 2), (1, 2), (8, 2)),
  },
  "moe": {
    torch.float32: ((1, 4), (1, 4), (16, 4)),
    torch.bfloat16: ((0.5, 2), (1, 2), (4, 2)),
    torch.float16: ((0.5, 2), (1, 2), (8, 2)),
  },
  "moe_raw": {
    torch.float32: ((1, 4), (1, 4), (16, 4)),
    torch.bfloat16: ((0.5, 2), (1, 2), (4, 2)),
    torch.float16: ((0.5, 2), (1, 2), (8, 2)),
  },
}


@pytest.mark.parametrize("case", MLA_LIMITS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("seed", [717, 718, 719, 720, 721, 722])
def test_mla_precision(case, dtype, seed):
  from attention_numerics import causal_precision

  report = causal_precision(case, seed, dtype)
  stages = ("prefill", "decode.1", "decode.2")
  fields = {
    f"{role}_{i}"
    for i in (0, 1)
    for role in (
      "query_nope",
      "query_rope",
      "kv_latent",
      "k_rope",
      "expanded_key_nope",
      "expanded_key_rope",
    )
  }
  assert report["positions"] == [[[0, 1, 2, 3]] * 2, [[4]] * 2, [[5]] * 2]
  assert set(report["errors"]) == {f"{s}.{k}" for s in stages for k in fields | {"logits"}}
  nope, rope, other = MLA_LIMITS[case][dtype]
  # T929 bounds for the actual transposed key in QK, independent of the cache.
  key_nope = (1, 4) if dtype == torch.float32 else (0.5, 2)
  key_rope = (2, 4) if dtype == torch.float32 else (1, 2)
  if dtype == torch.bfloat16 and case == "mla_rank":
    key_rope = (0.5, 2)
  limits = {
    "query_nope": nope,
    "query_rope": rope,
    "expanded_key_nope": key_nope,
    "expanded_key_rope": key_rope,
  }
  eps = torch.finfo(dtype).eps
  for name, row in report["errors"].items():
    assert row["device"] == "cpu" and row["dtype"] == str(dtype)
    role = name.rsplit(".", 1)[1].rsplit("_", 1)[0]
    absolute, relative = limits.get(role, other)
    assert row["absolute"] <= absolute * eps and row["relative"] <= relative * eps, (name, row)
  for observed in report["operators"].values():
    assert str(dtype) in observed["bmm"]
    assert observed["_softmax"] == ["torch.float32"]
  if seed >= 720:
    for role, sibling in (("query_nope", "query_rope"), ("query_rope", "query_nope")):
      changed = causal_precision(case, seed, dtype, erase=role)["errors"]
      for stage in stages:
        assert changed[f"{stage}.{role}_0"]["relative"] == pytest.approx(1.0)
        for unchanged in (sibling, "kv_latent", "k_rope"):
          key = f"{stage}.{unchanged}_0"
          assert changed[key] == report["errors"][key]
    assert causal_precision(case, seed, dtype) == report


@pytest.mark.parametrize(
  "fault", ["missing", "duplicate", "layout", "latent", "rotary", "key_length"]
)
def test_mla_precision_evidence(monkeypatch, fault):
  import recurrent_numerics as shared
  from attention_numerics import causal_precision

  matmul, states = torch.matmul, shared.native_states

  def change(x, y):
    if x.shape == (2, 4, 1, 14) and y.size(-1) == 5:
      if fault == "missing":
        return (x.transpose(-1, -2) * y).sum(-2, keepdim=True)
      if fault == "duplicate":
        matmul(x, y)
      if fault == "layout":
        return matmul(x.repeat_interleave(2, 1), y.repeat_interleave(2, 1))[:, ::2]
      if fault == "key_length":
        return torch.nn.functional.pad(matmul(x, y[..., :-1]), (0, 1))
    return matmul(x, y)

  def drop(output):
    result = states(output)
    if result["key_0"].size(-2) == 5:
      result.pop("key_0" if fault == "latent" else "value_0")
    return result

  field = {"latent": "kv_latent_0", "rotary": "k_rope_0", "key_length": "expanded_key_0"}.get(
    fault, "query_0"
  )
  with monkeypatch.context() as patch:
    if fault in ("latent", "rotary"):
      patch.setattr(shared, "native_states", drop)
    else:
      patch.setattr(torch, "matmul", change)
    with pytest.raises(ValueError, match=f"decode.1.{field}") as error:
      causal_precision("mla_rank_pairs", 717, torch.bfloat16)
    assert isinstance(error.value, NumericalConflict) == (
      fault in ("duplicate", "layout", "key_length")
    )


@pytest.mark.parametrize("case", MLA_LIMITS)
@pytest.mark.parametrize("seed", [717, 718, 719, 720, 721, 722])
def test_mla_precision_expanded_key(case, seed, monkeypatch):
  from attention_numerics import causal_precision

  matmul = torch.matmul

  def erase(q, k):
    nonlocal calls
    if q.ndim == 4 and q.size(-1) == 14:
      calls += 1
      if calls % 2 == 1:
        k = k.clone()
        k[..., channels, :] = 0
    return matmul(q, k)

  clean = causal_precision(case, seed, torch.bfloat16)
  for role, sibling, channels in (
    ("nope", "rope", slice(None, 6)),
    ("rope", "nope", slice(6, None)),
  ):
    calls = 0
    with monkeypatch.context() as patch:
      patch.setattr(torch, "matmul", erase)
      changed = causal_precision(case, seed, torch.bfloat16)["errors"]
    assert calls == 6
    for stage in ("prefill", "decode.1", "decode.2"):
      assert changed[f"{stage}.expanded_key_{role}_0"]["relative"] == pytest.approx(1.0)
      for field in ("kv_latent", "k_rope", "query_nope", "query_rope", f"expanded_key_{sibling}"):
        key = f"{stage}.{field}_0"
        assert changed[key] == clean["errors"][key]
  assert causal_precision(case, seed, torch.bfloat16) == clean


@pytest.mark.parametrize("case", ["moe", "moe_raw"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("seed", range(717, 720))
@torch.no_grad()
def test_native_moe_precision(case, dtype, seed):
  from copy import deepcopy

  import attention_numerics as a

  model, ids = a.fixture(case, 3, 7, seed)
  weights = deepcopy(model).double()
  rows, history = a.eager_prefix(
    model.to(dtype), weights, ids, *a.layout(case, ids), (3, 2, 3), dtype=dtype
  )
  assert len(rows) == 51 and len(history) == 4
  for stage in ("prefill", "decode.1", "decode.2"):
    assert rows[f"{stage}.expert_ids_1"] == 0
    for role in ("router_logits", "expert_weights"):
      row = rows[f"{stage}.{role}_1"]
      assert row["dtype"] == "torch.float32" and row["absolute"] > 0
    for role in ("routed", "shared", "moe"):
      assert rows[f"{stage}.{role}_1"]["dtype"] == str(dtype)


@pytest.mark.parametrize(
  "fault,field",
  [
    ("logits", "prefill.router_logits_1: expected dtype torch.float32"),
    ("weights", "prefill.expert_weights_1: expected dtype torch.float32"),
    ("ids", "prefill.expert_ids_1:"),
    ("dispatch", "dispatch.ids:"),
    ("missing", "missing expert dispatch"),
  ],
)
@torch.no_grad()
def test_native_moe_precision_edit(fault, field, monkeypatch):
  from copy import deepcopy

  import attention_numerics as a

  model, ids = a.fixture("moe", 3, 7, 717)
  weights = deepcopy(model).double()
  block = model.bfloat16().model.layers[1].mlp

  def change_gate(module, args, output):
    logits, scales, selected = output
    if fault == "logits":
      return logits.bfloat16(), scales, selected
    if fault == "weights":
      return logits, scales.bfloat16(), selected
    return logits, scales, (selected + 1) % 12

  if fault == "missing":
    monkeypatch.setattr(type(block.experts), "__call__", type(block.experts).forward)
  elif fault == "dispatch":
    block.experts.register_forward_pre_hook(lambda _, args: (args[0], (args[1] + 1) % 12, args[2]))
  else:
    block.gate.register_forward_hook(change_gate)
  with pytest.raises(ValueError, match=field) as err:
    a.eager_prefix(model, weights, ids, *a.layout("moe", ids), (3, 2, 3), dtype=torch.bfloat16)
  assert isinstance(err.value, NumericalConflict) == (fault != "missing")


@pytest.mark.parametrize("case", ["moe", "moe_raw"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_export_moe_consumption(case, dtype):
  from copy import deepcopy

  import attention_numerics as a

  model, ids = a.fixture(case, 3, 7, 717)
  block = model.model.layers[1].mlp
  x = model.model.embed_tokens(ids[:, :3])
  weights = deepcopy(block).double()
  terms = a.mixture(weights, model.config, x.double(), include_selected=True)
  expected = {f"{key}_1": value for key, value in terms.items()}
  block.config._experts_implementation = "batched_mm"
  inputs = x.to(dtype)
  program = torch.export.export(block.to(dtype), (inputs,), strict=False).module()
  with a.ExportMixture() as route:
    program(inputs)
  mask = torch.ones_like(ids[:, :3])

  def check():
    return route.errors("prefill", weights, expected, mask, dtype)

  clean = check()
  assert clean["prefill.expert_ids_1"] == 0
  assert clean["prefill.router_logits_1"]["dtype"] == "torch.float32"
  assert clean["prefill.expert_weights_1"]["dtype"] == "torch.float32"
  for role in ("selected", "routed", "shared", "moe"):
    assert clean[f"prefill.{role}_1"]["dtype"] == str(dtype)
  for name in ("projection", "router", "topk", "index", "bmm", "scale", "reduce", "shared", "add"):
    calls = route.calls[name]
    last = calls.pop()
    with pytest.raises(ValueError, match=f"prefill.*missing.*{name}") as err:
      check()
    assert not isinstance(err.value, NumericalConflict)
    calls.extend([last, last])
    with pytest.raises(NumericalConflict, match=f"prefill.*extra.*{name}"):
      check()
    calls.pop()
  assert check() == clean


@pytest.mark.parametrize("case,dtype", [("moe", torch.bfloat16), ("moe_raw", torch.float16)])
@pytest.mark.parametrize(
  "fault,port",
  [
    ("bias_scores", "group_inputs_1"),
    ("group", "group_scores_1"),
    ("winners", "group_ids_1"),
    ("candidate", "candidate_scores_1"),
    ("choice", "expert_ids_1"),
    ("gate_ids", "gate_up_proj.ids"),
    ("down_ids", "down_proj.ids"),
    ("gate_matrix", "gate_up_proj.matrix"),
    ("down_matrix", "down_proj.matrix"),
    ("gate_input", "gate_up_proj.input"),
    ("down_input", "down_proj.input"),
    ("output", "selected_1"),
    ("weights", "expert_weights_1"),
    ("ulp", "expert_weights_1"),
    ("weighted", "weighted_1"),
    ("routed", "routed_1"),
    ("shared", "shared_1"),
    ("residual", "residual_1"),
  ],
)
def test_sdpa_precision_moe_edit(case, dtype, fault, port, monkeypatch):
  import recurrent_numerics as shared
  from attention_numerics import check_export

  export = shared._export_program
  aten = torch.ops.aten

  def edit(prepared):
    ep, strategy, warnings = export(prepared)
    if prepared.example_inputs[prepared.input_names.index("past_kv_latent_0")].size(-2) != 8:
      return ep, strategy, warnings
    graph = ep.graph
    picks = [n for n in graph.nodes if n.target == aten.topk.default]
    products = [n for n in graph.nodes if n.target == aten.bmm.default]
    assert len(picks) == 3 and len(products) == 2
    if fault in ("bias_scores", "group", "candidate"):
      # Doubling scores preserves every rank and all decoder outputs.
      node = picks[("bias_scores", "group", "candidate").index(fault)]
      with graph.inserting_before(node):
        scores = node.args[0]
        node.update_arg(0, graph.call_function(aten.add.Tensor, (scores, scores)))
    elif fault in ("winners", "choice"):
      picks[1 if fault == "winners" else 2].update_arg(3, False)
    elif fault.endswith(("_ids", "_matrix")):
      node = products[int(fault.startswith("down"))]
      if fault.endswith("_ids"):
        node = node.args[0]
        assert node.target == aten.index.Tensor
        with graph.inserting_before(node):
          ids = graph.call_function(aten.flip.default, (node.args[1][0], [0]))
          node.update_arg(1, [ids])
      else:
        with graph.inserting_before(node):
          node.update_arg(0, graph.call_function(aten.flip.default, (node.args[0], [0])))
    else:
      index = 0 if fault == "output" else 1
      if fault in ("weighted", "routed", "shared", "residual"):
        nodes = list(graph.nodes)
        (reduction,) = [
          n
          for n in nodes
          if n.target == aten.sum.dim_IntList and tuple(n.args[0].meta["val"].shape) == (2, 3, 48)
        ]
        merge, residual = [
          n
          for n in nodes[nodes.index(reduction) :]
          if n.target == aten.add.Tensor and tuple(n.meta["val"].shape) == (2, 1, 48)
        ]
        node, index = {
          "weighted": (reduction, 0),
          "routed": (merge, 0),
          "shared": (merge, 1),
          "residual": (residual, 1),
        }[fault]
      elif fault.endswith("_input"):
        node = products[int(fault.startswith("down"))]
      else:
        (node,) = [
          n
          for n in graph.nodes
          if n.target == aten.mul.Tensor and tuple(n.meta["val"].shape) == (2, 3, 48)
        ]
      original = node.args[index]
      with graph.inserting_before(node):
        if fault not in ("output", "weights"):
          zeros = graph.call_function(aten.zeros_like.default, (original,))
          changed = graph.call_function(aten.nextafter.default, (original, zeros))
        else:
          changed = graph.call_function(aten.flip.default, (original, [1]))
        node.update_arg(index, changed)
    ep.graph_module.recompile()
    return ep, strategy, warnings

  def run():
    return check_export(case, 3, (2, 3, 1, 1), seed=722, dtype=dtype)

  clean = run()
  with monkeypatch.context() as patch:
    patch.setattr(shared, "_export_program", edit)
    with pytest.raises(NumericalConflict, match=f"decode.3.{port}:"):
      run()
  assert run() == clean


@pytest.mark.parametrize("case", ["qwen2_padded", "mistral_padded", "qwen3_window"])
@pytest.mark.parametrize("role", ["key", "value"])
@pytest.mark.parametrize("fault", ["copy", "past", "retained", "append"])
def test_gqa_sdpa_precision_copies(case, role, fault, monkeypatch):
  import attention_numerics as a

  replay, errors = a.replay_program, a.ExportAttention.errors
  stage = "prefill" if fault == "copy" else "decode.3"
  port = f"present_{role}_0"
  gap = -3 if case == "qwen3_window" else -2

  def drift(x):
    x.copy_(torch.nextafter(x, torch.full_like(x, torch.inf)))

  def observe(self, current, *args):
    if current == stage:
      values, options, context = self.calls[0]
      operands = list(values)
      index = 1 if role == "key" else 2
      heads = operands[index].clone()
      if fault == "copy":
        drift(heads[0, 1, 0, 0])
      else:
        # Keep both copies aligned while changing a masked history slot.
        assert not operands[3][1, 0, 0, gap]
        drift(heads[1, :2, gap, 0])
      operands[index] = heads
      self.calls[0] = (tuple(operands), options, context)
    return errors(self, current, *args)

  def change(prepared, inputs, current, vocab):
    results = replay(prepared, inputs, current, vocab)
    if current != stage:
      return results
    outputs = list(results)
    slot = prepared.output_names.index(port)
    cache = outputs[slot].clone()
    assert not inputs["attention_mask"][1, gap]
    drift(cache[1, 0, gap if fault == "retained" else -1, 0])
    outputs[slot] = cache
    return tuple(outputs)

  if fault in ("copy", "past"):
    monkeypatch.setattr(a.ExportAttention, "errors", observe)
    field = f"sdpa_0.{role}"
  else:
    monkeypatch.setattr(a, "replay_program", change)
    field = port
  prefix, chunks = (7, (1, 1)) if fault == "copy" else (3, (2, 3, 1, 1))
  with pytest.raises(NumericalConflict, match=f"{stage}.{field}:"):
    a.check_export(case, prefix, chunks, seed=717, dtype=torch.bfloat16)


@pytest.mark.parametrize(
  "fault,layer,role",
  [("window", 1, "mask"), ("gap", 0, "mask"), ("negate", 0, "query"), ("heads", 1, "value")],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mixed_sdpa_precision_edit(fault, layer, role, dtype, monkeypatch):
  import recurrent_numerics as shared
  from attention_numerics import check_export

  export = shared._export_program
  aten = torch.ops.aten
  decode = fault in ("gap", "heads")
  stage = "decode.4" if decode else "prefill"

  def edit(prepared):
    ep, strategy, warnings = export(prepared)
    if prepared.example_inputs[prepared.input_names.index("attention_mask")].size(1) != (
      10 if decode else 7
    ):
      return ep, strategy, warnings
    graph = ep.graph
    sliding, full = [
      n for n in graph.nodes if n.target == aten.scaled_dot_product_attention.default
    ]
    if fault == "window":
      # Equal shapes at prefill hide a sliding mask on the full layer.
      full.update_arg(3, sliding.args[3])
    elif fault == "negate":
      with graph.inserting_before(sliding):
        for index in (0, 1):
          original = sliding.args[index]
          sliding.update_arg(index, graph.call_function(aten.neg.default, (original,)))
    elif fault == "gap":
      # The only hidden slot is the second row's oldest retained key.
      with graph.inserting_before(sliding):
        mask = sliding.args[3]
        sliding.update_arg(3, graph.call_function(aten.ones_like.default, (mask,)))
    else:
      with graph.inserting_before(full):
        value = full.args[2]
        full.update_arg(2, graph.call_function(aten.roll.default, (value, [1], [1])))
    ep.graph_module.recompile()
    return ep, strategy, warnings

  def run():
    prefix, chunks = (3, (2, 3, 1, 1)) if decode else (7, (1, 1))
    return check_export("qwen3_window", prefix, chunks, seed=721, dtype=dtype)

  clean = run()
  with monkeypatch.context() as patch:
    patch.setattr(shared, "_export_program", edit)
    with pytest.raises(NumericalConflict, match=f"{stage}.sdpa_{layer}.{role}:"):
      run()
  assert run() == clean


@pytest.mark.parametrize(
  "case,layer,field",
  [
    ("qwen3_window", 0, "key"),
    ("qwen3_window", 0, "value"),
    ("qwen3_window", 1, "key"),
    ("qwen3_window", 1, "value"),
    ("qwen2_padded", 1, "key"),
    ("mla_rank_pairs", 0, "kv_latent"),
    ("moe", 1, "k_rope"),
  ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_native_sdpa_precision_retention(case, layer, field, dtype):
  from copy import deepcopy

  import attention_numerics as a

  model, ids = a.fixture(case, 3, 7, 720)
  weights = deepcopy(model).double()
  model.to(dtype)

  def run():
    return a.eager_prefix(model, weights, ids, *a.layout(case, ids), (3, 2, 3), dtype=dtype)[0]

  def change(module, args, kwargs):
    if kwargs["input_ids"].size(1) != 2:
      return
    # Mutate the cache itself. Holding another reference to it cannot detect this.
    past = kwargs["cache"].layers[layer]
    state = past.keys if field in ("key", "kv_latent") else past.values
    offset = 2 if case == "qwen3_window" and layer == 0 else 0
    value = state[0, 0, offset, 0]
    value.copy_(torch.nextafter(value, torch.full_like(value, torch.inf)))

  clean = run()
  with (
    model.register_forward_pre_hook(change, with_kwargs=True),
    pytest.raises(NumericalConflict, match=f"decode.1.{field}_{layer}: changed history"),
  ):
    run()
  assert run() == clean


@pytest.mark.parametrize(
  "case,step,field",
  [
    ("mistral", 1, "key"),
    ("mistral", 1, "value"),
    ("mistral", 2, "key"),
    ("mistral", 2, "value"),
    ("llama", 0, "key"),
    ("qwen2", 2, "value"),
    ("qwen3_window", 1, "key"),
    ("mla_complex", 2, "kv_latent"),
    ("moe", 0, "k_rope"),
    ("qwen3", 1, "missing"),
    ("qwen3", 1, "duplicate"),
  ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_native_sdpa_precision_writes(case, step, field, dtype):
  from copy import deepcopy

  import attention_numerics as a

  model, ids = a.fixture(case, 3, 7, 720)
  weights = deepcopy(model).double()
  model.to(dtype)
  stage = f"decode.{step}" if step else "prefill"
  calls = []

  def run():
    return a.eager_prefix(model, weights, ids, *a.layout(case, ids), (3, 2, 3), dtype=dtype)[0]

  def change(module, args, output):
    calls.append(output.logits.size(1))
    if len(calls) != step + 1:
      return
    if field == "missing":
      output.cache.writes.pop()
    elif field == "duplicate":
      output.cache.writes.append(output.cache.writes[-1])
    else:
      layer = output.cache.layers[0]
      state = layer.keys if field in ("key", "kv_latent") else layer.values
      # Change the first surviving token from the current chunk.
      value = state[0, 0, -min(calls[-1], state.size(-2)), 0]
      value.copy_(torch.nextafter(value, torch.full_like(value, torch.inf)))

  clean = run()
  message = {
    "missing": "missing cache write",
    "duplicate": "unexpected cache write",
  }.get(field, f"{field}_0: changed write")
  with (
    model.register_forward_hook(change),
    pytest.raises(ValueError, match=f"{stage}.*{message}") as error,
  ):
    run()
  assert isinstance(error.value, NumericalConflict) == (field != "missing")
  assert run() == clean


def precision_exports(case, dtype, native, monkeypatch):
  import attention_numerics as a
  import recurrent_numerics as shared

  export, replay = shared._export_program, a.replay_program
  programs = []
  requests = []

  def capture(prepared):
    ep, strategy, warnings = export(prepared)
    programs.append(ep)
    return ep, strategy, warnings

  def remember(prepared, inputs, stage, vocab):
    requests.append((stage, prepared.input_names, inputs))
    return replay(prepared, inputs, stage, vocab)

  monkeypatch.setattr(shared, "_export_program", capture)
  monkeypatch.setattr(a, "replay_program", remember)
  prefix, chunks = (3, (2, 3, 1, 1)) if native else (7, (1, 1))
  a.check_export(case, prefix, chunks, seed=721, dtype=dtype)
  assert len(programs) == (2 if native else 3)
  return zip(programs, requests, strict=True)


@contextmanager
def edited_input(ep, slot, op, *args, column=None):
  # Preserve the input signature and restore the same graph after each intervention.
  (node,) = (n for n in ep.graph.nodes if n.name == ep.graph_signature.user_inputs[slot])
  users = list(node.users)
  extra = []
  with ep.graph.inserting_before(node.next):
    if column is None:
      edit = ep.graph.call_function(op, (node, *args))
    else:
      key = ep.graph.call_function(torch.ops.aten.select.int, (node, 1, column))
      changed = ep.graph.call_function(op, (key, *args))
      extra = [changed, key]
      edit = ep.graph.call_function(
        torch.ops.aten.select_scatter.default, (node, changed, 1, column)
      )
  for user in users:
    user.replace_input_with(node, edit)
  ep.graph_module.recompile()
  try:
    yield
  finally:
    for user in users:
      user.replace_input_with(edit, node)
    ep.graph.erase_node(edit)
    for part in extra:
      ep.graph.erase_node(part)
    ep.graph_module.recompile()


def check_mask_key(module, request, windows, row, key):
  stage, names, inputs = request
  mask = inputs["attention_mask"]
  changed = mask.clone()
  changed[row, key] = 1 - mask[row, key]
  current = [changed.clone() if name == "attention_mask" else inputs[name] for name in names]
  with ExportAttention() as attention:
    module(*current)
  assert len(attention.calls) == 2
  queries = inputs["input_ids"].size(1)
  # Preserve the full mask comparison on the originally unpadded fixtures.
  valid = (mask if mask.all() else changed)[:, -queries:].bool()
  for i, (operands, _, _) in enumerate(attention.calls):
    window = windows[i] or mask.size(1)
    width = window if queries == 1 else mask.size(1)
    age = torch.arange(-queries, 0)[:, None] - torch.arange(-width, 0)
    visible = (age >= 0) & (age < window) & changed[:, None, None, -width:].bool()
    if len(operands) != 4 or not isinstance(operands[3], torch.Tensor):
      raise ValueError(f"{stage}.sdpa_{i}.mask: missing mask")
    actual = operands[3]
    if (
      actual.dtype != torch.bool
      or actual.shape != visible.shape
      or not torch.equal(actual[:, 0][valid], visible[:, 0][valid])
    ):
      raise NumericalConflict(f"{stage}.sdpa_{i}.mask: wrong visible keys for row {row} key {key}")


def check_mask_history(module, request, windows, row):
  _, _, inputs = request
  mask = inputs["attention_mask"][row]
  # A hidden key needs a later valid query to make its effect observable.
  for key in range(mask.size(0) - 1):
    if mask[key + 1 :].any():
      check_mask_key(module, request, windows, row, key)


@pytest.mark.parametrize("case", (*UNPADDED_GQA, *MLA_EXPORTS, "moe", "moe_raw"))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("native", [False, True])
@torch.no_grad()
def test_unpadded_sdpa_precision_mask(case, dtype, native, monkeypatch):
  windows = (3, 3) if case == "mistral" else (None, None)
  for ep, request in precision_exports(case, dtype, native, monkeypatch):
    stage, names, inputs = request
    slot = names.index("attention_mask")
    mask = inputs["attention_mask"]
    assert mask.eq(1).all()
    module = ep.module()
    for row in (0, 1):
      check_mask_history(module, request, windows, row)
    with (
      edited_input(ep, slot, torch.ops.aten.ones_like.default),
      pytest.raises(NumericalConflict, match=f"{stage}.sdpa_0.mask"),
    ):
      check_mask_key(ep.module(), request, windows, 1, -2)
    # The oldest visible decode key in the three-slot Mistral window.
    with edited_input(ep, slot, torch.ops.aten.flip.default, [0], column=-3):
      edited = ep.module()
      key = mask.size(1) - 3
      for row in (0, 1):
        with pytest.raises(NumericalConflict, match=f"{stage}.sdpa_0.mask: .*row {row} key {key}$"):
          check_mask_history(edited, request, windows, row)
    restored = ep.module()
    for row in (0, 1):
      check_mask_history(restored, request, windows, row)


@pytest.mark.parametrize(
  "case,windows",
  [("qwen2_padded", (None, None)), ("mistral_padded", (3, 3)), ("qwen3_window", (4, None))],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("native", [False, True])
@torch.no_grad()
def test_padded_sdpa_precision_mask(case, windows, dtype, native, monkeypatch):
  for ep, request in precision_exports(case, dtype, native, monkeypatch):
    stage, names, inputs = request
    slot = names.index("attention_mask")
    mask = inputs["attention_mask"]
    # Choose a key shared by both rows with a valid later query even in a short window.
    column = -4 if stage == "prefill" else (-2 if mask[:, -2].all() else -3)
    assert mask[:, column].all() and mask[:, column + 1 :].any(-1).all()

    for row in (0, 1):
      check_mask_history(ep.module(), request, windows, row)
    with edited_input(ep, slot, torch.ops.aten.flip.default, [0], column=column):
      for row in (0, 1):
        with pytest.raises(NumericalConflict, match=f"{stage}.sdpa_0.mask"):
          check_mask_key(ep.module(), request, windows, row, column)
    if stage != "prefill":
      # Age four has expired in every sliding layer, but survives in full attention.
      assert mask[:, -5].all()
      with edited_input(ep, slot, torch.ops.aten.flip.default, [0], column=-5):
        for row in (0, 1):
          if case == "mistral_padded":
            check_mask_history(ep.module(), request, windows, row)
          else:
            layer = 1 if case == "qwen3_window" else 0
            key = mask.size(1) - 5
            with pytest.raises(NumericalConflict, match=f"{stage}.sdpa_{layer}.mask: .*key {key}$"):
              check_mask_history(ep.module(), request, windows, row)
    for row in (0, 1):
      check_mask_history(ep.module(), request, windows, row)


def checked_llama3_grid(stage, grid, dtype) -> torch.Tensor:
  import math

  if grid is None:
    raise ValueError(f"{stage}.rope: missing frequency grid")
  # Count cycles over the original context independently of the FP64 decoder.
  base = torch.tensor([500000 ** (-i / 64) for i in range(64)], dtype=torch.float64)
  cycles = base * 8192 / math.tau
  assert (cycles > 4).sum() == (cycles < 1).sum() == 29
  weight = (cycles[29:35] - 1) / 3
  expected = base.clone()
  expected[29:35] *= (1 + 7 * weight) / 8
  expected[35:] /= 8
  if dtype == torch.float32:
    valid = grid.shape == base.shape and torch.allclose(grid.double(), expected, rtol=1e-6, atol=0)
  else:
    valid = torch.equal(grid, expected.to(dtype))
  if grid.dtype != dtype or not valid:
    raise NumericalConflict(f"{stage}.rope: wrong frequency grid")
  return grid


def yarn_fp32_grid():
  # Correction bounds 1 and 3 leave one half-weighted band. Round both
  # reciprocals before interpolating, as in the FP32 constructor.
  grid = torch.tensor([1.0, 0.1, 0.01, 1 / 40000], dtype=torch.float32)
  grid[2] = (grid[2] + 1 / 4000) / 2
  return grid


def check_rotary_angles(stage, case, dtype, positions, calls, *, grid=None):
  base, yarn, _ = case.partition("_yarn")
  names = ["polar"] if base == "mla_complex" else ["cos", "sin"]
  if len(calls) < len(names):
    raise ValueError(f"{stage}.rope: missing phase input")
  if sorted(name for name, _ in calls) != names:
    raise NumericalConflict(f"{stage}.rope: unexpected phase calls")
  # The fixture rounds the inverse frequency buffer before the FP32 product.
  if case == "llama3_scaled":
    grid = checked_llama3_grid(stage, grid, dtype)
  elif yarn:
    if grid is None:
      raise ValueError(f"{stage}.rope: missing frequency grid")
    if grid.dtype != dtype or not torch.equal(grid, yarn_fp32_grid().to(dtype)):
      raise NumericalConflict(f"{stage}.rope: wrong frequency grid")
  else:
    pairs = 4
    if case in (*UNPADDED_GQA, *PADDED_GQA):
      pairs = 6 if case.startswith("qwen2") else 8
    grid = torch.tensor([4096 ** (-i / pairs) for i in range(pairs)], dtype=dtype)
  expected = positions[..., None].float() * grid.float()
  if base != "mla_complex":
    expected = expected.repeat(1, 1, 2)
  for name, angle in calls:
    if angle.dtype != torch.float32 or not torch.equal(angle, expected):
      raise NumericalConflict(f"{stage}.rope.{name}: wrong phase input")


@pytest.mark.parametrize("case", ["mla_complex", "qwen2"])
def test_sdpa_precision_angle_evidence(case):
  positions = torch.tensor([[1], [2]])
  # For theta = 2**12 the two fixtures have exact octave steps of three and two.
  if case == "mla_complex":
    frequencies = [1, 1 / 8, 1 / 64, 1 / 512]
    names = ("polar",)
  else:
    frequencies = [1, 1 / 4, 1 / 16, 1 / 64, 1 / 256, 1 / 1024] * 2
    names = ("cos", "sin")
  angles = positions[..., None] * torch.tensor(frequencies)
  calls = [(name, angles) for name in names]

  def check(observed):
    check_rotary_angles("decode.1", case, torch.bfloat16, positions, observed)

  check(calls)
  with pytest.raises(ValueError, match="decode.1.rope: missing"):
    check(calls[:-1])
  with pytest.raises(NumericalConflict, match="decode.1.rope: unexpected"):
    check(calls + calls[:1])
  for i, name in enumerate(names):
    wrong = angles.clone()
    wrong[1, 0, -1] = 0
    for value in (wrong, angles.half()):
      with pytest.raises(NumericalConflict, match=f"decode.1.rope.{name}"):
        check([*calls[:i], (name, value), *calls[i + 1 :]])
  check(calls)


class RotaryAttention(ExportAttention):
  def __init__(self):
    super().__init__()
    self.phases = []

  def __torch_function__(self, func, types, args=(), kwargs=None):
    aten = torch.ops.aten
    if func in (aten.cos.default, torch.Tensor.cos, torch.cos):
      self.phases.append(("cos", args[0]))
    elif func in (aten.sin.default, torch.Tensor.sin, torch.sin):
      self.phases.append(("sin", args[0]))
    elif func in (aten.polar.default, torch.polar):
      self.phases.append(("polar", args[1]))
    return super().__torch_function__(func, types, args, kwargs)


def record_native_phases(rotary, monkeypatch):
  forward = rotary.forward
  observed = []

  def record(x, position_ids):
    with RotaryAttention() as attention:
      out = forward(x, position_ids)
    observed.append((position_ids.clone(), attention.phases))
    return out

  monkeypatch.setattr(rotary, "forward", record)
  return observed


@pytest.mark.parametrize("case", (*UNPADDED_GQA, *PADDED_GQA, *MLA_EXPORTS, "moe", "moe_raw"))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_native_sdpa_precision_positions(case, dtype, monkeypatch):
  from copy import deepcopy

  import attention_numerics as a

  model, ids = a.fixture(case, 3, 7, 721)
  weights = deepcopy(model).double()
  model.to(dtype)
  mask, positions = a.layout(case, ids)
  observed = record_native_phases(model.model.rotary_emb, monkeypatch)

  def run(pos):
    observed.clear()
    return a.eager_prefix(model, weights, ids, mask, pos, (3, 2, 3), dtype=dtype)[0]

  # Do not derive the oracle from layout(). The reference consumes that same input.
  expected = torch.arange(8).repeat(2, 1)
  if case in PADDED_GQA:
    expected[0] += 2
    expected[1] = torch.tensor([10, 11, 12, 13, 14, 15, 15 if case == "qwen3_window" else 16, 16])

  def check():
    for (stage, start, end), (actual, phases) in zip(
      (("prefill", 0, 3), ("decode.1", 3, 5), ("decode.2", 5, 8)), observed, strict=True
    ):
      requested = expected[:, start:end]
      if actual.dtype != torch.long or not torch.equal(actual, requested):
        raise NumericalConflict(f"{stage}.rope: wrong positions")
      check_rotary_angles(stage, case, dtype, requested, phases)

  original = run(positions)
  check()
  changed = positions.clone()
  if case in PADDED_GQA:
    changed[1, 6 if case == "qwen3_window" else 7] += 1
    assert run(changed) == original
  else:
    changed[1, 3] += 1
    run(changed)
  stage = "decode.2" if case in PADDED_GQA else "decode.1"
  with pytest.raises(NumericalConflict, match=f"{stage}.rope: wrong positions"):
    check()
  assert run(positions) == original
  _, prefill_phases = observed[0]
  saved = prefill_phases.pop()
  with pytest.raises(ValueError, match="prefill.rope: missing phase"):
    check()
  prefill_phases.append(saved)
  _, decode_phases = observed[1]
  _, angle = decode_phases[-1]
  angle[0, -1, -1] = 0
  with pytest.raises(NumericalConflict, match="decode.1.rope.*wrong phase"):
    check()
  assert run(positions) == original
  check()


@torch.no_grad()
def test_llama3_native(monkeypatch):
  import attention_numerics as a

  case = "llama3_scaled"
  model, ids = a.fixture(case, 7, 2, 721)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  clean = a.check_decoder(case, 7)
  assert len(clean) == 21 and max(clean.values()) < 1e-5
  # The reference sees the same mutated model. Only the declared config is reliable.
  grid = model.model.rotary_emb.inv_freq
  for band in range(29, 35):
    saved = grid[band].clone()
    try:
      grid[band] = 500000 ** (-band / 64)
      with pytest.raises(NumericalConflict, match="prefill.key_0"):
        a.check_decoder(case, 7)
    finally:
      grid[band] = saved
    assert a.check_decoder(case, 7) == clean


@pytest.mark.parametrize("native", [False, True])
def test_llama3_export(native):
  from attention_numerics import check_export

  prefix, chunks = (3, (2, 3, 1, 1)) if native else (7, (1, 1))
  errors = check_export("llama3_scaled", prefix, chunks, seed=721)
  assert len(errors) == (31 if native else 11)
  assert max(errors.values()) < 1e-5
  for step in (len(chunks) - 1, len(chunks)):
    for name in ("present_key_0", "present_value_0", "present_key_1", "present_value_1", "logits"):
      assert f"decode.{step}.{name}" in errors
  for dtype in (torch.bfloat16, torch.float16):
    with pytest.raises(ValueError, match="unsupported"):
      check_export("llama3_scaled", prefix, chunks, dtype=dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@torch.no_grad()
def test_llama3_boundary_phases(dtype):
  from attention_numerics import config
  from transformers import LlamaConfig
  from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

  cfg = config("llama3_scaled")
  assert isinstance(cfg, LlamaConfig)
  rotary = LlamaRotaryEmbedding(cfg).to(dtype)
  positions = torch.tensor([[8191, 8192, 8193], [8193, 8191, 8192]])
  with RotaryAttention() as attention:
    cos, sin = rotary(torch.empty(2, 3, 128, dtype=dtype), positions)
  grid = rotary.inv_freq

  def check(calls):
    check_rotary_angles("boundary", "llama3_scaled", dtype, positions, calls, grid=grid)

  check(attention.phases)
  phase = positions[..., None].float() * grid.float().repeat(2)
  assert cos.dtype == sin.dtype == dtype
  assert torch.equal(cos, phase.cos().to(dtype))
  assert torch.equal(sin, phase.sin().to(dtype))
  with pytest.raises(ValueError, match="boundary.rope: missing frequency"):
    checked_llama3_grid("boundary", None, dtype)
  for band in (28, 29, 34, 35):
    wrong = grid.clone()
    wrong[band] *= 2
    with pytest.raises(NumericalConflict, match="boundary.rope: wrong frequency"):
      checked_llama3_grid("boundary", wrong, dtype)
  with pytest.raises(ValueError, match="boundary.rope: missing phase"):
    check(attention.phases[:1])
  for i, (name, angle) in enumerate(attention.phases):
    wrong = angle.clone()
    wrong[1, 0, 64 + 29] = angle[0, 0, 64 + 29]
    with pytest.raises(NumericalConflict, match=f"boundary.rope.{name}"):
      check([*attention.phases[:i], (name, wrong), *attention.phases[i + 1 :]])
  check(attention.phases)


def llama3_fp32_grid():
  # FP32 rounds each reciprocal power, wavelength and interpolation before
  # the position product. Rounding only the final FP64 table loses these steps.
  grid = 1.0 / (500000.0 ** (torch.arange(64, dtype=torch.float32) / 64))
  mid = grid[29:35]
  cycles = 8192 / (2 * torch.pi / mid)
  weight = (cycles - 1) / 3
  grid[29:35] = (1 - weight) * mid / 8 + weight * mid
  grid[35:] /= 8
  return checked_llama3_grid("offset", grid, torch.float32)


def use_rounded_phases(monkeypatch, grid):
  import attention_numerics as a

  original = a.scaled_phases

  def rounded(cfg, width, positions, kind):
    _, amplitude = original(cfg, width, positions, kind)
    phase = positions[:, None, :, None].float() * grid.float()
    return phase.double(), amplitude

  monkeypatch.setattr(a, "scaled_phases", rounded)


@pytest.mark.parametrize("offset", [0, 8188, 131063])
@torch.no_grad()
def test_llama3_offset_rounding(offset, monkeypatch):
  from copy import deepcopy

  import attention_numerics as a

  model, ids = a.fixture("llama3_scaled", 7, 2, 721)
  weights = deepcopy(model).double()
  positions = torch.arange(offset, offset + 9).expand_as(ids)
  grid = llama3_fp32_grid()
  table = model.model.rotary_emb.inv_freq
  assert torch.equal(table, grid)
  use_rounded_phases(monkeypatch, grid)

  def run():
    return a.eager_prefix(model, weights, ids, torch.ones_like(ids), positions, (7, 1, 1))[0]

  clean = run()
  assert len(clean) == 21 and max(clean.values()) < 1e-5
  # Remove interpolation from just one live bin, retaining the same reference.
  saved = table[29].clone()
  try:
    table[29] = 500000 ** (-29 / 64) / 8
    with pytest.raises(NumericalConflict, match="prefill.key_0"):
      run()
  finally:
    table[29] = saved
  assert run() == clean


def check_position_row(stage, case, baseline, current, row):
  for i, (before, after) in enumerate(zip(baseline, current, strict=True)):
    for role, x, y in zip(("query", "key"), before, after, strict=True):
      # MLA carries its rotary coordinates only in the last eight channels.
      width = 8 if case in (*MLA_EXPORTS, "moe", "moe_raw") else x.size(-1)
      moved = (x[row, :, -1, -width:] != y[row, :, -1, -width:]).any(-1)
      if (
        not moved.all()
        or not torch.equal(x[1 - row], y[1 - row])
        or not torch.equal(x[:, :, :-1], y[:, :, :-1])
      ):
        raise NumericalConflict(f"{stage}.sdpa_{i}.{role}: wrong position row {row}")


@pytest.mark.parametrize("case", ["llama3_scaled", "mla_complex_yarn", "mla_rank_pairs_yarn"])
@pytest.mark.parametrize("fault", ["missing", "dtype", "shape", "early"])
def test_scaled_meta_grid(case, fault, monkeypatch):
  import attention_numerics as a

  prepare = a.prepare_meta_model

  def edit(*args, **kwargs):
    prepared = prepare(*args, **kwargs)
    rotary = prepared.wrapper.get_submodule("m.model.rotary_emb")
    grid = rotary.get_buffer("inv_freq")
    assert grid.is_meta and grid.dtype == torch.float32
    rotary.register_buffer(
      "inv_freq",
      {
        "missing": None,
        "dtype": grid.half(),
        "shape": grid[:-1],
        "early": torch.zeros(grid.shape),
      }[fault],
      persistent=False,
    )
    return prepared

  with monkeypatch.context() as patch:
    patch.setattr(a, "prepare_meta_model", edit)
    with pytest.raises(ValueError, match="decode.3.rope: .*meta grid") as error:
      a.check_export(case, 3, (2, 3, 1, 1))
    assert isinstance(error.value, NumericalConflict) == (fault != "missing")
  clean = a.check_export(case, 3, (2, 3, 1, 1))
  assert len(clean) == (31 if case == "llama3_scaled" else 43)


@pytest.mark.parametrize("offsets", [(0, 8183), (8188, 131062), (131062, 8183)])
@torch.no_grad()
def test_llama3_offset_exports(offsets, monkeypatch):
  import attention_numerics as a

  case = "llama3_scaled"
  starts = torch.tensor(offsets)[:, None]
  positions = starts + torch.arange(10)
  monkeypatch.setattr(a, "layout", lambda _, ids: (torch.ones_like(ids), positions))
  grid = llama3_fp32_grid()
  use_rounded_phases(monkeypatch, grid)
  weights, ids = a.fixture(case, 3, 7, 721)
  weights.double()

  def observe(module, request, pos):
    stage, names, inputs = request
    index = inputs["attention_mask"].size(1) - 1
    mask = inputs["attention_mask"]
    history = {k.removeprefix("past_"): v for k, v in inputs.items() if k.startswith("past_")}
    args = [pos if name == "position_ids" else inputs[name] for name in names]
    with RotaryAttention() as attention:
      logits, *cache = module(*args)
    check_rotary_angles(stage, case, torch.float32, pos, attention.phases, grid=grid)
    prefix = positions[:, : index + 1].clone()
    prefix[:, -1:] = pos
    expected = a.reference(weights, ids[:, : index + 1], mask, prefix, index, include_sdpa=True)
    attention.errors(stage, expected, mask, torch.float32, 2)
    ports = [f"present_{role}_{i}" for i in range(2) for role in ("key", "value")]
    attention.check_cache(stage, history, dict(zip(ports, cache, strict=True)))
    a.compare(f"{stage}.logits", logits, expected["logits"])
    return [operands[:2] for operands, _, _ in attention.calls]

  programs = precision_exports(case, torch.float32, True, monkeypatch)
  for index, (ep, request) in enumerate(programs, 8):
    stage, names, inputs = request
    assert stage == ("decode.3" if index == 8 else "decode.4")
    assert torch.equal(inputs["position_ids"], starts + index)
    assert inputs["past_key_0"].size(-2) == index
    module = ep.module()
    assert torch.equal(module.get_buffer("m.model.rotary_emb.inv_freq"), grid)
    pos = inputs["position_ids"]
    baseline = observe(module, request, pos)
    for row in (0, 1):
      shifted = pos.clone()
      shifted[row] -= 1
      check_position_row(stage, case, baseline, observe(module, request, shifted), row)
    slot = names.index("position_ids")
    with (
      edited_input(ep, slot, torch.ops.aten.flip.default, [0]),
      pytest.raises(NumericalConflict, match=f"{stage}.rope.cos: wrong phase"),
    ):
      observe(ep.module(), request, pos)
    observe(ep.module(), request, pos)


@torch.no_grad()
def scaled_precision_fixture(case, seed, dtype, native):
  from copy import deepcopy

  import attention_numerics as a

  model, ids = a.fixture(case, 3, 7, seed)
  weights = deepcopy(model).double()
  if native:
    # Copy identical parameters without replacing the constructor's nonpersistent grid.
    with torch.random.fork_rng(devices=[]):
      model = a.AutoModelForCausalLM.from_config(
        a.config(case), dtype=dtype, attn_implementation="eager"
      ).eval()
    model.load_state_dict(weights.state_dict())
    assert all(
      p.dtype == dtype and torch.equal(p, w.to(dtype))
      for p, w in zip(model.parameters(), weights.parameters(), strict=True)
    )
  else:
    model.to(dtype)
  grid = llama3_fp32_grid() if case == "llama3_scaled" else yarn_fp32_grid()
  if not native:
    grid = grid.to(dtype)
  table = model.model.rotary_emb.inv_freq
  assert table.dtype == grid.dtype and torch.equal(table, grid)
  return model, weights, ids, grid


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("native", [True, False], ids=["constructor", "cast"])
def test_llama3_materialized_grid(dtype, native):
  import attention_numerics as a

  model, _, _, grid = scaled_precision_fixture("llama3_scaled", 741, dtype, native)
  prepared = a.prepare_export("llama3_scaled", model, "decode.3", 2, 3, 8)
  actual = prepared.wrapper.get_buffer("m.model.rotary_emb.inv_freq")
  assert actual.dtype == grid.dtype and torch.equal(actual, grid)
  assert actual.data_ptr() != model.model.rotary_emb.inv_freq.data_ptr()
  assert all(p.dtype == dtype for p in prepared.wrapper.parameters())


@torch.no_grad()
def llama3_offset_measurements(seed, offset, dtype, native, monkeypatch):
  import attention_numerics as a

  model, weights, ids, grid = scaled_precision_fixture("llama3_scaled", seed, dtype, native)
  positions = torch.arange(offset, offset + 10).expand_as(ids)

  def run():
    return a.eager_prefix(
      model, weights, ids, torch.ones_like(ids), positions, (3, 2, 3, 1, 1), dtype=dtype
    )

  ideal, history = run()
  with monkeypatch.context() as patch:
    observed = record_native_phases(model.model.rotary_emb, patch)
    use_rounded_phases(patch, grid.float())
    rounded, repeated = run()
  for i, (pos, (actual, phases)) in enumerate(
    zip(positions.split((3, 2, 3, 1, 1), dim=1), observed, strict=True)
  ):
    assert torch.equal(actual, pos)
    stage = f"decode.{i}" if i else "prefill"
    check_rotary_angles(stage, "llama3_scaled", grid.dtype, pos, phases, grid=grid)
  assert history.keys() == repeated.keys() == {"key_0", "key_1", "value_0", "value_1"}
  assert all(torch.equal(history[name], repeated[name]) for name in history)
  return ideal, rounded


@pytest.mark.parametrize("seed", range(731, 737))
@pytest.mark.parametrize("offset", [0, 8188, 131062])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("native", [True, False], ids=["constructor", "cast"])
def test_llama3_offset_precision(seed, offset, dtype, native, monkeypatch):
  ideal, rounded = llama3_offset_measurements(seed, offset, dtype, native, monkeypatch)
  ports = {f"{role}_{i}" for i in range(2) for role in ("key", "value", "probabilities")}
  stages = ("prefill", "decode.1", "decode.2", "decode.3", "decode.4")
  assert (
    ideal.keys()
    == rounded.keys()
    == {f"{stage}.{field}" for stage in stages for field in ports | {"logits"}}
  )
  assert ideal["prefill.value_0"] == rounded["prefill.value_0"]
  if offset and not native:
    assert rounded["prefill.key_0"]["relative"] < ideal["prefill.key_0"]["relative"]


@torch.no_grad()
def scaled_export_measurements(case, seed, positions, dtype, native, monkeypatch):
  """Compare each live single-token export to both full-prefix phase conventions."""
  import math

  import attention_numerics as a

  mla = "_yarn" in case
  gain = amplitude = 1.0
  if mla:
    # Use the coefficients from the fixture specification, independent of the model.
    ((mscale, all_dim),) = [(m, d) for name, m, d in MLA_YARN_CASES if name == case]
    gain = 1 + 0.1 * all_dim * math.log(40)
    amplitude = (1 + 0.1 * mscale * math.log(40)) / gain
  model, weights, ids, grid = scaled_precision_fixture(case, seed, dtype, native)
  mask = torch.ones_like(ids)
  assert positions.shape == ids.shape and positions.dtype == torch.long

  def prefix():
    return a.eager_prefix(model, weights, ids, mask, positions, (3, 2, 3), dtype=dtype)

  if mla and model.model.rotary_emb.attention_scaling != amplitude:
    raise NumericalConflict("prefill.rope.gain: wrong rotary amplitude")
  ideal, history = prefix()
  with monkeypatch.context() as patch:
    observed = record_native_phases(model.model.rotary_emb, patch)
    use_rounded_phases(patch, grid)
    rounded, repeated = prefix()
  for step, (pos, (_, phases)) in enumerate(
    zip(positions[:, :8].split((3, 2, 3), dim=1), observed, strict=True)
  ):
    stage = f"decode.{step}" if step else "prefill"
    check_rotary_angles(stage, case, grid.dtype, pos, phases, grid=grid)
  assert repeated.keys() == history.keys()
  assert all(torch.equal(repeated[k], v) for k, v in history.items())

  for step, start in enumerate((8, 9), 3):
    stage = f"decode.{step}"
    end = start + 1
    prepared = a.prepare_export(case, model, stage, 2, 3, start)
    rotary = prepared.wrapper.get_submodule("m.model.rotary_emb")
    if mla and getattr(rotary, "attention_scaling", None) != amplitude:
      raise NumericalConflict(f"{stage}.rope.gain: wrong rotary amplitude")
    table = prepared.wrapper.get_buffer("m.model.rotary_emb.inv_freq")
    assert table.dtype == grid.dtype and torch.equal(table, grid)
    visible = mask[:, :end]
    pos = positions[:, start:end]
    inputs = {
      "input_ids": ids[:, start:end],
      "attention_mask": visible,
      "position_ids": pos,
      **{f"past_{k}": v for k, v in history.items()},
    }
    with RotaryAttention() as attention:
      outputs = a.replay_program(prepared, inputs, stage, model.config.vocab_size)
    phases = [(name, x) for name, x in attention.phases if not a.is_fake(x)]
    check_rotary_angles(stage, case, grid.dtype, pos, phases, grid=grid)
    results = dict(zip(prepared.output_names, outputs, strict=True))
    assert len(results) == len(outputs)
    assert results.keys() == {"logits", *(f"present_{k}" for k in history)}
    args = (weights, ids[:, :end], visible, positions[:, :end], start)
    exact = a.reference(*args, include_sdpa=True)
    with monkeypatch.context() as patch:
      use_rounded_phases(patch, grid.float())
      adjusted = a.reference(*args, include_sdpa=True)
    for measurements, expected in ((ideal, exact), (rounded, adjusted)):
      measurements.update(attention.errors(stage, expected, visible, dtype, 2, gain=gain))
      for i, (operands, options, _) in enumerate(attention.calls):
        # Reconstruct pre-softmax scores from the SDPA boundary in FP64.
        # The reference keeps each original KV head, before any GQA repetition.
        q, k = operands[:2]
        scores = (q.double() @ k.double().transpose(-1, -2)) * options["scale"]
        keys = expected[f"expanded_key_{i}" if mla else f"key_{i}"]
        queries = expected[f"sdpa_{i}.query"].unflatten(1, (keys.size(1), -1))
        target = torch.einsum("bngtd,bnsd->bngts", queries, keys).flatten(1, 2)
        target = target * gain**2 / keys.size(-1) ** 0.5
        field = f"{stage}.sdpa_{i}.scores"
        measurements[field] = a.precision_error(scores, target, field)
      for name, tensor in results.items():
        target = expected[name.removeprefix("present_")]
        field = f"{stage}.{name}"
        measurements[field] = a.compare_tokens(field, tensor, target, visible, dtype)
    attention.check_cache(stage, history, results)
    history = {k: results[f"present_{k}"] for k in history}
  return ideal, rounded


LLAMA3_SPARSE = (0, 1, 2, 8188, 8189, 8191, 8192, 8193, 131070, 131071)


def check_scaled_measurements(case, dtype, ideal, rounded):
  import attention_numerics as a

  required = a.sdpa_fields(case, (2, 3, 1, 1))
  required.update(f"decode.{step}.sdpa_{i}.scores" for step in (3, 4) for i in range(2))
  eps = torch.finfo(dtype).eps
  # T987 and T994 calibration in units of input epsilon.
  other = {
    "llama3_scaled": {torch.bfloat16: (2, 4), torch.float16: (2, 2)},
    "mla_complex": {torch.bfloat16: (1, 4), torch.float16: (1, 2)},
    "mla_rank_pairs": {torch.bfloat16: (1, 2), torch.float16: (2, 4)},
  }[case.partition("_yarn")[0]][dtype]
  for scope, rows in (("ideal", ideal), ("rounded", rounded)):
    if extra := rows.keys() - required:
      raise NumericalConflict(f"{scope}.{min(extra)}: unexpected measurement")
    if missing := required - rows.keys():
      raise ValueError(f"{scope}.{min(missing)}: missing measurement")
    for field, row in rows.items():
      score = field.endswith(".scores")
      absolute, relative = (0.25, 4) if score else other
      if "kv_latent_" in field:
        absolute, relative = 8, 2
      a.check_float_measurement(
        f"{scope}.{field}",
        row,
        torch.float64 if score else dtype,
        (absolute * eps, relative * eps) if scope == "rounded" else None,
      )


@pytest.mark.parametrize("dtype,relative", [(torch.bfloat16, 4), (torch.float16, 2)])
def test_llama3_scaled_limits(dtype, relative, monkeypatch):
  positions = torch.tensor(LLAMA3_SPARSE).repeat(2, 1)
  ideal, rounded = scaled_export_measurements(
    "llama3_scaled", 741, positions, dtype, False, monkeypatch
  )
  check_scaled_limits("llama3_scaled", dtype, ideal, rounded, 2, relative)


@pytest.mark.parametrize(
  "case,dtype,absolute,relative",
  [
    ("mla_complex_yarn", torch.bfloat16, 1, 4),
    ("mla_complex_yarn_all", torch.float16, 1, 2),
    ("mla_rank_pairs_yarn", torch.bfloat16, 1, 2),
    ("mla_rank_pairs_yarn_rotary", torch.float16, 2, 4),
  ],
)
def test_mla_yarn_scaled_limits(case, dtype, absolute, relative, monkeypatch):
  positions = torch.tensor(YARN_SPARSE).repeat(2, 1)
  ideal, rounded = scaled_export_measurements(case, 751, positions, dtype, False, monkeypatch)
  check_scaled_limits(case, dtype, ideal, rounded, absolute, relative)


def check_scaled_limits(case, dtype, ideal, rounded, absolute, relative):
  import math

  eps = torch.finfo(dtype).eps
  limits = [("decode.3.sdpa_0.scores", 0.25, 4), ("decode.4.logits", absolute, relative)]
  if "_yarn" in case:
    limits.extend(
      [
        ("prefill.kv_latent_0", 8, 2),
        ("decode.4.present_kv_latent_1", 8, 2),
        ("decode.3.sdpa_0.key_rope", absolute, relative),
      ]
    )
  for field, abs_limit, rel_limit in limits:
    at = {**rounded[field], "absolute": abs_limit * eps, "relative": rel_limit * eps}
    check_scaled_measurements(case, dtype, ideal, {**rounded, field: at})
    for key in ("absolute", "relative"):
      above = {**at, key: math.nextafter(at[key], math.inf)}
      with pytest.raises(NumericalConflict, match=field):
        check_scaled_measurements(case, dtype, ideal, {**rounded, field: above})
    for rows in (ideal, rounded):
      saved = rows.pop(field)
      with pytest.raises(ValueError, match=f"{field}: missing") as error:
        check_scaled_measurements(case, dtype, ideal, rounded)
      assert not isinstance(error.value, NumericalConflict)
      rows[field] = {**saved, "relative": math.nan}
      with pytest.raises(ValueError, match=f"{field}: invalid"):
        check_scaled_measurements(case, dtype, ideal, rounded)
      rows[field] = {**saved, "dtype": "torch.float32"}
      with pytest.raises(NumericalConflict, match=field):
        check_scaled_measurements(case, dtype, ideal, rounded)
      rows[field] = saved
  with pytest.raises(NumericalConflict, match="unexpected"):
    check_scaled_measurements(case, dtype, ideal, {**rounded, "extra": {}})
  check_scaled_measurements(case, dtype, ideal, rounded)


@pytest.mark.parametrize("seed", range(741, 747))
@pytest.mark.parametrize("offset", [0, 8188, 131062, "sparse"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("native", [True, False], ids=["constructor", "cast"])
def test_llama3_scaled_handoff(seed, offset, dtype, native, monkeypatch):
  row = LLAMA3_SPARSE if offset == "sparse" else range(offset, offset + 10)
  positions = torch.tensor(row).repeat(2, 1)
  ideal, rounded = scaled_export_measurements(
    "llama3_scaled", seed, positions, dtype, native, monkeypatch
  )
  check_scaled_measurements("llama3_scaled", dtype, ideal, rounded)
  for stage in ("decode.3", "decode.4"):
    assert ideal[f"{stage}.sdpa_0.value"] == rounded[f"{stage}.sdpa_0.value"]
    if offset and not native:
      for role in ("query", "key"):
        field = f"{stage}.sdpa_0.{role}"
        assert rounded[field]["relative"] < ideal[field]["relative"]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("native", [True, False], ids=["constructor", "cast"])
def test_llama3_scaled_distance(dtype, native, monkeypatch):
  dense = torch.arange(131062, 131072).repeat(2, 1)
  sparse = torch.tensor(LLAMA3_SPARSE).repeat(2, 1)
  assert torch.equal(dense[:, -2:], sparse[:, -2:])
  close, _ = scaled_export_measurements("llama3_scaled", 741, dense, dtype, native, monkeypatch)
  far, adjusted = scaled_export_measurements(
    "llama3_scaled", 741, sparse, dtype, native, monkeypatch
  )
  for stage in ("decode.3", "decode.4"):
    assert far[f"{stage}.sdpa_0.query"] == close[f"{stage}.sdpa_0.query"]
    assert far[f"{stage}.sdpa_0.value"] == close[f"{stage}.sdpa_0.value"]
    for layer in (0, 1):
      field = f"{stage}.sdpa_{layer}.scores"
      assert far[field]["dtype"] == "torch.float64"
      assert far[field] != close[field]
    if not native:
      for name in ("sdpa_0.scores", "logits"):
        field = f"{stage}.{name}"
        assert far[field]["relative"] > close[field]["relative"]
        assert far[field]["relative"] > adjusted[field]["relative"]


@pytest.mark.parametrize("fault", ["phase", "cache", "position", "mask"])
def test_llama3_scaled_handoff_fault(fault, monkeypatch):
  import attention_numerics as a

  replay = a.replay_program

  def edit(prepared, inputs, stage, vocab):
    if stage != "decode.4":
      return replay(prepared, inputs, stage, vocab)
    if fault == "phase":
      grid = prepared.wrapper.get_buffer("m.model.rotary_emb.inv_freq")
      grid.copy_(grid.bfloat16())
    if fault in ("position", "mask"):
      name = "position_ids" if fault == "position" else "attention_mask"
      inputs = dict(inputs)
      inputs[name] = inputs[name].clone()
      inputs[name][1, 0] -= 1
    outputs = replay(prepared, inputs, stage, vocab)
    if fault == "cache":
      key = outputs[prepared.output_names.index("present_key_1")].clone()
      key[1, 0, 0, 0] += 1
      return tuple(
        key if n == "present_key_1" else x
        for n, x in zip(prepared.output_names, outputs, strict=True)
      )
    return outputs

  positions = torch.tensor(LLAMA3_SPARSE).repeat(2, 1)
  message = {
    "phase": "rope.cos: wrong phase",
    "position": "rope.cos: wrong phase",
    "cache": "present_key_1: wrong cache suffix",
    "mask": "sdpa_0.mask: wrong visible keys",
  }[fault]
  with monkeypatch.context() as patch:
    patch.setattr(a, "replay_program", edit)
    with pytest.raises(NumericalConflict, match=f"decode.4.{message}"):
      scaled_export_measurements("llama3_scaled", 741, positions, torch.bfloat16, True, patch)
  scaled_export_measurements("llama3_scaled", 741, positions, torch.bfloat16, True, monkeypatch)


@pytest.mark.parametrize("native", [False, True])
@torch.no_grad()
def test_llama3_export_phases(native, monkeypatch):
  case = "llama3_scaled"

  def run(module, args, stage, positions, original):
    with RotaryAttention() as attention:
      module(*args)
    check_rotary_angles(stage, case, torch.float32, positions, attention.phases, grid=original)

  stages = []
  for ep, (stage, names, inputs) in precision_exports(case, torch.float32, native, monkeypatch):
    stages.append(stage)
    module = ep.module()
    grid = module.get_buffer("m.model.rotary_emb.inv_freq")
    original = grid.clone()
    if stage == "prefill":
      positions = torch.arange(7)[None, :]
    else:
      step = int(stage.split(".")[1])
      positions = torch.tensor([[step + 5], [step + 5]] if native else [[step + 7], [step + 10]])
      assert torch.equal(inputs["position_ids"], positions)

    args = [inputs[name] for name in names]
    run(module, args, stage, positions, original)
    for band in range(29, 35):
      try:
        grid[band] = 500000 ** (-band / 64) / 8
        with pytest.raises(NumericalConflict, match=f"{stage}.rope.cos: wrong phase"):
          run(module, args, stage, positions, original)
      finally:
        grid[band] = original[band]
    run(module, args, stage, positions, original)
  assert stages == (["decode.3", "decode.4"] if native else ["prefill", "decode.1", "decode.2"])


MLA_YARN_CASES = [
  ("mla_complex_yarn", 0.707, 0.707),
  ("mla_complex_yarn_rotary", 0.5, 0.707),
  ("mla_complex_yarn_all", 0.707, 0.5),
  ("mla_rank_pairs_yarn", 1.0, 1.0),
  ("mla_rank_pairs_yarn_rotary", 0.5, 1.0),
  ("mla_rank_pairs_yarn_all", 1.0, 0.5),
]


@pytest.mark.parametrize("case", [row[0] for row in MLA_YARN_CASES])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("native", [True, False], ids=["constructor", "cast"])
@torch.no_grad()
def test_mla_yarn_scaled_grid(case, dtype, native):
  import attention_numerics as a

  model, _, _, grid = scaled_precision_fixture(case, 751, dtype, native)
  prepared = a.prepare_export(case, model, "decode.3", 2, 3, 8)
  table = prepared.wrapper.get_buffer("m.model.rotary_emb.inv_freq")
  assert table.dtype == grid.dtype and torch.equal(table, grid)
  assert table.data_ptr() != model.model.rotary_emb.inv_freq.data_ptr()
  positions = torch.tensor([[4095, 4096], [163838, 163839]])
  with RotaryAttention() as attention:
    model.model.rotary_emb(torch.zeros((), dtype=dtype), positions)

  def check(frequencies, calls):
    check_rotary_angles("prefill", case, grid.dtype, positions, calls, grid=frequencies)

  check(grid, attention.phases)
  with pytest.raises(ValueError, match="missing frequency"):
    check(None, attention.phases)
  edited = grid.clone()
  edited[2] = 0.01
  for wrong in (edited, grid[:-1], grid.double()):
    with pytest.raises(NumericalConflict, match="wrong frequency"):
      check(wrong, attention.phases)
  for i, (name, angle) in enumerate(attention.phases):
    changed = angle.clone()
    changed[1, 0, 2] += 1
    calls = attention.phases.copy()
    calls[i] = (name, changed)
    with pytest.raises(NumericalConflict, match=f"prefill.rope.{name}: wrong phase"):
      check(grid, calls)
  check(grid, attention.phases)
  with pytest.raises(ValueError, match="unsupported SDPA precision"):
    a.check_export(case, 3, (2, 3, 1, 1), dtype=dtype)


YARN_SPARSE = (0, 1, 2, 4092, 4093, 4095, 4096, 4097, 163838, 163839)


@pytest.mark.parametrize("case", [row[0] for row in MLA_YARN_CASES])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mla_yarn_scaled_phases(case, dtype, monkeypatch):
  import attention_numerics as a

  positions = torch.tensor(YARN_SPARSE).repeat(2, 1)
  ideal, rounded = scaled_export_measurements(case, 751, positions, dtype, False, monkeypatch)
  ports = a.sdpa_fields(case, (2, 3, 1, 1))
  assert len(ports) == 67
  assert (
    ideal.keys()
    == rounded.keys()
    == ports | {f"decode.{step}.sdpa_{i}.scores" for step in (3, 4) for i in range(2)}
  )
  for stage in ("decode.3", "decode.4"):
    for role in ("value", "query_nope", "key_nope"):
      key = f"{stage}.sdpa_0.{role}"
      assert ideal[key] == rounded[key]
    for role in ("query_rope", "key_rope", "scores"):
      key = f"{stage}.sdpa_0.{role}"
      assert rounded[key]["relative"] < ideal[key]["relative"]


@pytest.mark.parametrize("case", ["mla_complex_yarn_rotary", "mla_rank_pairs_yarn_all"])
@pytest.mark.parametrize("fault", ["gain", "scale", "kv_latent", "k_rope"])
def test_mla_yarn_scaled_fault(case, fault, monkeypatch):
  import attention_numerics as a

  prepare, replay = a.prepare_export, a.replay_program

  def change_gain(*args):
    prepared = prepare(*args)
    if args[2] == "decode.4":
      live = prepared.wrapper.get_submodule("m.model")
      if fault == "gain":
        patch.setattr(live.get_submodule("rotary_emb"), "attention_scaling", 1.0)
      if fault == "scale":
        patch.setattr(live.get_submodule("layers.1.self_attn"), "scaling", 14**-0.5)
    return prepared

  def change_cache(prepared, inputs, stage, vocab):
    outputs = replay(prepared, inputs, stage, vocab)
    if stage == "decode.4" and fault in ("kv_latent", "k_rope"):
      outputs[prepared.output_names.index(f"present_{fault}_1")][1, 0, 0, 0] += 1
    return outputs

  positions = torch.arange(163830, 163840).repeat(2, 1)
  field = {"gain": "rope.gain", "scale": "sdpa_1.scale"}.get(fault, f"present_{fault}_1")
  with monkeypatch.context() as patch:
    patch.setattr(a, "prepare_export", change_gain)
    patch.setattr(a, "replay_program", change_cache)
    with pytest.raises(NumericalConflict, match=f"decode.4.{field}"):
      scaled_export_measurements(case, 751, positions, torch.float16, True, patch)
  scaled_export_measurements(case, 751, positions, torch.float16, True, monkeypatch)


@pytest.mark.parametrize(
  "case,role",
  [("llama3_scaled", "key")]
  + [
    (case, role)
    for case in ("mla_complex_yarn", "mla_rank_pairs_yarn")
    for role in ("k_rope", "kv_latent")
  ],
)
@pytest.mark.parametrize("native", [True, False], ids=["constructor", "cast"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layer", [0, 1])
@torch.no_grad()
def test_mixed_scaled_history(case, role, native, dtype, layer, monkeypatch):
  import attention_numerics as a

  llama = case == "llama3_scaled"
  positions = torch.tensor(LLAMA3_SPARSE if llama else YARN_SPARSE).repeat(2, 1)
  name = f"{role}_{layer}"
  ids = other = None
  if role != "kv_latent":
    donor, weights, ids, _ = scaled_precision_fixture(case, 751, dtype, not native)
    _, other = a.eager_prefix(
      donor, weights, ids, torch.ones_like(ids), positions, (3, 2, 3), dtype=dtype
    )
  replay = a.replay_program

  def exchange(prepared, inputs, stage, vocab):
    if stage != "decode.3":
      return replay(prepared, inputs, stage, vocab)
    original = inputs[f"past_{name}"]
    changed = original.clone()
    if role == "kv_latent":
      value = changed[1, 0, 0, 0]
      value.copy_(torch.nextafter(value, torch.full_like(value, torch.inf)))
    else:
      assert ids is not None and other is not None
      assert torch.equal(inputs["input_ids"], ids[:, 8:9])
      assert original.shape == other[name].shape and original.dtype == other[name].dtype
      changed[1] = other[name][1]
    assert not torch.equal(original, changed)
    outputs = replay(prepared, {**inputs, f"past_{name}": changed}, stage, vocab)
    # Restore the returned history so only an exact read check exposes the change.
    restored = list(outputs)
    index = prepared.output_names.index(f"present_{name}")
    restored[index] = restored[index].clone()
    restored[index][:, :, :-1] = original
    return tuple(restored)

  with monkeypatch.context() as patch:
    patch.setattr(a, "replay_program", exchange)
    port = "key_rope" if role == "k_rope" else role
    with pytest.raises(NumericalConflict, match=f"decode.3.sdpa_{layer}.{port}: changed history"):
      scaled_export_measurements(case, 751, positions, dtype, native, patch)
  scaled_export_measurements(case, 751, positions, dtype, native, monkeypatch)


@pytest.mark.parametrize("case", ["mla_complex", "mla_rank_pairs", "moe"])
@pytest.mark.parametrize("slot", [0, -1], ids=["past", "new"])
def test_mixed_scaled_shared_key(case, slot, monkeypatch):
  import attention_numerics as a

  original = a.ExportAttention.errors

  def change_head(self, stage, *args, **kwargs):
    if stage == "decode.3":
      key = self.calls[1][0][1]
      # Only one expanded head changes. Leave the compressed cache untouched.
      value = key[1, 3, slot, -1]
      value.copy_(torch.nextafter(value, torch.full_like(value, torch.inf)))
    return original(self, stage, *args, **kwargs)

  def run():
    return a.check_export(case, 3, (2, 3, 1, 1), seed=717, dtype=torch.bfloat16)

  field = "sdpa_1.key_rope: changed history" if slot == 0 else "present_k_rope_1: wrong cache"
  with monkeypatch.context() as patch:
    patch.setattr(a.ExportAttention, "errors", change_head)
    with pytest.raises(NumericalConflict, match=f"decode.3.{field}"):
      run()
  run()


@pytest.mark.parametrize(
  "case,offset",
  [
    (case, offset)
    for case, mscale, all_dim in MLA_YARN_CASES
    for offset in ((0, 4092, 163830, "sparse") if mscale == all_dim else (163830, "sparse"))
  ],
)
@pytest.mark.parametrize("seed", range(751, 757))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("native", [True, False], ids=["constructor", "cast"])
def test_mla_yarn_scaled_precision(case, offset, seed, dtype, native, monkeypatch):
  row = YARN_SPARSE if offset == "sparse" else range(offset, offset + 10)
  positions = torch.tensor(row).repeat(2, 1)
  ideal, rounded = scaled_export_measurements(case, seed, positions, dtype, native, monkeypatch)
  check_scaled_measurements(case, dtype, ideal, rounded)
  for stage in ("decode.3", "decode.4"):
    assert ideal[f"{stage}.sdpa_0.value"] == rounded[f"{stage}.sdpa_0.value"]
    if offset and not native:
      for role in ("query_rope", "key_rope"):
        field = f"{stage}.sdpa_0.{role}"
        assert rounded[field]["relative"] < ideal[field]["relative"]


@pytest.mark.parametrize("fault", ["missing", "extra", "order", "dtype", "heads", "new"])
def test_mixed_scaled_latent_read(fault, monkeypatch):
  import attention_numerics as a

  check = a.ExportAttention.check_cache

  def edit(self, stage, history, results):
    if stage == "decode.4":
      reads = self.latent_reads
      layer, value = reads[1]
      if fault == "missing":
        reads.pop()
      elif fault == "extra":
        reads.append(reads[1])
      elif fault == "order":
        reads.reverse()
      elif fault == "dtype":
        reads[1] = (layer, value.float())
      elif fault == "heads":
        reads[1] = (layer, value.expand(-1, 4, -1, -1))
      else:
        value[1, 0, -1, 0] += 1
    check(self, stage, history, results)

  def run():
    return a.check_export("moe", 3, (2, 3, 1, 1), seed=717, dtype=torch.bfloat16)

  message = {
    "missing": "missing latent read",
    "extra": "unexpected latent reads",
    "order": "unexpected latent reads",
    "dtype": "sdpa_1.kv_latent: wrong dtype",
    "heads": "sdpa_1.kv_latent: wrong shape",
    "new": "present_kv_latent_1: wrong cache",
  }[fault]
  with monkeypatch.context() as patch:
    patch.setattr(a.ExportAttention, "check_cache", edit)
    with pytest.raises(ValueError, match=f"decode.4.*{message}") as error:
      run()
    assert isinstance(error.value, NumericalConflict) == (fault != "missing")
  run()


@pytest.mark.parametrize("case,mscale,all_dim", MLA_YARN_CASES)
@torch.no_grad()
def test_mla_yarn_native(case, mscale, all_dim, monkeypatch):
  import math

  import attention_numerics as a

  model, ids = a.fixture(case, 7, 2, 721)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))

  # The reference is cloned after each edit. It must be independent of both values.
  def run():
    return a.check_decoder(case, 7)

  clean = run()
  assert len(clean) == 33 and max(clean.values()) < 1e-5
  attn = model.model.layers[0].self_attn
  rotary = model.model.rotary_emb
  gain = 1 + mscale * math.log(40) / 10
  score = 1 + all_dim * math.log(40) / 10
  assert rotary.attention_scaling == pytest.approx(gain / score, rel=1e-14)
  assert attn.scaling == pytest.approx(score**2 / math.sqrt(14), rel=1e-14)
  if mscale != all_dim:
    with monkeypatch.context() as patch:
      patch.setattr(rotary, "attention_scaling", 1.0)
      with pytest.raises(NumericalConflict, match="prefill.k_rope_0"):
        run()
    assert run() == clean
  with monkeypatch.context() as patch:
    wrong = 1.0 if mscale == all_dim else gain**2
    patch.setattr(attn, "scaling", wrong / math.sqrt(14))
    with pytest.raises(NumericalConflict, match="prefill.probabilities_0"):
      run()
  assert run() == clean
  # Remove only the interpolation in the third band.
  original = rotary.inv_freq[2].clone()
  try:
    rotary.inv_freq[2] = 0.01
    with pytest.raises(NumericalConflict, match="prefill.k_rope_0"):
      run()
  finally:
    rotary.inv_freq[2] = original
  assert run() == clean


@pytest.mark.parametrize("case,mscale,all_dim", MLA_YARN_CASES)
@pytest.mark.parametrize("native", [False, True])
@torch.no_grad()
def test_mla_yarn_export(case, mscale, all_dim, native, monkeypatch):
  import math

  from attention_numerics import check_export

  v2 = case.startswith("mla_complex")
  # Truncated correction bounds 1 and 3 leave exactly one interpolated band.
  grid = torch.tensor([1.0, 0.1, (0.01 + 0.01 / 40) / 2, 0.001 / 40])
  if not v2:
    grid = grid.repeat(2)
  gain = 1 + all_dim * math.log(40) / 10
  amplitude = (1 + mscale * math.log(40) / 10) / gain
  stages = []
  for ep, (stage, names, inputs) in precision_exports(case, torch.float32, native, monkeypatch):
    stages.append(stage)
    module = ep.module()
    with RotaryAttention() as attention:
      module(*(inputs[name] for name in names))
    assert len(attention.calls) == 2
    for _, kwargs, _ in attention.calls:
      assert kwargs["scale"] == pytest.approx(gain**2 / math.sqrt(14), rel=1e-14)
    aten = torch.ops.aten
    for op in [aten.polar.default] if v2 else [aten.cos.default, aten.sin.default]:
      (trig,) = (node for node in ep.graph.nodes if node.target == op)
      (scaled,) = trig.users
      assert scaled.target == aten.mul.Tensor
      assert scaled.args[1] == pytest.approx(amplitude, rel=1e-14)
    if stage == "prefill":
      pos = torch.arange(7)[None, :]
    else:
      length = inputs["attention_mask"].size(1)
      pos = torch.tensor([[length - 1], [length - 1]] if native else [[length], [length + 3]])
      assert torch.equal(inputs["position_ids"], pos)
    assert sorted(name for name, _ in attention.phases) == (["polar"] if v2 else ["cos", "sin"])
    for _, angle in attention.phases:
      torch.testing.assert_close(angle, pos[..., None] * grid, rtol=2e-7, atol=0)
  assert stages == (["decode.3", "decode.4"] if native else ["prefill", "decode.1", "decode.2"])
  with pytest.raises(ValueError, match="unsupported"):
    check_export(case, 7, dtype=torch.bfloat16)


@pytest.mark.parametrize("case", (*UNPADDED_GQA, *PADDED_GQA, *MLA_EXPORTS, "moe", "moe_raw"))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("native", [False, True])
@torch.no_grad()
def test_sdpa_precision_positions(case, dtype, native, monkeypatch):
  # Cross each endpoint separately. A +1 shift of the lower row can stay inside a clamp.
  same_position = native and case not in PADDED_GQA
  shifts = (1, 1) if same_position else (-1, 1)
  aten = torch.ops.aten

  def observe(module, args):
    with RotaryAttention() as attention:
      module(*args)
    assert len(attention.calls) == 2
    return [operands[:2] for operands, _, _ in attention.calls], attention.phases

  def check_row(module, stage, args, slot, baseline, row):
    changed = args.copy()
    changed[slot] = args[slot].clone()
    changed[slot][row] += shifts[row]
    current, phases = observe(module, changed)
    check_position_row(stage, case, baseline, current, row)
    check_rotary_angles(stage, case, dtype, changed[slot], phases)

  def check_prefill(ep, inputs, args):
    assert inputs["input_ids"].shape == (2, 7)
    gaps = [[0, 0], [1, 5 if case == "qwen3_window" else 6]] if case in PADDED_GQA else []
    assert inputs["attention_mask"].eq(0).nonzero().tolist() == gaps
    module = ep.module()

    def prefill():
      with RotaryAttention() as attention:
        logits = module(*args)
      assert len(attention.calls) == 2
      # The two rows share one physical index sequence, including masked slots.
      check_rotary_angles("prefill", case, dtype, torch.arange(7)[None, :], attention.phases)
      return logits

    original = prefill()
    # A wrong angle can leave logits unchanged after the trigonometric operation.
    polar = case == "mla_complex"
    op = aten.polar.default if polar else aten.cos.default
    (node,) = (n for n in module.graph.nodes if n.target == op)
    index = 1 if polar else 0
    angle = node.args[index]
    with module.graph.inserting_before(node):
      edit = (
        module.graph.call_function(aten.add.Scalar, (angle, 1e-8))
        if polar
        else module.graph.call_function(aten.neg.default, (angle,))
      )
    node.update_arg(index, edit)
    module.recompile()
    assert torch.equal(module(*args), original)
    with pytest.raises(
      NumericalConflict, match="prefill.rope.polar" if polar else "prefill.rope.cos"
    ):
      prefill()
    node.update_arg(index, angle)
    module.graph.erase_node(edit)
    module.recompile()
    assert torch.equal(prefill(), original)

  for ep, (stage, names, inputs) in precision_exports(case, dtype, native, monkeypatch):
    args = [inputs[name] for name in names]
    if stage == "prefill":
      assert not native and "position_ids" not in names
      check_prefill(ep, inputs, args)
      continue
    slot = names.index("position_ids")
    positions = args[slot]
    assert positions.shape == (2, 1)
    low, high = positions.flatten().tolist()
    if same_position:
      assert low == high
      edits = [(aten.flip.default, [0]), (aten.full_like.default, low)]
    else:
      assert low < high
      edits = [(aten.clamp.default, low, high)]

    module = ep.module()
    baseline, phases = observe(module, args)
    check_rotary_angles(stage, case, dtype, positions, phases)
    for row in (0, 1):
      check_row(module, stage, args, slot, baseline, row)
    for op, *values in edits:
      with edited_input(ep, slot, op, *values):
        edited = ep.module()
        for row in (0, 1):
          with pytest.raises(
            NumericalConflict, match=f"{stage}.sdpa_0.query: wrong position row {row}"
          ):
            check_row(edited, stage, args, slot, baseline, row)
      restored = ep.module()
      for row in (0, 1):
        check_row(restored, stage, args, slot, baseline, row)
    if same_position:
      # Inserting each edit immediately after the input gives 2 * position_ids - low.
      with (
        edited_input(ep, slot, aten.sub.Scalar, low),
        edited_input(ep, slot, aten.mul.Scalar, 2),
      ):
        edited = ep.module()
        for row in (0, 1):
          with pytest.raises(NumericalConflict, match=f"{stage}.rope"):
            check_row(edited, stage, args, slot, baseline, row)
      restored = ep.module()
      for row in (0, 1):
        check_row(restored, stage, args, slot, baseline, row)


@pytest.mark.parametrize(
  "case,step,field,slot",
  [
    ("mistral", 1, "key", 0),
    ("mistral", 1, "value", 0),
    ("mistral", 2, "key", 0),
    ("mistral", 2, "value", 0),
    ("mistral", 2, "value", 2),
    ("mistral", 2, "missing", 0),
    ("llama", 0, "key", -1),
    ("qwen3_window", 1, "value", 0),
    ("mla_rank_pairs", 2, "kv_latent", 1),
    ("moe_raw", 1, "k_rope", -1),
  ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_native_sdpa_precision_reads(case, step, field, slot, dtype, monkeypatch):
  from copy import deepcopy

  import attention_numerics as a

  model, ids = a.fixture(case, 3, 7, 720)
  weights = deepcopy(model).double()
  model.to(dtype)
  update = a.DynamicCache.update
  stage = f"decode.{step}" if step else "prefill"
  calls = []

  def run():
    return a.eager_prefix(model, weights, ids, *a.layout(case, ids), (3, 2, 3), dtype=dtype)[0]

  def change(cache, key, value, layer, *args, **kwargs):
    result = list(update(cache, key, value, layer, *args, **kwargs))
    if layer == 0:
      calls.append(key.size(-2))
      if len(calls) == step + 1:
        if field == "missing":
          return result[0], None
        # Only the sequence supplied to attention changes. Storage stays intact.
        index = 0 if field in ("key", "kv_latent") else 1
        result[index] = result[index].clone()
        x = result[index][0, 0, slot, 0]
        x.copy_(torch.nextafter(x, torch.full_like(x, torch.inf)))
    return tuple(result)

  clean = run()
  with monkeypatch.context() as patch:
    patch.setattr(a.DynamicCache, "update", change)
    message = (
      "layer 0: missing cache read" if field == "missing" else f"{stage}.{field}_0: changed read"
    )
    with pytest.raises(ValueError, match=message) as error:
      run()
    assert isinstance(error.value, NumericalConflict) == (field != "missing")
  assert run() == clean


@pytest.mark.parametrize(
  "case,source,field,replacement",
  [
    ("llama", "sdpa", "decode.2.sdpa_0.query", None),
    ("llama", "sdpa", "decode.2.sdpa_0.query", "decode.2.sdpa_0.queryx"),
    ("mla_rank", "sdpa", "prefill.sdpa_1.key_rope", None),
    ("qwen3_window", "native", "decode.1.probabilities_0", None),
    ("mla_complex", "native", "decode.2.expanded_value_1", None),
    ("moe", "route", "decode.1.expert_ids_1", None),
    ("moe_raw", "native", "prefill.expert_ids_1", None),
    ("moe_raw", "native", None, "prefill.selected_1"),
  ],
)
def test_sdpa_precision_fields(case, source, field, replacement, monkeypatch):
  import attention_numerics as a

  native = source == "native"
  owner, attr = {
    "native": (a, "eager_prefix"),
    "sdpa": (a.ExportAttention, "errors"),
    "route": (a.ExportMixture, "errors"),
  }[source]
  original = getattr(owner, attr)

  def change(*args, **kwargs):
    result = original(*args, **kwargs)
    rows = result[0] if native else result
    if field is None or field in rows:
      row = rows.pop(field) if field else rows["prefill.moe_1"]
      if replacement:
        rows[replacement] = row
    return result

  prefix, chunks = (3, (2, 3, 1, 1)) if native else (7, (1, 1))
  monkeypatch.setattr(owner, attr, change)
  with pytest.raises(ValueError, match=replacement or field) as error:
    a.check_export(case, prefix, chunks, seed=717, dtype=torch.bfloat16)
  assert isinstance(error.value, NumericalConflict) == bool(replacement)


@pytest.mark.parametrize(
  "name,change,conflict",
  [
    ("absolute", float("nan"), False),
    ("relative", float("inf"), False),
    ("relative", -1.0, False),
    ("absolute", False, False),
    ("relative", None, False),
    ("dtype", "torch.bfloat16", True),
    ("device", "cuda", True),
    ("expert_ids_1", False, False),
    ("expert_ids_1", 1.0, True),
  ],
)
def test_sdpa_precision_metric(name, change, conflict, monkeypatch):
  import attention_numerics as a

  original = a.ExportMixture.errors
  field = "prefill." + ("expert_ids_1" if name == "expert_ids_1" else "router_logits_1")

  def edit(self, stage, *args):
    rows = original(self, stage, *args)
    if stage == "prefill":
      if name == "expert_ids_1":
        rows[field] = change
      elif change is None:
        del rows[field][name]
      else:
        rows[field][name] = change
    return rows

  monkeypatch.setattr(a.ExportMixture, "errors", edit)
  with pytest.raises(ValueError, match=field) as error:
    a.check_export("moe", 7, seed=717, dtype=torch.bfloat16)
  assert isinstance(error.value, NumericalConflict) == conflict


@pytest.mark.parametrize(
  "case,dtype,name,absolute,relative",
  [
    ("llama", torch.float16, "logits", 1, 2),
    ("qwen3", torch.bfloat16, "sdpa_0.query", 16, 2),
    ("qwen3_window", torch.float16, "present_key_1", 8, 2),
    ("qwen3_window", torch.bfloat16, "sdpa_1.value", 2, 4),
    ("mla_rank", torch.bfloat16, "present_kv_latent_0", 8, 2),
    ("moe_raw", torch.float16, "selected_1", 1 / 32, 4),
    ("moe", torch.float16, "routed_1", 1 / 64, 4),
    ("moe", torch.bfloat16, "expert_weights_1", 1, 2),
  ],
)
def test_sdpa_precision_bounds(case, dtype, name, absolute, relative):
  import math

  import attention_numerics as a

  eps = torch.finfo(dtype).eps
  field = f"decode.1.{name}"
  observed = torch.float32 if name == "expert_weights_1" else dtype
  row = {
    "device": "cpu",
    "dtype": str(observed),
    "absolute": absolute * eps,
    "relative": relative * eps,
  }
  a.check_sdpa_measurement(case, dtype, field, row)
  for key in ("absolute", "relative"):
    above = {**row, key: math.nextafter(row[key], math.inf)}
    with pytest.raises(NumericalConflict, match=field):
      a.check_sdpa_measurement(case, dtype, field, above)


def test_sdpa_precision_metric_zero_reference():
  from attention_numerics import compare_tokens

  actual = torch.zeros(2, 1, 4, dtype=torch.float16)
  with pytest.raises(ValueError, match="prefill.logits") as error:
    compare_tokens("prefill.logits", actual, actual.double(), torch.ones(2, 1), actual.dtype)
  assert not isinstance(error.value, NumericalConflict)


def test_sdpa_precision_report_requests(monkeypatch):
  import attention_numerics as a

  cases = (
    *UNPADDED_GQA,
    "qwen2_padded",
    "mistral_padded",
    "qwen3_window",
    *MLA_EXPORTS,
    "moe",
    "moe_raw",
  )
  monkeypatch.delitem(a.SDPA_LIMITS, "llama")
  requests = list(a.sdpa_profiles())
  assert len(requests) == len(set(requests)) == 336
  assert set(requests) == {
    ("calibration" if seed < 720 else "holdout", case, dtype, seed, prefix, chunks)
    for case in cases
    for dtype in (torch.bfloat16, torch.float16)
    for seed in range(717, 723)
    for prefix, chunks in ((7, (1, 1)), (3, (2, 3, 1, 1)))
  }
  missing = [request for request in requests if request[1] == "llama"]
  monkeypatch.setattr(a, "sdpa_profiles", lambda: missing)
  report = a.sdpa_audit()
  assert report["counts"] == {"unknown": 24}
  for split in report["splits"].values():
    assert split["expected_measurements"] == 6 * (35 + 47)
    assert split["measurements"] == 0


def test_sdpa_precision_report_preserves_denominators(monkeypatch):
  import hashlib
  import json

  import attention_numerics as a

  requests = [
    ("calibration", "llama", torch.bfloat16, 717, 7, (1, 1)),
    ("holdout", "moe_raw", torch.float16, 720, 3, (2, 3, 1, 1)),
    ("holdout", "moe_raw", torch.float16, 721, 3, (2, 3, 1, 1)),
    ("holdout", "moe_raw", torch.float16, 722, 3, (2, 3, 1, 1)),
  ]
  monkeypatch.setattr(a, "sdpa_profiles", lambda: requests)
  original = a.ExportAttention.errors
  calls = 0

  def observe(self, stage, *args):
    nonlocal calls
    rows = original(self, stage, *args)
    if stage == "decode.3":
      calls += 1
      if calls == 1:
        rows.pop("decode.3.sdpa_0.key_rope")
      elif calls == 2:
        rows["decode.3.sdpa_0.key_rope"]["absolute"] = 1.0
    return rows

  monkeypatch.setattr(a.ExportAttention, "errors", observe)
  report = a.sdpa_audit()
  assert json.loads(json.dumps(report, allow_nan=False)) == report
  assert report["scope"] == "synthetic_cpu"
  assert report["reference"] == "full_prefix_fp64"
  assert report["torch"] == torch.__version__
  assert report["transformers"] == a.transformers.__version__
  assert report["fixture_config_sha256"] == {
    name: hashlib.sha256(a.config(name).to_json_string(use_diff=False).encode()).hexdigest()
    for name in ("llama", "moe_raw")
  }
  assert report["counts"] == {"verified": 2, "unknown": 1, "conflict": 1}
  assert report["splits"]["holdout"] == {
    "counts": {"verified": 1, "unknown": 1, "conflict": 1},
    "expected_measurements": 282,
    "measurements": 94,
    "expected_expert_id_stages": 15,
    "expert_id_stages": 5,
  }
  direct, missing, changed, native = report["profiles"]
  for row, (split, case, dtype, seed, prefix, chunks) in zip(
    report["profiles"], requests, strict=True
  ):
    assert (row["split"], row["case"], row["dtype"], row["seed"]) == (split, case, str(dtype), seed)
    assert (row["batch"], row["prefix"], row["decode_chunk_lengths"]) == (2, prefix, list(chunks))
    assert row["exported_decode_steps"] == [len(chunks) - 1, len(chunks)]
  for row, status in ((missing, "unknown"), (changed, "conflict")):
    assert row["status"] == status and "decode.3.sdpa_0.key_rope" in row["reason"]
    assert "measurements" not in row and "expert_id_stages" not in row
  assert direct["first_exported_decode_history"] == "reference_cast"
  assert len(direct["measurements"]) == 35 and direct["expert_id_stages"] == []
  assert native["first_exported_decode_history"] == "eager_cache"
  assert native["expert_id_stages"] == sorted(
    f"{stage}.expert_ids_1" for stage in ("prefill", "decode.1", "decode.2", "decode.3", "decode.4")
  )
  assert len(native["measurements"]) == 94
  assert native["measurements"]["prefill.router_logits_1"]["dtype"] == "torch.float32"
  selected = native["measurements"]["decode.4.selected_1"]
  eps = torch.finfo(torch.float16).eps
  assert 0 < selected["absolute"] <= selected["absolute_limit"] == eps / 32
  assert 0 < selected["relative"] <= selected["relative_limit"] == eps * 4


@pytest.mark.parametrize(
  "args,counts,status",
  [
    ([], {"verified": 74}, 0),
    (["--sdpa-precision"], {"verified": 336}, 0),
    (["--sdpa-precision"], {"verified": 335, "unknown": 1}, 1),
    (["--sdpa-precision"], {"verified": 335, "conflict": 1}, 1),
    (["--sdpa-precision"], {"verified": 335}, 1),
    (["--sdpa-precision"], {}, 1),
  ],
)
def test_attention_cli(args, counts, status, monkeypatch, capsys):
  import json

  import attention_numerics as a

  report = {
    "counts": counts,
    "profiles": [{"status": k} for k, n in counts.items() for _ in range(n)],
  }
  monkeypatch.setattr(a, "sdpa_audit" if args else "audit", lambda: report)
  monkeypatch.setattr(a, "audit" if args else "sdpa_audit", lambda: pytest.fail("wrong audit"))
  assert a.main(args) == status
  assert capsys.readouterr().out == json.dumps(report, sort_keys=True, indent=2) + "\n"


def test_attention_cli_rejects_abbreviations_and_nonfinite_values(monkeypatch, capsys):
  import attention_numerics as a

  monkeypatch.setattr(a, "sdpa_audit", lambda: {"error": float("nan")})
  with pytest.raises(SystemExit) as error:
    a.main(["--sdpa"])
  assert error.value.code == 2
  with pytest.raises(ValueError):
    a.main(["--sdpa-precision"])
  assert not capsys.readouterr().out
