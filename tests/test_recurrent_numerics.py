"""Independent numerical controls on tiny CPU models. No checkpoint access."""

import pytest
import torch


@pytest.mark.parametrize("family", ["mamba", "falcon_mamba"])
@pytest.mark.parametrize("length", [1, 3, 4, 5])
def test_selective_mixer(family, length):
  from recurrent_numerics import check_mixer

  errors = check_mixer(family, length)
  assert len(errors) == 9
  assert all(0 <= e < 1e-5 for e in errors.values())


def test_skip_omission_can_pass_full_vs_cached(monkeypatch):
  from recurrent_numerics import check_mixer, tiny_model
  from transformers.models.mamba import modeling_mamba as impl

  scan = impl.mamba_scan_forward

  def no_skip(module, *args, **kwargs):
    saved = module.D.clone()
    try:
      module.D.zero_()
      return scan(module, *args, **kwargs)
    finally:
      module.D.copy_(saved)

  with torch.no_grad(), torch.random.fork_rng(devices=[]):
    torch.manual_seed(603)
    model = tiny_model("mamba")
    ids = torch.randint(1, 128, (2, 6))
    clean = model(ids, use_cache=True)
    monkeypatch.setattr(impl, "mamba_scan_forward", no_skip)
    full = model(ids, use_cache=True)
    prefix = model(ids[:, :-1], use_cache=True)
    step = model(ids[:, -1:], cache=prefix.cache, use_cache=True)
    torch.testing.assert_close(step.logits, full.logits[:, -1:])
    assert (clean.logits - full.logits).abs().max() > 0.01
    for i in range(2):
      torch.testing.assert_close(full.cache.get_conv_state(i), step.cache.get_conv_state(i))
      torch.testing.assert_close(
        full.cache.get_recurrent_state(i), step.cache.get_recurrent_state(i)
      )
    with pytest.raises(ValueError, match="mamba.*prefill.*output"):
      check_mixer("mamba", 5)


@pytest.mark.parametrize("change", ["missing", "broadcast", "nonfinite", "value"])
def test_invalid_measurement(change):
  from recurrent_numerics import compare

  original = torch.ones(2, 1)
  changed = {
    "missing": None,
    "broadcast": original[0],
    "nonfinite": original * torch.inf,
    "value": -original,
  }[change]
  with pytest.raises(ValueError, match="decode.2.state"):
    compare("decode.2.state", changed, original.double())


@pytest.mark.parametrize("length", [1, 4, 9])
def test_zamba_interleaved_heads(length):
  from recurrent_numerics import check_mixer

  errors = check_mixer("zamba", length)
  assert len(errors) == 9 and max(errors.values()) < 1e-5


def test_zamba_decode_cannot_swap_head_projections(monkeypatch):
  from recurrent_numerics import check_mixer
  from transformers.models.zamba.modeling_zamba import ZambaMambaMixer

  forward = ZambaMambaMixer.forward

  def other_head(m, hidden, **kwargs):
    if hidden.size(1) == 1:
      m.x_proj_weight.copy_(m.x_proj_weight.flip(0))
    return forward(m, hidden, **kwargs)

  monkeypatch.setattr(ZambaMambaMixer, "forward", other_head)
  with pytest.raises(ValueError, match=r"zamba.5.decode.1.state"):
    check_mixer("zamba", 5)


@pytest.mark.parametrize("family", ["bamba", "granitemoehybrid", "nemotron_h"])
@pytest.mark.parametrize("length", [7, 8, 9, 17])
def test_grouped_scan(family, length):
  from recurrent_numerics import check_mixer

  errors = check_mixer(family, length)
  assert len(errors) == 9 and max(errors.values()) < 1e-5


@pytest.mark.parametrize("family", ["bamba", "granitemoehybrid", "nemotron_h"])
@pytest.mark.parametrize("role,field", [("write", "state"), ("read", "output")])
def test_grouped_head_ownership(monkeypatch, family, role, field):
  from importlib import import_module

  from recurrent_numerics import check_mixer

  impl = import_module(f"transformers.models.{family}.modeling_{family}")
  scan = impl.mamba2_scan_forward

  def exchange(m, x, b, c, *args, **kwargs):
    if role == "write":
      b = b.roll(m.ssm_state_size, -1)
    else:
      c = c.roll(m.ssm_state_size, -1)
    return scan(m, x, b, c, *args, **kwargs)

  monkeypatch.setattr(impl, "mamba2_scan_forward", exchange)
  with pytest.raises(ValueError, match=f"{family}.9.prefill.{field}"):
    check_mixer(family, 9)


@pytest.mark.parametrize("length", [1, 63, 64, 65, 129])
def test_delta_chunk_against_token_rule(length):
  from recurrent_numerics import check_mixer

  errors = check_mixer("qwen3_next", length)
  assert len(errors) == 9 and max(errors.values()) < 1e-5


def test_delta_decode_needs_prediction_correction(monkeypatch):
  from recurrent_numerics import check_mixer
  from transformers.models.qwen3_next import modeling_qwen3_next as impl

  step = impl.torch_recurrent_gated_delta_rule

  def uncorrected(q, k, v, **kwargs):
    # Adding back the previous prediction cancels its subtraction in the update.
    key = impl.l2norm(k[:, 0]).repeat_interleave(2, 1)
    memory = kwargs["initial_state"] * kwargs["g"][:, 0].exp()[..., None, None]
    prediction = torch.einsum("bhk,bhkv->bhv", key, memory)
    return step(q, k, v + prediction[:, None], **kwargs)

  monkeypatch.setattr(impl, "torch_recurrent_gated_delta_rule", uncorrected)
  with pytest.raises(ValueError, match="qwen3_next.65.decode.1.state"):
    check_mixer("qwen3_next", 65)


@pytest.mark.parametrize("length", [1, 5, 17])
def test_rwkv_explicit_history(length):
  from recurrent_numerics import check_rwkv

  row = check_rwkv(length)
  assert row["status"] == "verified"
  errors = row["max_absolute_errors"]
  assert len(errors) == 21 and max(errors.values()) < 1e-5
  assert f"rwkv.{length}.decode.2.key_input" in errors


@pytest.mark.parametrize("batch", [2, 3])
def test_rwkv_batch_mismatch_is_localized(batch):
  from recurrent_numerics import check_rwkv

  row = check_rwkv(5, batch)
  errors = row["max_absolute_errors"]
  if row["status"] == "verified":
    assert len(errors) == 21
    return
  prefix = "rwkv.5.decode.1."
  assert row["status"] == "conflict"
  assert row["reason"] == (
    f"{prefix}key_input: expected ({batch}, 1, 32), got ({batch}, {batch}, 32)"
  )
  assert set(row["conflicts"]) == {
    prefix + name
    for name in ("key_input", "output", "ff_shift", "numerator", "denominator", "peak")
  }
  assert prefix + "attention_shift" in errors and len(errors) == 8


@pytest.mark.parametrize("fault", ["missing", "cross_row", "short_state"])
def test_rwkv_evidence(monkeypatch, fault):
  import recurrent_numerics as n

  model = n.tiny_model("rwkv")
  block = model.rwkv.blocks[1]
  key = block.attention.key
  if fault == "missing":
    monkeypatch.setattr(key, "_call_impl", key.forward)
  elif fault == "cross_row":
    key.register_forward_pre_hook(lambda mod, args: (args[0].flip(0),))
  else:
    block.register_forward_hook(lambda mod, args, out: (out[0], out[1][:-1], *out[2:]))
  monkeypatch.setattr(n, "tiny_model", lambda family: model)
  monkeypatch.setattr(n, "profiles", lambda: [("rwkv", 5, 2, None)])
  row = n.audit()["profiles"][0]
  assert row["status"] == ("conflict" if fault == "cross_row" else "unknown")
  assert row["reason"].startswith(
    "rwkv.5.prefill." + ("peak" if fault == "short_state" else "key_input")
  )
  assert not any("decode" in key for key in row["max_absolute_errors"])


@pytest.mark.parametrize("plane", range(5))
def test_rwkv_dropped_state(monkeypatch, plane):
  from recurrent_numerics import RWKV_PLANES, check_rwkv
  from transformers.models.rwkv.modeling_rwkv import RwkvBlock

  forward = RwkvBlock.forward

  def erase(block, hidden, **kwargs):
    output, state, *rest = forward(block, hidden, **kwargs)
    if hidden.size(1) == 1:
      state[plane][:, :, block.layer_id] = 0
    return output, state, *rest

  monkeypatch.setattr(RwkvBlock, "forward", erase)
  row = check_rwkv(5)
  assert row["status"] == "conflict"
  assert list(row["conflicts"]) == [f"rwkv.5.decode.1.{RWKV_PLANES[plane]}"]


@pytest.mark.parametrize(
  "family",
  [
    "mamba",
    "falcon_mamba",
    "zamba",
    "bamba",
    "granitemoehybrid",
    "nemotron_h",
    "qwen3_next",
    "rwkv",
  ],
)
def test_export_replays_two_steps(family):
  from recurrent_numerics import check_export

  errors = check_export(family, torch.float32)
  assert "prefill.logits" in errors
  for step in (1, 2):
    assert f"decode.{step}.logits" in errors
    assert f"decode.{step}.rows" in errors
    assert any(key.startswith(f"decode.{step}.present_recurrent_0") for key in errors)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_export_precision(dtype):
  from recurrent_numerics import check_export

  errors = check_export("mamba", dtype)
  assert len(errors) == 11


@pytest.mark.parametrize("change", ["cross_layer", "dtype", "missing"])
def test_export_rejects_bad_handoff(monkeypatch, change):
  from recurrent_numerics import check_export

  from llm_dag_tracer.meta_loader import DecodeWrapper

  forward = DecodeWrapper.forward

  def changed(self, *args):
    logits, first, a, second, b = forward(self, *args)
    if change == "cross_layer":
      return logits, first, b, second, a
    if change == "dtype":
      return logits, first, a.half(), second, b
    return logits, first, a, second

  monkeypatch.setattr(DecodeWrapper, "forward", changed)
  field = "outputs" if change == "missing" else "present_recurrent_0"
  with pytest.raises(ValueError, match=f"decode.1.{field}"):
    check_export("mamba", torch.float32)


@pytest.mark.parametrize("batch", [2, 3])
def test_rwkv_batched_export_checks_full_rows(batch):
  from recurrent_numerics import NumericalConflict, check_export

  try:
    errors = check_export("rwkv", torch.float32, batch=batch)
  except NumericalConflict as exc:
    assert str(exc) == f"decode.1.rows: expected ({batch}, 1, 128), got ({batch}, {batch}, 128)"
  else:
    assert len(errors) == 65
    assert max(errors.values()) < 1e-5
    assert "decode.2.rows.recurrent_2_4" in errors


def test_rwkv_export_rejects_shared_state_error(monkeypatch):
  from recurrent_numerics import NumericalConflict, check_export
  from transformers.models.rwkv.modeling_rwkv import RwkvBlock

  forward = RwkvBlock.forward

  def drop_peak(block, hidden, **kwargs):
    out = forward(block, hidden, **kwargs)
    if hidden.size(1) == 1 and block.layer_id == 1:
      out[1][4][:, :, 1] = 0
    return out

  # Both the native step and the export carry this same corrupt update.
  monkeypatch.setattr(RwkvBlock, "forward", drop_peak)
  with pytest.raises(NumericalConflict, match=r"decode.1.rows.recurrent_1_4"):
    check_export("rwkv", torch.float32)


def test_numerical_matrix_keeps_release_counts_separate():
  from recurrent_numerics import profiles

  cases = list(profiles())
  assert len(cases) == len(set(cases)) == 59
  assert ("rwkv", 5, 2, None) in cases and ("rwkv", 5, 3, None) in cases
  assert all(("rwkv", 5, b, torch.float32) in cases for b in (2, 3))
  assert len([1 for *_, dtype in cases if dtype is not None]) == 26


def test_export_does_not_specialize_to_example_cache(monkeypatch):
  from recurrent_numerics import check_export

  from llm_dag_tracer.meta_loader import DecodeWrapper

  forward = DecodeWrapper.forward

  def zero_history(self, ids, mask, positions, *history):
    return forward(self, ids, mask, positions, *(torch.zeros_like(t) for t in history))

  monkeypatch.setattr(DecodeWrapper, "forward", zero_history)
  with pytest.raises(ValueError, match=r"decode.1.(logits|present_)"):
    check_export("mamba", torch.float32)


def test_reference_rejects_silent_precision_change():
  from recurrent_numerics import compare

  with pytest.raises(ValueError, match="output.*dtype"):
    compare("output", torch.ones(2).half(), torch.ones(2).double())


def test_unavailable_cpu_operator_is_unknown(monkeypatch):
  import recurrent_numerics as numerics

  def missing(*args):
    raise ValueError("CPU implementation unavailable")

  monkeypatch.setattr(numerics, "profiles", lambda: [("mamba", 1, 2, None)])
  monkeypatch.setattr(numerics, "check_mixer", missing)
  report = numerics.audit()
  assert report["counts"] == {"unknown": 1}
  assert report["scope"] == "synthetic_cpu"
  assert "CPU implementation unavailable" in report["profiles"][0]["reason"]


@pytest.mark.parametrize("batch", [2, 3])
def test_rwkv_controls_use_the_same_rows(monkeypatch, batch):
  import recurrent_numerics as n

  model = n.tiny_model("rwkv")
  seen = []
  model.rwkv.blocks[1].register_forward_pre_hook(lambda mod, args: seen.append(args[0].clone()))
  monkeypatch.setattr(n, "tiny_model", lambda family: model)
  row = n.check_rwkv(5, batch)
  controls = row["row_controls"]
  assert len(controls) == batch
  batched = [x for x in seen if x.size(0) == batch]
  singles = [x for x in seen if x.size(0) == 1]
  assert len(singles) == 3 * batch
  for i, control in enumerate(controls):
    for j, actual in enumerate(batched):
      assert singles[3 * i + j].equal(actual[i : i + 1])
    assert control["status"] == "verified"
    assert len(control["max_absolute_errors"]) == 21
    assert "rwkv.5.decode.2.peak" in control["max_absolute_errors"]


@pytest.mark.parametrize("missing", [False, True])
def test_rwkv_control_failure_stays_separate(monkeypatch, missing):
  import recurrent_numerics as n

  model = n.tiny_model("rwkv")

  def corrupt(mod, args):
    if args[0].size(0) == 1:
      if missing:
        raise RuntimeError("row unavailable")
      return (args[0] + 1,)

  model.rwkv.blocks[1].attention.key.register_forward_pre_hook(corrupt)
  monkeypatch.setattr(n, "tiny_model", lambda family: model)
  result = n.check_rwkv(5, 2)
  assert result["status"] in ("conflict", "verified")
  assert "rwkv.5.prefill.key_input" in result["max_absolute_errors"]
  for control in result["row_controls"]:
    assert control["status"] == ("unknown" if missing else "conflict")
    assert ("row unavailable" if missing else "key_input") in control["reason"]


@pytest.mark.parametrize("batch,length", [(1, 1), (2, 6), (3, 4)])
def test_recurrent_gemma_cpu_handoffs(batch, length):
  from recurrent_numerics import check_gemma_state

  rng = torch.get_rng_state()
  result = check_gemma_state(batch, length)
  errors = result["max_absolute_errors"]
  assert torch.equal(rng, torch.get_rng_state())
  assert max(errors.values()) < 1e-5
  for i in (1, 2):
    for role in ("conv_0", "conv_1", "key_2", "value_2", "recurrent_3", "recurrent_0"):
      assert f"decode.{i}.present_{role}" in errors
    assert f"decode.{i}.rows" in errors
    assert f"decode.{i}.explicit" in errors
  assert result["native"]["fresh"]["status"] == "verified"
  assert result["native"]["implicit.2"]["status"] in ("verified", "conflict")
  assert result["native"]["reuse"]["status"] in ("verified", "conflict")


@pytest.mark.parametrize("name", ["past_conv_0", "past_recurrent_3"])
def test_recurrent_gemma_cannot_drop_history(monkeypatch, name):
  import recurrent_numerics as n

  replay = n.replay_program

  def drop(prepared, inputs, stage, vocab):
    if stage == "decode.1":
      inputs[name] = torch.zeros_like(inputs[name])
    return replay(prepared, inputs, stage, vocab)

  monkeypatch.setattr(n, "replay_program", drop)
  with pytest.raises(n.NumericalConflict, match=r"decode\.1\."):
    n.check_gemma_state(2, 6)


@pytest.mark.parametrize(
  "length,width,kernel", [(1, 64, 4), (2, 48, 4), (4, 48, 2), (6, 64, 4), (7, 64, 1)]
)
def test_gemma_independent_scan(length, width, kernel):
  from gemma_numerics import check_block

  before = torch.get_rng_state()
  errors = check_block(length, width, kernel)
  assert torch.equal(before, torch.get_rng_state())
  assert set(errors) == {
    f"{stage}.{role}"
    for stage in ("prefill", "decode.1", "decode.2")
    for role in ("conv", "state", "reads", "output")
    if kernel > 1 or role != "conv"
  }
  assert max(errors.values()) < 1e-5


@pytest.mark.parametrize("fault", ["conv", "state", "reads", "output", "reset", "missing"])
def test_gemma_scan_detects_local_corruption(monkeypatch, fault):
  from gemma_numerics import check_block
  from recurrent_numerics import NumericalConflict
  from transformers.models.recurrent_gemma.modeling_recurrent_gemma import (
    RecurrentGemmaRecurrentBlock,
    RecurrentGemmaRglru,
  )

  original = RecurrentGemmaRecurrentBlock.forward
  gate = RecurrentGemmaRglru.forward

  def corrupt_gate(self, x, positions):
    result = gate(self, x, positions)
    if fault == "reads" and x.size(1) > 1:
      assert isinstance(result, torch.Tensor)
      result[:, 0] = 0
    return result

  def change(self, x, position_ids, **kwargs):
    if fault == "reset" and x.size(1) == 1:
      position_ids = position_ids.clamp_min(1)
    y, _ = original(self, x, position_ids=position_ids, **kwargs)
    if x.size(1) == 1:
      if fault == "conv":
        self.conv1d_state = self.conv1d_state.flip(-1)
      if fault in ("state", "missing"):
        self.rg_lru.recurrent_states = (
          None if fault == "missing" else self.rg_lru.recurrent_states.flip(0)
        )
      if fault == "output":
        y = y + 1
    return y, None

  monkeypatch.setattr(RecurrentGemmaRecurrentBlock, "forward", change)
  monkeypatch.setattr(RecurrentGemmaRglru, "forward", corrupt_gate)
  role = {"reset": "state", "missing": "state"}.get(fault, fault)
  stage = "prefill" if fault == "reads" else "decode.1"
  with pytest.raises(
    ValueError if fault == "missing" else NumericalConflict, match=f"{stage}.{role}"
  ):
    check_block(6, 48, 4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("pad", [0, 77])
def test_gemma_padded_replay(dtype, pad):
  from gemma_numerics import check_padded

  before = torch.get_rng_state()
  result = check_padded(dtype, pad)
  assert torch.equal(before, torch.get_rng_state())
  assert result["dtype"] == str(dtype) and result["masked_id"] == pad
  errors = result["export_max_absolute_errors"]
  assert len(errors) == 19 and max(errors.values()) < 1e-5
  rounded = result["scan_replay_max_absolute_errors"]
  assert len(rounded) == 18 and max(rounded.values()) == 0
  drift = result["drift"]
  assert drift["prefill.implicit"]["max_abs"] > 0.01
  for stage in ("prefill", "decode.1", "decode.2"):
    assert drift[f"{stage}.row.0"]["max_abs"] < 0.02
    if pad == 77:
      assert drift[f"{stage}.row.1"]["max_abs"] > 0.04
    if dtype == torch.float32:
      assert drift[f"{stage}.prefix"]["within_fp32_tolerance"]
      assert drift[f"{stage}.row.1"]["within_fp32_tolerance"] == (pad == 0)
    for layer in (0, 1, 3):
      for role in ("projection", "filtered", "decay", "drive", "accumulation", "readout"):
        item = drift[f"{stage}.local.{layer}.{role}"]
        assert 0 <= item["rms"] <= item["max_abs"]
        if dtype == torch.float32 or role == "accumulation":
          assert item["within_fp32_tolerance"]
        elif role in ("projection", "readout"):
          assert item["max_abs"] > 0
      for role in ("conv", "state", "output"):
        item = drift[f"{stage}.scan.{layer}.{role}"]
        assert 0 <= item["rms"] <= item["max_abs"]
        if dtype == torch.float32:
          assert item["within_fp32_tolerance"]


@pytest.mark.parametrize("fault", ["mask", "row", "tail", "dtype", "missing"])
def test_gemma_padded_export_must_agree_with_native(monkeypatch, fault):
  import gemma_numerics as n

  replay = n.replay_program

  def corrupt(prepared, inputs, stage, vocab):
    if stage == "prefill" and fault == "mask":
      inputs["attention_mask"] = torch.ones_like(inputs["attention_mask"])
    if stage == "decode.1" and fault == "row":
      inputs["position_ids"] = inputs["position_ids"].flip(0)
    output = replay(prepared, inputs, stage, vocab)
    if stage != "decode.1":
      return output
    values = list(output)
    if fault == "tail":
      values[prepared.output_names.index("present_conv_1")] = values[1]
    if fault == "dtype":
      values[-1] = values[-1].bfloat16()
    return values[:-1] if fault == "missing" else values

  monkeypatch.setattr(n, "replay_program", corrupt)
  with pytest.raises(
    n.NumericalConflict, match="prefill.logits" if fault == "mask" else "decode.1"
  ):
    n.check_padded(torch.bfloat16, 77)


@pytest.mark.parametrize("fault", ["reset", "drive", "reads", "state", "missing", "dtype"])
def test_gemma_scan_boundary_faults(monkeypatch, fault):
  import gemma_numerics as n

  original = n.check_stages

  def corrupt(key, block, captured, positions, state, *args):
    if key == "decode.2.local.3.":
      if fault == "missing":
        captured["decay"].pop()
      elif fault == "dtype":
        captured["drive"][-1] = captured["drive"][-1].float()
      elif fault == "state":
        state = state.bfloat16().float()
      elif fault == "reset":
        captured["reset"][-1] = ~captured["reset"][-1]
      else:
        captured[fault][-1] = captured[fault][-1].flip(0)
    return original(key, block, captured, positions, state, *args)

  monkeypatch.setattr(n, "check_stages", corrupt)
  with pytest.raises(ValueError, match=r"decode\.2\.local\.3\."):
    n.check_padded(torch.bfloat16, 77)


def test_gemma_zero_pad_projection_bias():
  from gemma_numerics import check_padding_bias

  before = torch.get_rng_state()
  result = check_padding_bias()
  assert torch.equal(before, torch.get_rng_state())
  assert set(result) == {"6", "7", "8"}
  for errors in result.values():
    assert set(errors) == {"unbiased", "biased", "isolated", "unmasked_row", "window"}
    assert errors["biased"] > 1e-3
    assert max(v for k, v in errors.items() if k != "biased") < 1e-5


@pytest.mark.parametrize("fault", ["window", "row"])
def test_gemma_padding_controls_reject_incomplete_isolation(monkeypatch, fault):
  import gemma_numerics as n

  build = n.tiny_model

  def damage(family):
    model = build(family)
    block = model.model.layers[0].temporal_block

    def edit(module, args, out):
      if out.size(0) == 2 and module.bias[0] != 0:
        out[int(fault == "window"), :3] += 0.2
      return out

    block.linear_x.register_forward_hook(edit)
    return model

  monkeypatch.setattr(n, "tiny_model", damage)
  with pytest.raises(n.NumericalConflict, match="window" if fault == "window" else "unmasked_row"):
    n.check_padding_bias()


@torch.no_grad()
def test_gemma_interleaved_decode_requests():
  from copy import deepcopy

  from gemma_numerics import padded_inputs
  from recurrent_numerics import compare, gemma_states
  from transformers import DynamicCache

  from llm_dag_tracer.meta_loader import prepare_meta_model

  model, ids, mask, positions = padded_inputs(torch.float32, 0)
  model.model.layers[0].temporal_block.linear_x.bias.fill_(0.05)
  prep = prepare_meta_model(
    model.config,
    mode="decode",
    batch_size=2,
    cache_len=6,
    fold_layers=False,
    dtype_override="float32",
  )
  requests = {}
  for pad in (0, 77):
    fresh = deepcopy(model)
    ids[1, :3] = pad
    cache = DynamicCache(config=fresh.config)
    fresh(
      ids[:, :6],
      attention_mask=mask[:, :6],
      position_ids=positions[:, :6],
      use_cache=True,
      cache=cache,
    )
    prior = tuple(t.clone() for t in gemma_states(fresh, cache).values())
    token, timing, padding = ids[:, 6:7], positions[:, 6:7], mask[:, :7]
    expected = fresh(
      token, attention_mask=padding, position_ids=timing, use_cache=True, cache=cache
    )
    targets = (expected.logits, *gemma_states(fresh, cache).values())
    requests[pad] = (prior, tuple(t.clone() for t in targets))
  assert not torch.equal(requests[0][1][0][1], requests[77][1][0][1])
  assert torch.equal(requests[0][1][0][0], requests[77][1][0][0])
  # Deliberately start the wrapper with unrelated nonempty module state.
  prep.wrapper.m = fresh
  originals = tuple(gemma_states(fresh, cache).values())
  for pad in (0, 77, 0):
    past, expected = requests[pad]
    before = [t.clone() for t in past]
    observed = prep.wrapper(token, padding, timing, *past)
    for name, value, target in zip(prep.output_names, observed, expected, strict=True):
      compare(name, value, target)
    assert all(torch.equal(a, b) for a, b in zip(past, before, strict=True))
    restored = tuple(gemma_states(fresh, cache).values())
    for value, original, target in zip(restored, originals, requests[77][1][1:], strict=True):
      assert value is original and torch.equal(value, target)


@pytest.mark.parametrize("kv", [1, 2, 4])
@pytest.mark.parametrize("length", [3, 5, 8])
def test_gemma_attention_cpu(kv, length):
  from gemma_numerics import check_attention

  errors = check_attention(kv, length)
  assert set(errors) == {
    f"{stage}.{role}"
    for stage in ("prefill", "decode.1", "decode.2")
    for role in ("mask", "key", "value", "attention", "residual")
  }
  assert max(errors.values()) < 1e-5


@pytest.mark.parametrize("kv,length", [(1, 3), (2, 5), (4, 8)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gemma_attention_precision(kv, length, dtype):
  from gemma_numerics import check_attention_precision

  row = check_attention_precision(kv, length, dtype)
  stages = ("prefill", "decode.1", "decode.2")
  exact = row["replay"]
  assert set(exact) == {
    f"{stage}.{role}"
    for stage in stages
    for role in (
      "mask",
      "query",
      "keys",
      "values",
      "retained_key",
      "retained_value",
      "context",
      "output",
    )
  }
  assert not any(exact.values())
  drift = row["drift"]
  assert set(drift) == {
    f"{stage}.{role}"
    for stage in stages
    for role in (
      "local.query",
      "local.key",
      "local.context",
      "local.output",
      "prefix.key",
      "prefix.value",
      "prefix.output",
    )
  }
  assert not drift["prefill.local.query"]["within_fp32_tolerance"]
  assert not drift["decode.2.prefix.output"]["within_fp32_tolerance"]


@pytest.mark.parametrize("fault", ["query", "keys", "retained_value", "context", "mask", "missing"])
def test_gemma_precision_fault(monkeypatch, fault):
  from gemma_numerics import check_attention_precision
  from recurrent_numerics import NumericalConflict
  from transformers.models.recurrent_gemma import modeling_recurrent_gemma as impl

  rotate = impl.apply_rotary_pos_emb
  forward = impl.RecurrentGemmaAttention.forward

  def changed(q, k, *args, **kwargs):
    query, keys = rotate(q, k, *args, **kwargs)
    if query.size(2) == 1:
      if fault == "query":
        query = query.flip(0)
      if fault == "keys":
        keys = keys.flip(0)
    return query, keys

  def corrupt(self, hidden, **kwargs):
    if fault == "mask" and hidden.size(1) == 1:
      kwargs["attention_mask"][1, :, :, 1].logical_not_()
    if fault == "context" and hidden.size(1) == 1:
      with self.o_proj.register_forward_pre_hook(
        lambda module, args: (args[0].flip(0),), prepend=True
      ):
        return forward(self, hidden, **kwargs)
    result = forward(self, hidden, **kwargs)
    if hidden.size(1) == 1:
      slot = kwargs["cache"].layers[0]
      if fault == "retained_value":
        slot.values = slot.values.flip(2)
      if fault == "missing":
        slot.keys = None
    return result

  monkeypatch.setattr(impl, "apply_rotary_pos_emb", changed)
  monkeypatch.setattr(impl.RecurrentGemmaAttention, "forward", corrupt)
  role = "retained_key" if fault == "missing" else fault
  with pytest.raises(
    ValueError if fault == "missing" else NumericalConflict, match=f"decode.1.{role}"
  ):
    check_attention_precision(2, 8, torch.bfloat16)


@pytest.mark.parametrize("fault", ["position", "mask", "value", "attention", "missing", "residual"])
def test_gemma_attention_cpu_faults(monkeypatch, fault):
  from gemma_numerics import check_attention
  from recurrent_numerics import NumericalConflict
  from transformers.models.recurrent_gemma.modeling_recurrent_gemma import (
    RecurrentGemmaAttention,
    RecurrentGemmaMlp,
  )

  attention = RecurrentGemmaAttention.forward
  mlp = RecurrentGemmaMlp.forward

  def change(self, hidden, **kwargs):
    if hidden.size(1) == 1:
      if fault == "position":
        kwargs["position_ids"] = kwargs["position_ids"].flip(0)
      if fault == "mask":
        kwargs["attention_mask"][1, :, :, 1].logical_not_()
    output, weights = attention(self, hidden, **kwargs)
    if hidden.size(1) == 1:
      slot = kwargs["cache"].layers[self.layer_idx]
      if fault == "value":
        slot.values = slot.values.flip(2)
      if fault == "missing":
        slot.keys = None
      if fault == "attention":
        output = output + 0.01
    return output, weights

  def corrupt_mlp(self, x):
    y = mlp(self, x)
    return y + 0.01 if fault == "residual" and x.size(1) == 1 else y

  monkeypatch.setattr(RecurrentGemmaAttention, "forward", change)
  monkeypatch.setattr(RecurrentGemmaMlp, "forward", corrupt_mlp)
  role = {"position": "key", "missing": "key"}.get(fault, fault)
  with pytest.raises(
    ValueError if fault == "missing" else NumericalConflict, match=f"decode.1.{role}"
  ):
    check_attention(2, 8)


@pytest.mark.parametrize("fold", [True, False])
def test_gemma_recurrent_only_graph(fold):
  from recurrent_numerics import tiny_config

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.causal_inventory import full_model
  from llm_dag_tracer.semantics import check_paths

  cfg = tiny_config("recurrent_gemma")
  cfg.block_types = ["recurrent"]
  cfg.lru_width = 48
  model = full_model(dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"]))
  graph = trace_model(cfg, mode="decode", batch_size=2, cache_len=6, fold_layers=fold, enrich=False)
  assert verify.recurrent_geometry(model, graph) == "recurrent_gemma_state"
  assert verify.attention_geometry(model, graph) is None
  assert check_paths(graph)["qkv_rope"] == "unsupported"
  assert verify.normalization_paths(model, graph) == {"modules": 9, "calls": 3 if fold else 9}
  assert len(graph.outputs) == (3 if fold else 9)
  assert not any("scaled_dot_product" in n.op for n in graph.nodes)


@torch.no_grad()
def test_gemma_recurrent_only_cpu():
  from copy import deepcopy

  from recurrent_numerics import compare, replay_program, tiny_config
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer.meta_loader import prepare_meta_model

  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(835)
    cfg = tiny_config("recurrent_gemma")
    cfg.num_hidden_layers, cfg.block_types = 2, ["recurrent"]
    model = AutoModelForCausalLM.from_config(cfg).eval()
    tokens = torch.randint(1, 128, (2, 8))
  history = {}
  for end in (6, 7, 8):
    # The uncached model never constructs a DynamicCache. Read each FIR input directly.
    fresh = deepcopy(model)
    projected = []
    for layer in fresh.model.layers:
      layer.temporal_block.linear_x.register_forward_hook(
        lambda m, args, result, seen=projected: seen.append(result)
      )
    logits = fresh(tokens[:, :end], use_cache=False).logits[:, -1:]
    target = {}
    for i, x in enumerate(projected):
      target[f"conv_{i}"] = x.transpose(1, 2)[:, :, 1 - cfg.conv1d_width :]
      target[f"recurrent_{i}"] = fresh.model.layers[i].temporal_block.rg_lru.recurrent_states
    assert len(target) == 4
    if end == 6:
      history = target
      continue
    prep = prepare_meta_model(
      deepcopy(cfg),
      mode="decode",
      batch_size=2,
      cache_len=end - 1,
      fold_layers=False,
      dtype_override="float32",
    )
    prep.wrapper.m = model
    token = tokens[:, end - 1 : end]
    inputs = {
      "input_ids": token,
      "position_ids": torch.full_like(token, end - 1),
      "attention_mask": torch.ones_like(tokens[:, :end]),
      **{"past_" + k: v for k, v in history.items()},
    }
    with pytest.raises(ValueError, match="attention mask"):
      prep.wrapper(token, torch.ones_like(token), inputs["position_ids"], *history.values())
    output = replay_program(prep, inputs, f"decode.{end - 6}", cfg.vocab_size)
    actual = dict(zip(prep.output_names, output, strict=True))
    compare("logits", actual["logits"], logits)
    history = {k: actual["present_" + k] for k in target}
    for name, tensor in target.items():
      compare(name, history[name], tensor)


@pytest.mark.parametrize("pad", [0, 77])
@pytest.mark.parametrize("width,length", [(48, 2), (64, 6)])
def test_gemma_native_timing(width, length, pad):
  from gemma_numerics import check_native_timing

  rng = torch.get_rng_state()
  result = check_native_timing(width, length, pad)
  assert torch.equal(torch.get_rng_state(), rng)
  assert result["positions"]["absolute"] == [list(range(length + 2))] * 2
  assert result["positions"]["per_row"][1][-2:] == [length // 2, length // 2 + 1]
  assert result["positions"]["implicit"] == [list(range(length)) + [0, 0]] * 2
  errors = result["prefix_errors"]
  assert len(errors) == 3 * 3 * 10 and max(errors.values()) < 1e-5
  drift = result["differences"]
  for stage in ("prefill", "decode.1", "decode.2"):
    for name in ("row_0", "row_1", "recurrent_0", "key_2", "value_2", "conv_3"):
      assert f"{stage}.absolute_vs_per_row.{name}" in drift
    for name in ("row_0", "row_1", "key_2", "recurrent_0"):
      entry = drift[f"{stage}.implicit_vs_absolute.{name}"]
      assert entry["within_fp32_tolerance"] == (stage == "prefill")
    assert drift[f"{stage}.absolute_vs_per_row.row_0"]["within_fp32_tolerance"]
    assert not drift[f"{stage}.absolute_vs_per_row.row_1"]["within_fp32_tolerance"]


@pytest.mark.parametrize("fault", ["missing", "state", "position", "logits"])
def test_gemma_native_timing_fault(monkeypatch, fault):
  import gemma_numerics as n
  from transformers.models.recurrent_gemma.modeling_recurrent_gemma import RecurrentGemmaForCausalLM

  original = RecurrentGemmaForCausalLM.forward

  def corrupt(self, ids, **kwargs):
    step = ids.size(1) == 1 and kwargs.get("position_ids") is not None
    if step and fault == "position":
      kwargs["position_ids"] = kwargs["position_ids"] + 1
    out = original(self, ids, **kwargs)
    if step:
      block = self.model.layers[3].temporal_block
      if fault == "missing":
        block.conv1d_state = None
      if fault == "state":
        block.rg_lru.recurrent_states += 1
      if fault == "logits":
        assert out.logits is not None
        out.logits[1] += 1
    return out

  monkeypatch.setattr(RecurrentGemmaForCausalLM, "forward", corrupt)
  clue = {"missing": "conv_3", "state": "recurrent_3", "position": "position", "logits": "row_1"}
  with pytest.raises(ValueError, match=clue[fault]):
    n.check_native_timing(64, 6, 0)


@pytest.mark.parametrize("pad", [0, 77])
@pytest.mark.parametrize("width,length", [(48, 2), (64, 6)])
def test_gemma_native_cache_owners(width, length, pad):
  from gemma_numerics import check_native_timing

  first = check_native_timing(width, length, pad, attention_first=True)
  later = check_native_timing(width, length, pad)
  assert first["input_ids"] == later["input_ids"]
  assert first["attention_mask"] == later["attention_mask"]
  assert first["positions"]["per_row"] == later["positions"]["per_row"]
  assert first["positions"]["implicit"] == first["positions"]["absolute"]
  assert first["positions"]["implicit"] != later["positions"]["implicit"]
  for report, attention in ((first, 0), (later, 2)):
    assert report["layer_types"][attention] == "sliding_attention"
    for timing in ("absolute", "per_row", "implicit"):
      snapshots = report["cache_lengths"][timing]
      for stage, n in (
        ("initial", 0),
        ("prefill", length),
        ("decode.1", length + 1),
        ("decode.2", length + 2),
      ):
        slots = [0] * 4
        slots[attention] = n
        assert snapshots[stage] == {"layers": slots, "default": slots[0]}
    assert len(report["prefix_errors"]) == 90
    assert max(report["prefix_errors"].values()) < 1e-5
  changes = [r for k, r in first["differences"].items() if "implicit_vs_absolute" in k]
  assert len(changes) == 30 and all(r["max_abs"] == 0 for r in changes)


@pytest.mark.parametrize("fault", ["default", "layer", "implicit"])
def test_gemma_native_owner_faults(monkeypatch, fault):
  import gemma_numerics as n
  from transformers.models.recurrent_gemma.modeling_recurrent_gemma import RecurrentGemmaForCausalLM

  if fault == "implicit":
    original = RecurrentGemmaForCausalLM.forward

    def shifted(self, ids, **kwargs):
      if ids.size(1) == 1 and kwargs.get("position_ids") is None:
        kwargs["position_ids"] = torch.ones_like(ids)
      return original(self, ids, **kwargs)

    monkeypatch.setattr(RecurrentGemmaForCausalLM, "forward", shifted)
  elif fault == "layer":
    length = n.DynamicSlidingWindowLayer.get_seq_length
    monkeypatch.setattr(
      n.DynamicSlidingWindowLayer, "get_seq_length", lambda self: length(self) * 2
    )
  else:
    lookup = n.DynamicCache.get_seq_length
    monkeypatch.setattr(n.DynamicCache, "get_seq_length", lambda self, layer_idx=0: lookup(self, 2))

  clue = {"default": "default length", "layer": "layer 2", "implicit": "implicit.*position"}
  with pytest.raises(n.NumericalConflict, match=clue[fault]):
    n.check_native_timing(64, 6, 0)


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("width,length", [(48, 2), (64, 6)])
@pytest.mark.parametrize("pad", [0, 77])
def test_gemma_greedy(first, width, length, pad):
  from gemma_numerics import check_greedy

  report = check_greedy(width, length, pad, attention_first=first)
  assert len(report["continuation"]) == 2
  assert all(len(row) == 3 for row in report["continuation"])
  for i, stage in enumerate(("prefill", "decode.1", "decode.2")):
    step = report["steps"][stage]
    assert step["positions"][1][-1] == length - length // 2 + i - 1
    slots = [0] * 4
    slots[0 if first else 2] = length + i
    assert step["cache_lengths"] == {"layers": slots, "default": slots[0]}
    assert len(step["errors"]) == 9
    assert max(step["errors"].values()) < 1e-5


@pytest.mark.parametrize(
  "fault,clue",
  [
    ("position", "layer 3.*position"),
    ("input", "input"),
    ("missing", "recurrent_3"),
    ("conv_1", "conv_1"),
    ("value_2", "value_2"),
    ("logits", "logits"),
    ("token", "token"),
    ("step", "step"),
  ],
)
def test_gemma_greedy_fault(monkeypatch, fault, clue):
  import gemma_numerics as n

  capture = n.generate_steps

  def damaged(*args):
    out, calls = capture(*args)
    step = calls[1]
    if fault == "position":
      step["positions"][3][1, 0] += 1
    elif fault == "input":
      step["input_ids"][1, 0] += 1
    elif fault == "missing":
      del step["states"]["recurrent_3"]
    elif fault == "token":
      out.sequences[1, -2] += 1
    elif fault == "logits":
      out.logits[1][1, 0] += 1
    elif fault == "step":
      calls.pop()
    else:
      step["states"][fault][1, 0] += 1
    return out, calls

  monkeypatch.setattr(n, "generate_steps", damaged)
  with pytest.raises(ValueError, match=clue):
    n.check_greedy(64, 6, 77)


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("length", [1, 5, 6, 8])
@pytest.mark.parametrize("pad", [None, 77])
def test_gemma_greedy_window(first, length, pad):
  from gemma_numerics import check_greedy

  fresh, reused = [
    check_greedy(64, length, pad, attention_first=first, window=6, reuse=repeat)
    for repeat in (False, True)
  ]
  for key in ("input_ids", "attention_mask", "continuation"):
    assert fresh[key] == reused[key]
  assert (fresh["attention_mask"] is None) == (pad is None)
  assert fresh["prior_input_ids"] is None
  assert reused["prior_input_ids"] == fresh["input_ids"][::-1]
  for i, (stage, baseline) in enumerate(fresh["steps"].items()):
    step = reused["steps"][stage]
    assert step["positions"] == baseline["positions"]
    assert step["cache_lengths"] == baseline["cache_lengths"]
    assert step["kv_length"] == baseline["kv_length"] == min(length + i, 5)
    assert not baseline["mismatches"]
    if length > 1:
      assert not step["mismatches"]
    else:
      assert "logits" in step["mismatches"]
      assert "token" not in step["mismatches"]
      assert "recurrent_3" in step["mismatches"]
      if not i:
        assert ("conv_1" if first else "conv_0") in step["mismatches"]
      assert ("key_2" in step["mismatches"]) is (not first)
      assert "key_0" not in step["mismatches"]


def test_gemma_greedy_window_shared_fault(monkeypatch):
  import gemma_numerics as n

  states = n.gemma_states

  def truncated(*args):
    values = states(*args)
    values["value_2"] = values["value_2"][:, :, 1:]
    return values

  monkeypatch.setattr(n, "gemma_states", truncated)
  with pytest.raises(n.NumericalConflict, match="prefill.value_2"):
    n.check_greedy(64, 8, 77, window=6)


@pytest.mark.parametrize("width", [10, 14])
def test_gemma_odd_frequency_grid(width):
  from gemma_numerics import check_attention

  errors = check_attention(2, 8, head_dim=width)
  assert len(errors) == 15 and max(errors.values()) < 1e-5


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_gemma_odd_rotary_span(mode):
  from recurrent_numerics import tiny_config

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.causal_inventory import full_model
  from llm_dag_tracer.semantics import check_paths

  cfg = tiny_config("recurrent_gemma")
  cfg.head_dim, cfg.num_key_value_heads = 14, 2
  model = full_model(dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"]))
  graph = trace_model(cfg, mode=mode, batch_size=2, seq_len=6, cache_len=7, enrich=False)
  assert check_paths(graph)["qkv_rope"] == "match"
  assert verify.attention_geometry(model, graph) == "gqa"
  assert verify._gemma_attention_fields(model.model, model.config)["head_dim"][0] == 14
  owner = model.model.layers[2].temporal_block
  grid = owner.rotary_emb
  bins = torch.tensor([0, 2, 4, 6], dtype=torch.float32)
  grid.inv_freq = cfg.rope_parameters["rope_theta"] ** (-bins / 8)
  with pytest.raises(ValueError, match="inverse frequencies"):
    verify.attention_geometry(model, graph)
  grid.inv_freq = cfg.rope_parameters["rope_theta"] ** (-bins / 7)
  assert verify.attention_geometry(model, graph) == "gqa"
  # Same tensor span and a different denominator must fail the source check.
  assert graph.model.rope_scaling is not None
  graph.model.rope_scaling["partial_rotary_factor"] = 8 / 14
  with pytest.raises(ValueError, match="rotary factor"):
    verify.attention_geometry(model, graph)
  graph.model.rope_scaling["partial_rotary_factor"] = 6 / 14
  assert check_paths(graph)["qkv_rope"] == "mismatch"
  cfg = model.config
  cfg.head_dim = 13
  cfg.rope_parameters["partial_rotary_factor"] = 1.0
  owner.head_dim = 13
  owner.scaling = 13**-0.5
  with pytest.raises(ValueError, match="rotary span"):
    verify._gemma_attention_fields(model.model, cfg)


@pytest.mark.parametrize("first", [False, True])
def test_gemma_greedy_eos(first):
  from gemma_numerics import check_greedy

  report = check_greedy(64, 257, None, attention_first=first, window=6)
  step = report["steps"]["prefill"]
  assert step["raw_argmax"] == [39, 1]
  assert step["score_argmax"] == [39, 7 if first else 40]
  assert step["score_argmax"] == [row[0] for row in report["continuation"]]
  assert all(1 not in row for row in report["continuation"])


@pytest.mark.parametrize("fault", ["missing", "eos", "allowed", "dtype"])
def test_gemma_greedy_score_fault(monkeypatch, fault):
  import gemma_numerics as n

  capture = n.generate_steps

  def damaged(*args):
    out, calls = capture(*args)
    if fault == "missing":
      out.scores = None
    elif fault == "dtype" and out.scores is not None:
      out.scores = tuple(score.double() for score in out.scores)
    elif out.scores is not None:
      # Neither edit changes which token wins on this fixture.
      scores = out.scores[2].clone()
      scores[0, 1 if fault == "eos" else 9] = -100.0
      out.scores = (*out.scores[:2], scores)
    return out, calls

  monkeypatch.setattr(n, "generate_steps", damaged)
  with pytest.raises(ValueError, match="scores"):
    n.check_greedy(64, 6, 77)


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize(
  "eos,minimum", [((87,), 0), ((57,), 0), ((87, 57), 0), ((87, 57), 1), ((87, 57), 2)]
)
def test_gemma_greedy_stop(first, eos, minimum):
  from gemma_numerics import check_greedy

  report = check_greedy(
    64, 6, 77, attention_first=first, window=6, eos_ids=eos, min_new_tokens=minimum
  )
  assert report["eos_ids"] == list(eos) and report["min_new_tokens"] == minimum
  assert report["pad_token_id"] == 0
  both = len(eos) == 2 and not minimum
  assert len(report["steps"]) == (1 if both else 3)
  if minimum:
    expected = [[60 if first else 98] * 3, [112 if first else 22] * 3]
  elif both:
    expected = [[87], [57]]
  else:
    expected = [[87, 0, 0], [57] * 3] if eos == (87,) else [[87] * 3, [57, 0, 0]]
  assert report["continuation"] == expected
  for i, step in enumerate(report["steps"].values()):
    active = [not i or winner not in eos or bool(minimum) for winner in (87, 57)]
    assert step["active"] == active
    assert step["positions"][1][-1] == 2 + i
    assert step["kv_length"] == 5
    assert not step["mismatches"]
    assert len(step["errors"]) == 9
    if not all(active):
      assert step["live_row_logit_error"] < 1e-5
      assert step["score_argmax"][active.index(False)] != 0


@pytest.mark.parametrize(
  "fault,clue",
  [
    ("truncate", "stopped"),
    ("extra", "finished"),
    ("pad", "pad"),
    ("ended_score", "scores"),
    ("early_release", "scores"),
    ("late_release", "scores"),
    ("position", "position_ids"),
    ("state", "conv_0"),
    ("counter", "cache_lengths"),
    ("live", "logits"),
  ],
)
def test_gemma_greedy_stop_fault(monkeypatch, fault, clue):
  import gemma_numerics as n

  capture = n.generate_steps

  def damaged(*args):
    out, calls = capture(*args)
    out.scores = tuple(score.clone() for score in out.scores)
    if fault == "truncate":
      calls.pop()
      out.sequences = out.sequences[:, :-1]
      out.logits = out.logits[:-1]
      out.scores = out.scores[:-1]
    elif fault == "extra":
      calls.append(calls[-1])
      out.sequences = torch.cat((out.sequences, out.sequences[:, -1:]), 1)
      out.logits = out.logits * 2
      out.scores = out.scores * 2
    elif fault == "pad":
      out.sequences[0, -1] = out.scores[-1][0].argmax()
    elif fault == "ended_score":
      out.scores[2][0, 5] -= 1
    elif fault == "early_release":
      out.scores[0][0, 87] = out.logits[0][0, 87]
    elif fault == "late_release":
      out.scores[1][0, 87] = -torch.inf
    elif fault == "position":
      calls[2]["positions"][2][0, 0] += 1
    elif fault == "counter":
      calls[1]["cache_lengths"]["layers"][2] -= 1
    elif fault == "state":
      calls[2]["states"]["conv_0"][0, 0] += 1
    else:
      out.logits[2][1, 5] -= 1
      out.scores[2][1, 5] = out.logits[2][1, 5]
    return out, calls

  monkeypatch.setattr(n, "generate_steps", damaged)
  with pytest.raises(ValueError, match=clue):
    n.check_greedy(
      64,
      6,
      77,
      window=6,
      eos_ids=(87, 57) if fault == "extra" else (87,),
      min_new_tokens=int(fault.endswith("release")),
    )


@pytest.mark.parametrize("first", [False, True])
def test_gemma_isolation(first):
  from gemma_numerics import check_isolation

  report = check_isolation(first)
  assert report["prior_input_ids"] == report["input_ids"][::-1]
  controls = report["controls"]
  assert set(controls) == {"neither", "rg_lru", "conv", "both", "first_conv"}
  assert controls["neither"] == controls["rg_lru"]
  assert len(controls["neither"]["mismatches"]) == (20 if first else 26)
  assert len(controls["first_conv"]["mismatches"]) == (14 if first else 20)
  for reset, summary in controls.items():
    assert len(summary["errors"]) == 27
    if reset in ("conv", "both"):
      assert not summary["mismatches"]
      assert max(summary["errors"].values()) == 0
    else:
      assert all(f"{i}.logits" in summary["mismatches"] for i in range(3))
      assert ("0.key_2" in summary["mismatches"]) is (not first)
      initial = "0.recurrent_1" if first else "0.recurrent_0"
      assert (initial in summary["mismatches"]) is (reset != "first_conv")


@pytest.mark.parametrize(
  "fault",
  [
    "positions",
    "cache_lengths",
    "input_ids",
    "histories",
    "sequences",
    "steps",
    "logits",
    "missing logits",
    "restore",
  ],
)
def test_gemma_isolation_fault(monkeypatch, fault):
  import gemma_numerics as n

  capture = n.generate_steps

  def damaged(model, ids, *args):
    tail = model.model.layers[0].temporal_block.conv1d_state
    output, calls = capture(model, ids, *args)
    if tail is None:
      return output, calls
    if fault == "positions":
      calls[1][fault][2][0, 0] += 1
    elif fault == "cache_lengths":
      calls[2][fault]["layers"][2] -= 1
    elif fault == "input_ids":
      calls[1][fault][1, 0] += 1
    elif fault == "histories":
      del calls[2]["states"]["recurrent_3"]
    elif fault == "steps":
      calls.pop()
    elif fault == "logits":
      output.logits[2][0, 0] = torch.nan
    elif fault == "missing logits":
      output.logits = None
    elif fault == "restore":
      if not tail.any():
        calls[1]["states"]["conv_0"][0, 0] += 1
    else:
      output.sequences[0, -1] += 1
    return output, calls

  monkeypatch.setattr(n, "generate_steps", damaged)
  with pytest.raises(ValueError, match=fault):
    n.check_isolation(False)


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("width", [48, 64])
@pytest.mark.parametrize("prior_batch", [1, 2])
@pytest.mark.parametrize("length", [1, 2])
def test_gemma_batch_transition(first, width, prior_batch, length):
  from gemma_numerics import check_batch_transition

  result = check_batch_transition(width, first, prior_batch, length)
  assert len(result["prior_input_ids"]) == prior_batch
  assert all(len(p) == 8 for p in result["prior_input_ids"])
  cold = width == 48 and length == 1
  assert result["fresh"] == ("cold_start" if cold else "ran")
  if cold and prior_batch == 1:
    assert result["reused"] == "cold_start"
    assert "prefix_errors" not in result and "generation_delta" not in result
    return
  assert result["reused"] == "ran"
  stale = length == 1 and prior_batch == 2
  assert result["prefix_mismatches"] == ([0, 1, 2] if stale else [])
  assert len(result["prefix_errors"]) == 3
  if cold:
    assert "generation_delta" not in result
  else:
    delta = result["generation_delta"]
    assert len(delta["errors"]) == 27
    if stale:
      assert len(delta["mismatches"]) == (20 if first else 26)
    else:
      assert max(delta["errors"].values()) == 0


@pytest.mark.parametrize("fault", ["unrelated", "no_tail", "missing"])
def test_gemma_batch_transition_fault(monkeypatch, fault):
  import gemma_numerics as n

  capture = n.generate_steps

  def damaged(*args):
    if fault == "unrelated":
      raise RuntimeError("other failure")
    if fault == "no_tail":
      raise RuntimeError(
        "Sizes of tensors must match except in dimension 2. Expected size 64 but got size 48 for tensor number 1 in the list."
      )
    output, calls = capture(*args)
    output.logits = output.logits[:-1]
    return output, calls

  monkeypatch.setattr(n, "generate_steps", damaged)
  if fault == "missing":
    with pytest.raises(ValueError, match="steps"):
      n.check_batch_transition(64, False, 1, 1)
  else:
    with pytest.raises(RuntimeError, match="other failure|Expected size 64"):
      n.check_batch_transition(48, False, 1, 1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width,denominator,span", [(10, 5, 6), (14, 7, 8)])
@pytest.mark.parametrize("kv,length", [(1, 3), (2, 8), (4, 5)])
def test_gemma_odd_precision(kv, length, width, denominator, span, dtype):
  from gemma_numerics import check_attention_precision

  row = check_attention_precision(kv, length, dtype, head_dim=width)
  assert row["head_dim"] == width
  assert row["rotary_denominator"] == denominator
  assert row["rotary_span"] == span
  expected = [10000 ** (-i / denominator) for i in range(0, denominator, 2)]
  assert row["inv_freq"] == torch.tensor(expected, dtype=dtype).tolist()
  assert len(row["replay"]) == 24 and not any(row["replay"].values())
  assert len(row["drift"]) == 21
  assert not row["drift"]["decode.2.local.key"]["within_fp32_tolerance"]
  assert not row["drift"]["decode.2.prefix.output"]["within_fp32_tolerance"]


@pytest.mark.parametrize("name", ["inv_freq", "original_inv_freq"])
@pytest.mark.parametrize("fault", ["denominator", "missing"])
def test_gemma_odd_precision_grid_fault(monkeypatch, name, fault):
  import gemma_numerics as n

  original = n.attention_inputs

  def changed(*args, **kwargs):
    model, ids, mask, positions = original(*args, **kwargs)
    grid = model.model.layers[0].temporal_block.rotary_emb
    # Four bins in either case. The physical width must not become the denominator.
    value = 10000 ** (-torch.arange(0, 8, 2).float() / 8)
    setattr(grid, name, value if fault == "denominator" else None)
    return model, ids, mask, positions

  monkeypatch.setattr(n, "attention_inputs", changed)
  with pytest.raises(ValueError, match=name):
    n.check_attention_precision(2, 8, torch.float16, head_dim=14)


@pytest.mark.parametrize("role", ["query", "keys"])
def test_gemma_odd_precision_suffix_fault(monkeypatch, role):
  from gemma_numerics import NumericalConflict, check_attention_precision
  from transformers.models.recurrent_gemma import modeling_recurrent_gemma as impl

  rotate = impl.apply_rotary_pos_emb

  def changed(*args, **kwargs):
    q, k = rotate(*args, **kwargs)
    if q.size(2) == 1:
      target = q if role == "query" else k
      target[..., 8] += 1
    return q, k

  monkeypatch.setattr(impl, "apply_rotary_pos_emb", changed)
  with pytest.raises(NumericalConflict, match=f"decode.1.{role}"):
    check_attention_precision(2, 8, torch.bfloat16, head_dim=14)


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_gemma_staggered(first, reverse):
  from gemma_numerics import check_staggered

  row = check_staggered(first, reverse)
  early, late = int(reverse), int(not reverse)
  token, eos = (116, 83) if first else (68, 11)
  assert row["eos_ids"] == [87, eos] and row["min_new_tokens"] == 0
  assert row["continuation"][early] == [87, 0]
  assert row["continuation"][late] == [token, eos]
  assert row["attention_mask"][late] == [0, 0, 0, 1, 1, 1]
  assert list(row["steps"]) == ["prefill", "decode.1"]
  prefill, final = row["steps"].values()
  assert prefill["active"] == [True, True]
  assert not final["active"][early] and final["active"][late]
  assert final["positions"][early] == [6] and final["positions"][late] == [3]
  assert final["score_argmax"][early] != 0
  assert final["score_argmax"][late] == eos
  assert final["live_row_logit_error"] < 1e-5
  for i, step in enumerate((prefill, final)):
    assert step["cache_lengths"]["layers"][0 if first else 2] == 6 + i
    assert step["kv_length"] == 5
    assert len(step["errors"]) == 9 and not step["mismatches"]
    assert step["score_argmax"] == step["raw_argmax"]


@pytest.mark.parametrize(
  "fault,clue",
  [
    ("truncate", "unfinished"),
    ("extra", "finished"),
    ("eos", "token"),
    ("missing", "key_0"),
    ("ended", "conv_1"),
    ("live", "live.logits"),
  ],
)
def test_gemma_staggered_fault(monkeypatch, fault, clue):
  import gemma_numerics as n

  original = n.generate_steps

  def damaged(*args):
    output, calls = original(*args)
    if fault == "truncate":
      calls.pop()
      output.sequences = output.sequences[:, :-1]
      output.scores = output.scores[:-1]
      output.logits = output.logits[:-1]
    elif fault == "extra":
      calls.append(calls[-1])
      output.sequences = torch.cat((output.sequences, output.sequences[:, -1:]), 1)
      output.scores += output.scores[-1:]
      output.logits += output.logits[-1:]
    elif fault == "eos":
      output.sequences[1, -1] = 87
    elif fault == "missing":
      del calls[-1]["states"]["key_0"]
    elif fault == "ended":
      calls[-1]["states"]["conv_1"][0, 0] += 1
    else:
      output.logits[-1][1, 5] -= 1
    return output, calls

  monkeypatch.setattr(n, "generate_steps", damaged)
  with pytest.raises(ValueError, match=clue):
    n.check_staggered(True, False)
