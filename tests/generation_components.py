"""Explicit offline replay of pinned component configs, outside the default fixture suite."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from huggingface_hub.constants import HF_HUB_CACHE, HF_HUB_OFFLINE

from llm_dag_tracer import trace_model
from llm_dag_tracer.semantics import check_paths

FLUX = "black-forest-labs/FLUX.1-schnell"
WAN = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
AUDIO = "stabilityai/stable-audio-open-1.0"
XVLA = "lerobot/xvla-base"
LOCK = Path(__file__).parents[1] / "calibration" / "diffusers-lock.json"
PINS = {
  FLUX: json.loads(LOCK.read_bytes())[FLUX],
  WAN: {
    "revision": "0fad780a534b6463e45facd96134c9f345acfa5b",
    "files": {
      "model_index.json": "b8b28e022329acf975e027579a1d2dc3de44dba28f4c909b98a880fbf5b0de7d",
      "transformer/config.json": "0b093fa072e9ff28763febe9b964ee582f566733a6d6709deb9dfba1bde16b81",
    },
  },
  AUDIO: {
    "revision": "f21265c1e2710b3bd2386596943f0007f55f802e",
    "files": {
      "model_index.json": "80b5bfb4f4ed10f56f27846377f000541d341eed6db17041b820606c548be6a9",
      "transformer/config.json": "b5dd7f337bdcb51f68d414d619710d9fe5b9d18a3c1056afcb9ae6e020478414",
    },
  },
  XVLA: {
    "revision": "cdb7964e4fe842935d671bfab5a5ebe00a96648c",
    "files": {
      "config.json": "f0138e2bfcfecf5d356b6cce6814d6078ce40fce0811613ac753dbb1fced593b",
    },
  },
}


@pytest.mark.parametrize("repo", PINS)
def test_pinned_generation_component(repo, tmp_path):
  assert HF_HUB_OFFLINE, "set HF_HUB_OFFLINE=1"
  pin = PINS[repo]
  root = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "snapshots" / pin["revision"]
  files = ["config.json"] if repo == XVLA else ["model_index.json", "transformer/config.json"]
  for name in files:
    raw = (root / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == pin["files"][name], name
    (tmp_path / name).parent.mkdir(exist_ok=True)
    (tmp_path / name).write_bytes(raw)

  sizes = {
    FLUX: {"height": 64, "width": 32},
    WAN: {"height": 64, "width": 64, "num_frames": 5},
    AUDIO: {"num_frames": 32},
    XVLA: {},
  }
  role = "policy" if repo == XVLA else "transformer"
  graph = trace_model(tmp_path, component=role, seq_len=8, enrich=False, **sizes[repo])
  assert graph.model.component == role and graph.layer_folding.folded
  shapes = {t.name: tuple(t.shape) for t in graph.inputs}
  if repo == XVLA:
    from lerobot.policies.xvla.configuration_xvla import XVLAConfig
    from lerobot.policies.xvla.modeling_xvla import XVLAPolicy

    cfg = XVLAConfig.from_pretrained(str(tmp_path), local_files_only=True)
    assert isinstance(cfg, XVLAConfig)
    assert shapes == {
      "input_ids": (1, 8),
      "pixel_values": (1, 3, 3, 224, 224),
      "domain_id": (1,),
      "proprio": (1, 20),
      "action_with_noise": (1, 30, 20),
      "timestep": (1,),
    }
    with torch.device("meta"):
      reference = XVLAPolicy(cfg).eval()
      # With all views and tokens valid, omit the value-dependent mask shortcut on meta.
      vlm = reference.model.vlm
      features = vlm.get_image_features(torch.empty(3, 3, 224, 224))
      assert not isinstance(features, tuple)
      views = features.pooler_output
      assert isinstance(views, torch.Tensor)
      text = vlm.get_input_embeddings()(torch.zeros(1, 8, dtype=torch.long))
      primary = vlm.language_model.encoder(inputs_embeds=torch.cat([views[:1], text], dim=1))[0]
      auxiliary = torch.cat([views[1:2], views[2:3]], dim=1)
      output = reference.model.transformer(
        domain_id=torch.zeros(1, dtype=torch.long),
        action_with_noise=torch.empty(1, 30, 20),
        t=torch.empty(1),
        proprio=torch.empty(1, 20),
        vlm_features=primary,
        aux_visual_inputs=auxiliary,
      )
    join = next(
      n
      for n in graph.nodes
      if n.namespace == "model/transformer"
      and n.op == "aten.cat.default"
      and len(n.inputs) == 3
      and n.attrs.get("arg_1") == "1"
    )
    assert [tuple(t.shape) for t in join.inputs[1:]] == [
      tuple(primary.shape),
      tuple(auxiliary.shape),
    ]
    assert tuple(output.shape) == (1, 30, 20)
    assert check_paths(graph)["action_prediction"] == "match"
  else:
    import diffusers

    index = json.loads((tmp_path / "model_index.json").read_bytes())
    config = json.loads((tmp_path / "transformer/config.json").read_bytes())
    assert index["transformer"] == ["diffusers", config["_class_name"]]
    samples = {FLUX: (1, 8, 64), WAN: (1, 16, 2, 8, 8), AUDIO: (1, 64, 32)}
    expected = {
      "hidden_states": samples[repo],
      "encoder_hidden_states": (1, 8, 768 if repo == AUDIO else 4096),
      "timestep": (1,),
    }
    if repo == FLUX:
      expected.update(pooled_projections=(1, 768), img_ids=(8, 3), txt_ids=(8, 3))
    if repo == AUDIO:
      expected["global_hidden_states"] = (1, 1, 1536)
    assert shapes == expected
    with torch.device("meta"):
      reference = getattr(diffusers, config["_class_name"]).from_config(config).eval()
      output = reference(**{k: torch.empty(s) for k, s in expected.items()}, return_dict=False)[0]
    assert tuple(output.shape) == samples[repo]
    assert check_paths(graph)["diffusion_conditioning"] == "match"

  assert graph.model.resolved_class == type(reference).__name__
  assert all(p.is_meta for p in reference.parameters())
  assert graph.summary.full_param_count == sum(p.numel() for p in reference.parameters())
  assert [t.shape for t in graph.outputs] == [list(output.shape)]


PIXART = "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS"
WAN14 = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
WAN14_REV = "38ec498cb3208fb688890f8cc7e94ede2cbd7f68"
WAN14_DIGEST = "2992fe554957b20824172ebcb91070286fa4a35d94bd9a1c806cee136539719c"
AUDIOLDM = "cvssp/audioldm-s-full-v2"


@pytest.mark.parametrize(
  "repo,revision,index_digest,config_digest",
  [
    (
      PIXART,
      "e102b3591cc82e97071b8b4cb90d834d0c487207",
      "48717b6754c57ffc40baafd747dafaa3ddfbc4b4c6b7932ab7f472c88665cd06",
      "0177a2e8a9480c52ba339d1bcdc89c2ec63f2f846c49f8aae24dd1ae1654f939",
    ),
    (
      WAN14,
      WAN14_REV,
      PINS[WAN]["files"]["model_index.json"],
      WAN14_DIGEST,
    ),
    (
      AUDIOLDM,
      "feeb3d14203495a4b6ac0893cbdedb2159b4819c",
      "66f90a3cc3640a52739671cf91b9b09ba8ac706b0dc0101c015d1ffbe700e0bf",
      "ba61a2d78df750b7f646f38854d253a7d4fb72b0ea04ce177cc6628ee0ac89bc",
    ),
  ],
)
def test_release_conditioning(repo, revision, index_digest, config_digest, tmp_path):
  import diffusers
  from test_semantics import parent, reject_rewire

  assert HF_HUB_OFFLINE
  role = "unet" if repo == AUDIOLDM else "transformer"
  root = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
  for name, digest in (("model_index.json", index_digest), (f"{role}/config.json", config_digest)):
    raw = (root / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    (tmp_path / name).parent.mkdir(exist_ok=True)
    (tmp_path / name).write_bytes(raw)

  def trace():
    return trace_model(
      tmp_path, component=role, seq_len=8, height=64, width=128, num_frames=5, enrich=False
    )

  graph = trace()
  index = tmp_path / "model_index.json"
  pipeline = json.loads(index.read_bytes())
  del pipeline[role]
  index.write_text(json.dumps(pipeline))
  with pytest.raises(ValueError, match=f"Component '{role}' not found"):
    trace()

  cfg = json.loads((root / role / "config.json").read_bytes())
  condition = "class_labels" if repo == AUDIOLDM else "encoder_hidden_states"
  extra = {}
  if repo == AUDIOLDM:
    expected_class = "UNet2DConditionModel"
    shapes = {"sample": [1, 8, 8, 16], "timestep": [1], condition: [1, 512]}
    extra = {"encoder_hidden_states": None}
    channels, count = [1, 8, 8, 16], 185_036_552
  elif repo == PIXART:
    expected_class = "PixArtTransformer2DModel"
    shapes = {"hidden_states": [1, 4, 8, 16], "timestep": [1], condition: [1, 8, 4096]}
    extra = {"added_cond_kwargs": {"resolution": None, "aspect_ratio": None}}
    channels, count = [1, 8, 8, 16], 610_856_096
  else:
    expected_class = "WanTransformer3DModel"
    shapes = {"hidden_states": [1, 16, 2, 8, 16], "timestep": [1], condition: [1, 8, 4096]}
    channels, count = [1, 16, 2, 8, 16], 14_288_491_584
  assert {t.name: t.shape for t in graph.inputs} == shapes
  assert graph.model.resolved_class == expected_class
  with torch.device("meta"):
    model = getattr(diffusers, expected_class).from_config(cfg).eval()
    inputs = {t.name: torch.empty(t.shape, dtype=getattr(torch, t.dtype)) for t in graph.inputs}
    sample = model(**inputs, **extra, return_dict=False)[0]
  assert [t.shape for t in graph.outputs] == [list(sample.shape)] == [channels]
  assert graph.summary.full_param_count == sum(p.numel() for p in model.parameters()) == count
  key = "diffusion_conditioning"
  assert check_paths(graph)[key] == "match"
  port = next(t for t in graph.inputs if t.name == condition)
  port.shape[-1] += 1
  assert check_paths(graph)[key] == "mismatch"
  port.shape[-1] -= 1
  if repo == AUDIOLDM:
    join = next(
      n for n in graph.nodes if n.op == "aten.cat.default" and n.outputs[0].shape == [1, 1024]
    )
    reject_rewire(graph, key, join, 1, parent(graph, join))
  else:
    call = next(n for n in graph.nodes if n.namespace.endswith("/attn2") and "scaled_dot" in n.op)
    reject_rewire(graph, key, call, 2, parent(graph, call, 1))
  assert check_paths(graph)[key] == "match"


def _check_flux_inputs(transformer, clip, t5, inputs):
  # A same-width token or another encoder's output would pass a shape-only check.
  ports = {
    "pooled_projections": (clip.pooler_output, transformer.time_text_embed.text_embedder),
    "encoder_hidden_states": (t5.last_hidden_state, transformer.context_embedder),
  }
  handles = []
  seen = {}
  try:
    for name, (tensor, layer) in ports.items():
      if tensor is None or inputs.get(name) is not tensor:
        raise ValueError(f"missing or substituted {name} producer")
      handles.append(
        layer.register_forward_pre_hook(lambda layer, args: seen.update({layer: args[0]}))
      )
    output = transformer(**inputs, return_dict=False)[0]
    for name, (tensor, layer) in ports.items():
      if seen.get(layer) is not tensor:
        raise ValueError(f"wrong {name} projection source")
    return output.shape
  finally:
    for handle in handles:
      handle.remove()


@pytest.mark.parametrize("height,width", [(64, 32), (64, 64)])
def test_flux_text_producers(height, width):
  from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel
  from diffusers.pipelines.flux.pipeline_flux import FluxPipeline
  from transformers import CLIPTextConfig, CLIPTextModel, T5Config, T5EncoderModel

  assert HF_HUB_OFFLINE
  pin = PINS[FLUX]
  root = Path(HF_HUB_CACHE) / ("models--" + FLUX.replace("/", "--")) / "snapshots" / pin["revision"]

  def read(name):
    data = (root / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == pin["files"][name]
    return json.loads(data)

  index = read("model_index.json")
  assert index["_class_name"] == "FluxPipeline"
  assert index["text_encoder"] == ["transformers", "CLIPTextModel"]
  assert index["text_encoder_2"] == ["transformers", "T5EncoderModel"]
  assert index["transformer"] == ["diffusers", "FluxTransformer2DModel"]
  with torch.no_grad(), torch.device("meta"):
    clip = (
      CLIPTextModel(CLIPTextConfig.from_dict(read("text_encoder/config.json"))).eval().bfloat16()
    )
    t5 = T5EncoderModel(T5Config.from_dict(read("text_encoder_2/config.json"))).eval().bfloat16()
    transformer = FluxTransformer2DModel.from_config(read("transformer/config.json"))
    assert isinstance(transformer, FluxTransformer2DModel)
    transformer.eval().bfloat16()
    ids = torch.zeros(1, 8, dtype=torch.long)
    first = clip(input_ids=ids)
    second = t5(input_ids=ids)
    assert first.pooler_output.shape == first.last_hidden_state[:, 0].shape == (1, 768)
    assert second.last_hidden_state.shape == (1, 8, 4096)
    latents = torch.empty(1, 16, height // 8, width // 8, dtype=torch.bfloat16)
    packed = FluxPipeline._pack_latents(latents, 1, 16, height // 8, width // 8)
    assert packed.shape == (1, height * width // 256, 64)
    data = {
      "hidden_states": packed,
      "timestep": torch.zeros(1, dtype=torch.bfloat16),
      "img_ids": torch.zeros(packed.size(1), 3),
      "txt_ids": torch.zeros(8, 3),
      "pooled_projections": first.pooler_output,
      "encoder_hidden_states": second.last_hidden_state,
    }
    assert _check_flux_inputs(transformer, first, second, data) == packed.shape
    for field, replacement in (
      ("pooled_projections", first.last_hidden_state[:, 0]),
      ("encoder_hidden_states", torch.empty_like(second.last_hidden_state)),
    ):
      with pytest.raises(ValueError, match=field):
        _check_flux_inputs(transformer, first, second, {**data, field: replacement})
      with pytest.raises(ValueError, match=field):
        _check_flux_inputs(transformer, first, second, {**data, field: None})


def test_stable_audio_default_length(tmp_path):
  files = _generation_files(AUDIO)
  cfg = files["transformer/config.json"]
  assert type(cfg["sample_size"]) is float and cfg["sample_size"] == 1024
  for name, data in files.items():
    path = tmp_path / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data))

  # The global token participates in the transformer and output projection,
  # but not in the two residual convolutions or latent input projection.
  length, text, d, c = 1024, 16, 1536, 768
  n = length + 1
  conditions = 2 * text * c**2 + 3 * d**2 + 256 * d + 128
  latent = 2 * length * 64**2 + (length + n) * 64 * d
  # Per block, self QKVO, cross Q/O and SwiGLU cost (4 + 2 + 12) n d².
  block = 18 * n * d**2 + 2 * text * c**2 + 2 * n * (n + text) * d
  expected = 2 * (conditions + latent + 24 * block)
  for fold, frames in ((True, None), (False, None), (True, length)):
    graph = trace_model(
      tmp_path,
      component="transformer",
      fold_layers=fold,
      num_frames=frames,
      seq_len=text,
      enrich=False,
    )
    assert graph.inputs[0].shape == graph.outputs[0].shape == [1, 64, length]
    assert graph.layer_folding.folded is fold
    assert graph.summary.full_param_count == 1_056_939_136
    assert graph.summary.full_flops == expected
    assert check_paths(graph)["diffusion_conditioning"] == "match"
  matrix = json.loads(LOCK.with_name("hf_matrix.json").read_bytes())
  for name in ("gated_stable_audio_open", "ms_stable_audio_open"):
    case = next(c for c in matrix["cases"] if c["id"] == name)
    assert case["baseline"]["transformer:prefill"]["full_flops"] == expected


def _generation_files(repo):
  assert HF_HUB_OFFLINE
  pin = PINS[WAN if repo == WAN14 else repo]
  revision = WAN14_REV if repo == WAN14 else pin["revision"]
  digests = pin["files"].copy()
  if repo in (WAN, WAN14):
    digests["vae/config.json"] = "f0c1cc1d7decb5badc384f54691746a27a9aeff49f7ebca974e583389342d527"
  if repo == WAN14:
    digests["transformer/config.json"] = WAN14_DIGEST
  root = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
  files = {}
  for name, digest in digests.items():
    raw = (root / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest, name
    files[name] = json.loads(raw)
  if repo in (WAN, WAN14):
    # Both immutable revisions have byte-identical scheduler configs.
    raw = (Path(__file__).parent / "fixtures/upstream/wan2.1-unipc.json").read_bytes()
    assert (
      hashlib.sha256(raw).hexdigest()
      == "3fed2abbd9bbc301a74db01947198057ec5049808910dccab320925bf27bea6e"
    )
    files["scheduler/scheduler_config.json"] = json.loads(raw)
  return files


@pytest.mark.parametrize("width", [32, 64])
def test_flux_pipeline(width):
  from llm_dag_tracer.generation import flux_pipeline

  assert flux_pipeline(_generation_files(FLUX), height=64, width=width) == {
    "scheduler": "FlowMatchEulerDiscreteScheduler",
    "synthetic_sigmas": [1.0, 0.375, 0.0],
    "packed": [1, width // 4, 64],
    "decoder_input": [1, 16, 8, width // 8],
    "image": [1, 3, 64, width],
  }


@pytest.mark.parametrize(
  "edit,where",
  [
    ("scheduler", "scheduler"),
    ("vae", "vae"),
    ("scale", "VAE"),
    ("missing_shift", "VAE"),
    ("pooled_projections", "pooled_projections"),
    ("encoder_hidden_states", "encoder_hidden_states"),
    ("timestep", "timestep"),
    ("hidden_states", "sample"),
    ("prediction", "Euler"),
    ("reverse", "Euler"),
    ("previous", "Euler"),
    ("time_port", "timestep"),
    ("patch", "VAE"),
    ("shift", "VAE"),
    ("skip", "decoder"),
    ("pixels", "decoder"),
  ],
)
def test_flux_pipeline_mutations(monkeypatch, edit, where):
  from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
  from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel
  from diffusers.pipelines.flux.pipeline_flux import FluxPipeline
  from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
  )

  from llm_dag_tracer.generation import flux_pipeline

  files = _generation_files(FLUX)
  if edit in ("scheduler", "vae"):
    del files["model_index.json"][edit]
  elif edit == "scale":
    files["vae/config.json"]["scaling_factor"] = 0
  elif edit == "missing_shift":
    del files["vae/config.json"]["shift_factor"]
  elif edit in ("pooled_projections", "encoder_hidden_states", "timestep", "hidden_states"):
    forward = FluxTransformer2DModel.forward
    calls = 0

    def substitute(self, **kwargs):
      nonlocal calls
      calls += 1
      if calls == 2:
        kwargs[edit] = kwargs[edit].clone()
      return forward(self, **kwargs)

    monkeypatch.setattr(FluxTransformer2DModel, "forward", substitute)
  elif edit in ("prediction", "reverse", "previous"):
    step = FlowMatchEulerDiscreteScheduler.step

    def update(self, model_output, timestep, sample, **kwargs):
      if self.step_index == 1 and edit == "prediction":
        model_output = model_output.clone()
      out = step(self, model_output, timestep, sample, **kwargs)
      if self.step_index == 2:
        if edit == "previous":
          return (sample,)
        if edit == "reverse":
          return ((2 * sample - out[0]).to(sample.dtype),)
      return out

    monkeypatch.setattr(FlowMatchEulerDiscreteScheduler, "step", update)
  elif edit == "time_port":
    call = FluxPipeline.__call__

    def stale_time(self, **kwargs):
      original = self.scheduler.step

      def stale(prediction, time, sample, **opts):
        return original(prediction, time.clone(), sample, **opts)

      self.scheduler.step = stale
      return call(self, **kwargs)

    monkeypatch.setattr(FluxPipeline, "__call__", stale_time)
  elif edit == "patch":
    unpack = FluxPipeline._unpack_latents
    monkeypatch.setattr(
      FluxPipeline, "_unpack_latents", staticmethod(lambda x, h, w, s: unpack(x, h, w, s).flip(-1))
    )
  else:
    decode = AutoencoderKL.decode

    def corrupt(self, z, **kwargs):
      if edit == "skip":
        return (z.new_empty(1, 3, 64, 32),)
      if edit == "pixels":
        return (decode(self, z, **kwargs)[0].clone(),)
      return decode(self, z + 1, **kwargs)

    monkeypatch.setattr(AutoencoderKL, "decode", corrupt)

  with pytest.raises(ValueError, match=where):
    flux_pipeline(files, height=64, width=32)


def test_wan_flow_reference():
  import math

  from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

  scheduler = UniPCMultistepScheduler.from_config(
    _generation_files(WAN)["scheduler/scheduler_config.json"]
  )
  assert isinstance(scheduler, UniPCMultistepScheduler)
  scheduler.set_timesteps(3)
  # Solve the order-two correction coefficients directly for a fixed 3-vector.
  s0, s1, s2, _ = scheduler.sigmas.tolist()
  l0, l1, l2 = [math.log((1 - s) / s) for s in (s0, s1, s2)]
  h = l2 - l1
  r = (l0 - l1) / h
  bh = math.expm1(-h)
  first = bh / (-h) - 1
  second = 2 * first / (-h) - 1
  a = (first - second) / (bh * (1 - r))
  b = first / bh - a
  x = torch.tensor([[0.2, 1.0, -1.0]])
  p, q, v = torch.tensor([[[0.5, 0.125, 0]], [[0.75, -0.375, 0.5]], [[1, -0.875, 1]]])
  d0 = x - s0 * p
  y = s1 / s0 * x + (1 - s1 / s0) * d0
  d1 = y - s1 * q
  corrected = y + (1 - s1 / s0) * (d1 - d0) / 2
  slope = (d0 - d1) / r
  base = s2 / s1 * corrected + (1 - s2 / s1) * d1
  z = base + (1 - s2 / s1) * slope / 2
  d2 = z - s2 * v
  last = base + (1 - s2 / s1) * (a * slope + b * (d2 - d1))
  for i, (pred, want, state) in enumerate(((p, y, x), (q, z, corrected), (v, d2, last))):
    x = scheduler.step(pred, scheduler.timesteps[i], x, return_dict=False)[0]
    torch.testing.assert_close(x, want, rtol=0, atol=5e-7)
    torch.testing.assert_close(scheduler.last_sample, state, rtol=0, atol=5e-7)


@pytest.mark.parametrize(
  ("edit", "where"),
  [
    ("missing", "scheduler"),
    ("flow_shift", "scheduler"),
    ("prediction_type", "scheduler"),
    ("solver_order", "scheduler"),
    ("use_flow_sigmas", "scheduler"),
    ("clock", "timestep"),
    ("stale", "sample"),
    ("prediction", "prediction"),
    ("corrector", "corrector"),
    ("downgrade", "predictor"),
    ("lost_history", "predictor"),
    ("lost_correction", "corrector"),
    ("sigma", "sigma"),
    ("history", "history"),
    ("last", "predictor"),
    ("mean", "VAE"),
    ("latent", "VAE"),
  ],
)
def test_wan_schedule_changes(monkeypatch, edit, where):
  from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
  from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler as UniPC

  from llm_dag_tracer.generation import wan_video

  files = _generation_files(WAN)
  key = "scheduler/scheduler_config.json"
  if edit == "missing":
    del files[key]
  elif edit in files[key]:
    files[key][edit] = {
      "flow_shift": 1.0,
      "prediction_type": "epsilon",
      "solver_order": 1,
      "use_flow_sigmas": False,
    }[edit]
  elif edit == "clock":
    original = UniPC.set_timesteps

    def clock(self, *args, **kwargs):
      original(self, *args, **kwargs)
      self.timesteps = self.timesteps.flip(0)

    monkeypatch.setattr(UniPC, "set_timesteps", clock)
  elif edit == "latent":
    decode = AutoencoderKLWan.decode

    def latent(self, z, *args, **kwargs):
      return decode(self, z.flip(1), *args, **kwargs)

    monkeypatch.setattr(AutoencoderKLWan, "decode", latent)
  elif edit == "corrector":
    monkeypatch.setattr(UniPC, "multistep_uni_c_bh_update", lambda self, **kw: kw["this_sample"])
  elif edit in ("downgrade", "lost_history", "lost_correction"):
    method = (
      "multistep_uni_c_bh_update" if edit == "lost_correction" else "multistep_uni_p_bh_update"
    )
    predict = getattr(UniPC, method)

    def substitute(self, **kw):
      old = self.model_outputs[0]
      if kw["order"] == 2:
        if edit == "downgrade":
          kw["order"] = 1
        else:
          self.model_outputs[0] = self.model_outputs[1]
      try:
        return predict(self, **kw)
      finally:
        self.model_outputs[0] = old

    monkeypatch.setattr(UniPC, method, substitute)
  else:
    step = UniPC.step

    def corrupt(self, model_output, timestep, sample, **kw):
      if self.step_index == 1:
        if edit == "stale":
          sample = sample.clone()
        elif edit == "prediction":
          model_output = model_output.clone()
        elif edit == "sigma":
          self.sigmas[1] = 0.75
      result = step(self, model_output, timestep, sample, **kw)
      if self.step_index == 2 and edit == "history":
        self.model_outputs.reverse()
      if self.step_index == 3:
        if edit == "last":
          return (sample,)
        if edit == "mean":
          files["vae/config.json"]["latents_mean"].reverse()
      return result

    monkeypatch.setattr(UniPC, "step", corrupt)
  with pytest.raises(ValueError, match=where):
    wan_video(files, frames=5)


@pytest.mark.parametrize(
  "repo,frames,latent,depth", [(WAN, 4, 2, 30), (WAN, 9, 3, 30), (WAN14, 8, 3, 40)]
)
def test_wan_geometry(repo, frames, latent, depth):
  from llm_dag_tracer.generation import wan_video

  assert wan_video(_generation_files(repo), frames=frames) == {
    "grid": [latent, 4, 6],
    "self_attention_layers": depth,
    "self_attention_calls": 3 * depth,
    "guidance_scale": 1.0,
    "transformer_calls": 3,
    "cross_attention_calls": 3 * depth,
    "timesteps": [999, 857, 600],
    "sigmas": pytest.approx([0.999999, 0.85732651, 0.60071945, 0.0], abs=1e-7),
    "solver_orders": [1, 2, 1],
    "rotary_widths": [44, 42, 42],
    "decoded_chunks": [1] + [4] * (latent - 1),
    "video": [1, 4 * (latent - 1) + 1, 3, 64, 96],
  }


@pytest.mark.parametrize("repo,depth", [(WAN, 30), (WAN14, 40)])
def test_wan_guidance(repo, depth):
  from llm_dag_tracer.generation import wan_video

  result = wan_video(_generation_files(repo), frames=5, guidance_scale=5.0)
  assert result["self_attention_layers"] == depth
  assert result["guidance_scale"] == 5.0
  assert result["transformer_calls"] == 6
  assert result["self_attention_calls"] == result["cross_attention_calls"] == 6 * depth
  assert result["solver_orders"] == [1, 2, 1]
  assert result["decoded_chunks"] == [1, 4]
  assert result["video"] == [1, 5, 3, 64, 96]


@pytest.mark.parametrize("repo,depth", [(WAN, 30), (WAN14, 40)])
def test_wan_guided_history(repo, depth):
  from llm_dag_tracer.generation import wan_video

  result = wan_video(_generation_files(repo), frames=9, guidance_scale=5.0, num_inference_steps=5)
  assert result["solver_orders"] == [1, 2, 2, 2, 1]
  assert result["timesteps"] == [999, 923, 818, 667, 429]
  assert result["sigmas"] == pytest.approx(
    [0.999999, 0.92316568, 0.81842965, 0.66722184, 0.42979452, 0], abs=1e-7
  )
  assert result["self_attention_calls"] == result["cross_attention_calls"] == 10 * depth
  assert result["transformer_calls"] == 10
  assert result["decoded_chunks"] == [1, 4, 4]
  assert result["video"] == [1, 9, 3, 64, 96]


def test_wan_single_frame():
  from llm_dag_tracer.generation import wan_video

  result = wan_video(_generation_files(WAN), frames=1, num_inference_steps=2)
  assert result["solver_orders"] == [1, 1]
  assert result["timesteps"] == [999, 750]
  assert result["decoded_chunks"] == [1]
  assert result["video"] == [1, 1, 3, 64, 96]


@pytest.mark.parametrize("steps", [0, -1, 3.0, True])
def test_wan_invalid_steps(steps):
  from llm_dag_tracer.generation import wan_video

  with pytest.raises(ValueError, match="Wan inference steps"):
    wan_video(_generation_files(WAN), frames=5, num_inference_steps=steps)


@pytest.mark.parametrize(
  "change", ["reverse", "stale", "history", "chunks", "scale", "frames", "missing"]
)
def test_wan_continuity(monkeypatch, change):
  from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
  from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
  from diffusers.video_processor import VideoProcessor

  from llm_dag_tracer.generation import wan_video

  options = {}
  where = "Wan video"
  if change in ("reverse", "stale"):
    forward = WanTransformer3DModel.forward
    predictions = []

    def substitute(self, *args, **kw):
      out = forward(self, *args, **kw)
      predictions.append(out[0])
      if change == "reverse" and len(predictions) == 4:
        return (out[0].flip(2),)
      if change == "stale" and len(predictions) == 9:
        return (predictions[6],)
      return out

    if change == "stale":
      options["num_inference_steps"] = 5
    where = "Wan prediction"
    monkeypatch.setattr(WanTransformer3DModel, "forward", substitute)
  elif change == "history":
    method = UniPCMultistepScheduler.multistep_uni_p_bh_update

    def forgotten(self, **kwargs):
      if self.step_index == 3:
        kwargs["order"] = 1
      return method(self, **kwargs)

    where = "Wan predictor"
    options["num_inference_steps"] = 5
    monkeypatch.setattr(UniPCMultistepScheduler, "multistep_uni_p_bh_update", forgotten)
  elif change == "chunks":
    cat = torch.cat

    def reversed_chunks(parts, *args, **kwargs):
      if args == (2,) and len(parts) == 2 and parts[0].shape == (1, 3, 5, 64, 96):
        parts = parts[::-1]
      return cat(parts, *args, **kwargs)

    monkeypatch.setattr(torch, "cat", reversed_chunks)
  elif change == "scale":
    monkeypatch.setattr(
      VideoProcessor, "denormalize", staticmethod(lambda x: (x * 0.25 + 0.5).clamp(0, 1))
    )
  else:
    postprocess = VideoProcessor.postprocess_video

    def changed(*args, **kw):
      out = postprocess(*args, **kw)
      assert isinstance(out, torch.Tensor)
      return out.flip(1) if change == "frames" else torch.empty_like(out)

    monkeypatch.setattr(VideoProcessor, "postprocess_video", changed)
  with pytest.raises(ValueError, match=where):
    wan_video(_generation_files(WAN), frames=9, guidance_scale=5.0, **options)


@pytest.mark.parametrize(
  "change", ["value", "key", "swap_kv", "repeat", "missing", "scale", "reverse", "stale", "base"]
)
def test_wan_wrong_guidance(monkeypatch, change):
  from diffusers.pipelines.wan.pipeline_wan import WanPipeline

  from llm_dag_tracer.generation import wan_video

  call = WanPipeline.__call__

  def altered(self, **kw):
    predictions = []
    model = self.transformer
    model.register_forward_hook(lambda _, a, out: predictions.append(out[0]))
    if change in ("key", "value"):
      cross = model.blocks[0].attn2
      target = cross.to_k if change == "key" else cross.to_v
      target.register_forward_pre_hook(lambda _, a: (a[0].flip(1),))
    elif change == "swap_kv":
      from diffusers.models.attention_dispatch import dispatch_attention_fn as dispatch
      from diffusers.models.transformers import transformer_wan as wan

      def swapped(q, k, v, **kwargs):
        if q.size(1) != k.size(1):
          k, v = v, k
        return dispatch(q, k, v, **kwargs)

      monkeypatch.setattr(wan, "dispatch_attention_fn", swapped)
    elif change == "repeat":
      kw["negative_prompt_embeds"] = kw["prompt_embeds"]
    elif change == "missing":
      kw["guidance_scale"] = 1.0
    elif change == "scale":
      kw["guidance_scale"] = 4.0
    else:
      step = self.scheduler.step

      def replace(output, *args, **kwargs):
        if len(predictions) == 4:
          c, u = predictions[-2:]
          if change == "reverse":
            output = u + 5.0 * (u - c)
          elif change == "stale":
            output = u + 5.0 * (predictions[0] - u)
          else:
            output = c + 5.0 * (c - u)
        return step(output, *args, **kwargs)

      self.scheduler.step = replace
    return call(self, **kw)

  monkeypatch.setattr(WanPipeline, "__call__", altered)
  with pytest.raises(ValueError, match="Wan (conditioning|guidance|cross-attention)"):
    wan_video(_generation_files(WAN), frames=5, guidance_scale=1.0 if change == "value" else 5.0)


@pytest.mark.parametrize(
  "edit,where",
  [
    ("compression", "compression"),
    ("temporal", "rotary"),
    ("swap_axes", "rotary"),
    ("no_rope", "block 29"),
    ("swap_qk", "block 29"),
    ("before_norm", "block 29"),
    ("noisy_v", "block 29"),
    ("mask", "block 29"),
    ("chunk", "VAE"),
    ("order", "VAE"),
  ],
)
def test_wan_geometry_mutations(monkeypatch, edit, where):
  from diffusers.models.autoencoders.autoencoder_kl_wan import WanDecoder3d
  from diffusers.models.transformers import transformer_wan as wan

  from llm_dag_tracer.generation import wan_video

  files = _generation_files(WAN)
  if edit == "compression":
    files["vae/config.json"]["temperal_downsample"][2] = False
  elif edit == "before_norm":
    projections = wan._get_qkv_projections
    count = 0

    def crossed(attn, hidden_states, context):
      nonlocal count
      q, k, v = projections(attn, hidden_states, context)
      if context is None:
        count += 1
        if count == 30:
          return k, q, v
      return q, k, v

    monkeypatch.setattr(wan, "_get_qkv_projections", crossed)
  elif edit in ("temporal", "swap_axes"):
    forward = wan.WanRotaryPosEmbed.forward

    def rotate(self, hidden_states):
      cos, sin = forward(self, hidden_states)
      if edit == "temporal":
        return cos, sin.roll(24, 1)
      return torch.cat([cos[..., :44], cos[..., 86:], cos[..., 44:86]], -1), sin

    monkeypatch.setattr(wan.WanRotaryPosEmbed, "forward", rotate)
  elif edit in ("chunk", "order"):
    decode = WanDecoder3d.forward

    def replace(self, x, **kwargs):
      result = decode(self, x, **kwargs)
      if kwargs.get("first_chunk"):
        return result
      return result[:, :, :1] if edit == "chunk" else result.flip(2)

    monkeypatch.setattr(WanDecoder3d, "forward", replace)
  elif edit == "no_rope":
    process = wan.WanAttnProcessor.__call__
    count = 0

    def skip(self, attn, h, context, mask, rope, **kwargs):
      nonlocal count
      if context is None:
        count += 1
      return process(self, attn, h, context, mask, None if count == 30 else rope, **kwargs)

    monkeypatch.setattr(wan.WanAttnProcessor, "__call__", skip)
  else:
    from diffusers.models.attention_dispatch import dispatch_attention_fn as dispatch

    count = 0

    def corrupt(q, k, v, **kwargs):
      nonlocal count
      if q.shape[1] == k.shape[1]:
        count += 1
        if count == 30:
          if edit == "swap_qk":
            q, k = k, q
          if edit == "noisy_v":
            v = v.clone()
          if edit == "mask":
            kwargs["is_causal"] = True
      return dispatch(q, k, v, **kwargs)

    monkeypatch.setattr(wan, "dispatch_attention_fn", corrupt)

  with pytest.raises(ValueError, match=where):
    wan_video(files, frames=9)


def _xvla_config(tmp_path):
  from lerobot.policies.xvla.configuration_xvla import XVLAConfig

  (tmp_path / "config.json").write_text(json.dumps(_generation_files(XVLA)["config.json"]))
  config = XVLAConfig.from_pretrained(str(tmp_path), local_files_only=True)
  assert isinstance(config, XVLAConfig)
  return config


@pytest.mark.parametrize("views,steps", [((True, True, True), 10), ((True, False, True), 3)])
def test_xvla_steps(tmp_path, views, steps):
  from llm_dag_tracer.generation import xvla_actions

  cfg = _xvla_config(tmp_path)
  assert cfg.num_denoising_steps == 10
  assert xvla_actions(cfg, views=views, steps=steps) == {
    "valid_views": [i for i, v in enumerate(views) if v],
    "primary_tokens": 58,
    "auxiliary_tokens": 100,
    "times": [i / steps for i in range(steps, 0, -1)],
    "block_calls": 24 * steps,
    "actions": [1, 30, 20],
  }


@pytest.mark.parametrize(
  "edit,where",
  [
    ("missing", "view"),
    ("primary", "view"),
    ("context", "context"),
    ("aux", "auxiliary"),
    ("slot", "view"),
    ("mask", "mask"),
    ("grippers", "gripper"),
    ("skip", "postprocess"),
    ("stale", "step 2"),
    ("time", "step 2"),
    ("action", "step 2"),
    ("proprio", "step 2"),
    ("domain", "step 2"),
    ("head", "step 2"),
    ("skip_block", "block"),
    ("positions", "action segment"),
    ("frequency", "frequency"),
  ],
)
def test_xvla_step_mutations(tmp_path, monkeypatch, edit, where):
  from lerobot.policies.xvla.action_hub import EE6DActionSpace
  from lerobot.policies.xvla.modeling_xvla import XVLAModel
  from lerobot.policies.xvla.soft_transformer import SoftPromptedTransformer

  from llm_dag_tracer.generation import xvla_actions

  cfg = _xvla_config(tmp_path)
  views = (True, False, True)
  if edit == "missing":
    views = (False, False, False)
  elif edit == "primary":
    views = (False, True, True)
  elif edit in ("slot", "mask", "context", "aux"):
    vlm = XVLAModel.forward_vlm

    def wrong(self, ids, pixels, mask):
      if edit == "slot":
        pixels = pixels.flip(1)
      if edit == "mask":
        mask = mask.roll(1, 1)
      out = vlm(self, ids, pixels, mask)
      if edit == "context":
        out["vlm_features"] = out["vlm_features"].clone()
      if edit == "aux":
        out["aux_visual_inputs"] = out["aux_visual_inputs"].roll(50, 1)
      return out

    monkeypatch.setattr(XVLAModel, "forward_vlm", wrong)
  elif edit == "grippers":
    monkeypatch.setattr(EE6DActionSpace, "gripper_idx", (8, 18))
  elif edit == "skip":
    monkeypatch.setattr(EE6DActionSpace, "postprocess", lambda self, x: x)
  elif edit == "frequency":
    from lerobot.policies.xvla import soft_transformer

    embed = soft_transformer.timestep_embedding
    monkeypatch.setattr(
      soft_transformer, "timestep_embedding", lambda t, dim: embed(t, dim, max_period=1000)
    )
  else:
    predict = SoftPromptedTransformer.forward
    history = []

    def bad(self, **kwargs):
      if len(history) == 1:
        if edit == "stale":
          kwargs["action_with_noise"] = history[0]
        if edit == "time":
          kwargs["t"] = torch.ones_like(kwargs["t"])
        if edit in ("domain", "proprio", "action"):
          key = {"domain": "domain_id", "proprio": "proprio", "action": "action_with_noise"}[edit]
          kwargs[key] = kwargs[key].clone()
        if edit == "skip_block":
          self.blocks = self.blocks[:-1]
        if edit == "positions":
          self.norm.register_forward_pre_hook(lambda m, a: (a[0].roll(1, 1),))
      history.append(kwargs["action_with_noise"])
      out = predict(self, **kwargs)
      return out.clone() if edit == "head" and len(history) == 2 else out

    monkeypatch.setattr(SoftPromptedTransformer, "forward", bad)

  with pytest.raises(ValueError, match=where):
    xvla_actions(cfg, views=views, steps=3)
