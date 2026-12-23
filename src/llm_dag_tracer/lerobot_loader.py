"""Zero-weight LeRobot PyTorch robot policy loader and meta-device wrappers."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import tempfile
import types
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn

from llm_dag_tracer.meta_loader import (
  PreparedModel,
  _cast_floating_params_inplace,
  compute_buffer_stats,
  compute_param_stats,
  init_params_on_meta,
  move_buffers_to_meta,
)
from llm_dag_tracer.repo_probe import (
  RepoProbeResult,
  format_missing_lerobot_error,
  read_repo_json,
)
from llm_dag_tracer.schema import (
  LayerFoldingInfo,
  LayerGroupMapping,
  ModelMetadata,
  normalize_dtype,
  tensor_bytes,
  tensor_numel,
)

if TYPE_CHECKING:
  from lerobot.policies.act.modeling_act import ACTPolicy
  from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
  from lerobot.policies.lingbot_va.modeling_lingbot_va import LingBotVAPolicy
  from lerobot.policies.pi0.modeling_pi0 import PI0Policy
  from lerobot.policies.pi05.modeling_pi05 import PI05Policy
  from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
  from lerobot.policies.tdmpc.modeling_tdmpc import TDMPCPolicy
  from lerobot.policies.vqbet.modeling_vqbet import VQBeTPolicy
  from lerobot.policies.xvla.modeling_xvla import XVLAPolicy

SUPPORTED_LEROBOT_POLICIES: frozenset[str] = frozenset(
  {
    "act",
    "diffusion",
    "vqbet",
    "smolvla",
    "pi0",
    "pi05",
    "pi0_fast",
    "tdmpc",
    "xvla",
    "lingbot_va",
  }
)

_UNSUPPORTED_POLICY_REASONS: dict[str, str] = {
  "groot": (
    "GR00T-N1.7 (`groot`) initializes via `GR00TN17.from_pretrained(base_model_path)` with "
    "`trust_remote_code=True` and cannot be instantiated zero-weight offline without executing "
    "remote backbone code."
  ),
  "wall_x": (
    "Wall-X (`wall_x`) requires optional `lerobot[wallx]` dependencies (`peft`, `qwen-vl-utils`) "
    "and `Qwen2_5_VLMoEForAction.from_pretrained(...)`."
  ),
}


def _format_unsupported_policy_error(policy_type: str, source: str | None = None) -> str:
  supported = ", ".join(sorted(SUPPORTED_LEROBOT_POLICIES))
  where = f" in '{source}'" if source else ""
  reason = _UNSUPPORTED_POLICY_REASONS.get(policy_type)
  extra = f" {reason}" if reason else ""
  return (
    f"LeRobot policy type '{policy_type}'{where} is not yet supported for zero-weight tracing."
    f"{extra} Supported types: {supported}."
  )


_DTYPE_MAP: dict[str, torch.dtype] = {
  "float32": torch.float32,
  "float": torch.float32,
  "float16": torch.float16,
  "half": torch.float16,
  "bfloat16": torch.bfloat16,
  "float64": torch.float64,
}


def is_lerobot_available() -> bool:
  """Returns True when the optional `lerobot` package is importable."""
  return importlib.util.find_spec("lerobot") is not None


def _require_lerobot(probe: RepoProbeResult | None = None) -> None:
  if not is_lerobot_available():
    if probe is not None:
      raise ImportError(format_missing_lerobot_error(probe))
    raise ImportError(
      "Tracing LeRobot robot policies requires the optional `lerobot` dependency. "
      "Install it with `uv pip install 'llm-dag-tracer[lerobot]'` "
      "(or `pip install 'llm-dag-tracer[lerobot]'`)."
    )


def _move_all_tensors_to_meta(module: nn.Module) -> None:
  """Moves registered buffers and plain tensor attributes (e.g. SpatialSoftmax.pos_grid) to meta."""
  move_buffers_to_meta(module)
  for sub in module.modules():
    for attr, val in list(sub.__dict__.items()):
      if isinstance(val, torch.Tensor) and val.device.type != "meta":
        setattr(sub, attr, val.to("meta"))


def _count_unique_params(module: nn.Module) -> tuple[int, int]:
  seen: set[int] = set()
  count = 0
  nbytes = 0
  for param in module.parameters():
    pid = id(param)
    if pid in seen:
      continue
    seen.add(pid)
    shape = list(param.shape)
    dtype = normalize_dtype(param.dtype)
    count += tensor_numel(shape)
    nbytes += tensor_bytes(shape, dtype)
  return count, nbytes


def _read_lerobot_config_dict(probe: RepoProbeResult) -> dict[str, Any]:
  data = read_repo_json(probe, "config.json")
  if not isinstance(data, dict):
    raise TypeError(f"LeRobot config.json in '{probe.source}' must be a JSON object.")
  return data


def _parse_lerobot_config(raw: dict[str, Any], policy_type: str) -> Any:
  """Deserializes a LeRobot policy config dict via `PreTrainedConfig.from_pretrained`."""
  from lerobot.configs.policies import PreTrainedConfig

  flags = {
    "pretrained_backbone_weights": None,
    "load_vlm_weights": False,
    "compile_model": False,
    "gradient_checkpointing": False,
  }
  if policy_type == "lingbot_va":
    flags["attn_mode"] = "torch"
  sanitized = dict(raw, type=policy_type, device="cpu")
  sanitized.pop("pretrained_path", None)
  sanitized.pop("pretrained_revision", None)
  sanitized.update({k: v for k, v in flags.items() if k in raw})

  # Ensure the policy module is imported so draccus registers its choice subclass.
  from lerobot.policies.factory import get_policy_class

  get_policy_class(policy_type)

  # Write sanitized JSON to a tiny temp directory so PreTrainedConfig never triggers weight pulls
  # or fails on unavailable CUDA devices.
  with tempfile.TemporaryDirectory(prefix="llm_dag_tracer_lerobot_") as tmpdir:
    cfg_file = Path(tmpdir) / "config.json"
    cfg_file.write_text(json.dumps(sanitized), encoding="utf-8")
    cfg = PreTrainedConfig.from_pretrained(tmpdir)

  # Force zero-weight flags even when the original JSON omitted those keys (dataclass defaults).
  for key, value in flags.items():
    if hasattr(cfg, key):
      setattr(cfg, key, value)
  if hasattr(cfg, "pretrained_path"):
    cfg.pretrained_path = None
  return cfg


class _StubTokenizer:
  """Minimal tokenizer stand-in avoiding multi-MB tokenizer downloads or num2words in SmolVLA."""

  def __getattr__(self, _name: str) -> int:
    return 0

  def convert_tokens_to_ids(self, _token: Any) -> int:
    return 0


@contextlib.contextmanager
def _stub_smolvla_processor() -> Iterator[None]:
  mod = importlib.import_module("lerobot.policies.smolvla.smolvlm_with_expert")
  orig = mod.AutoProcessor.from_pretrained
  stub = types.SimpleNamespace(tokenizer=_StubTokenizer(), image_processor=None)
  mod.AutoProcessor.from_pretrained = staticmethod(lambda *a, **k: stub)
  try:
    yield
  finally:
    mod.AutoProcessor.from_pretrained = orig


class _Pi0FastModelHolder(nn.Module):
  """Holds `PI0FastPytorch` under `.model` so parameter FQNs match `PI0FastPolicy` checkpoints."""

  def __init__(self, model: nn.Module) -> None:
    super().__init__()
    self.model = model


def _extract_feature_groups(
  cfg: Any,
) -> tuple[
  list[tuple[str, tuple[int, ...]]],
  list[tuple[str, tuple[int, ...]]],
  list[tuple[str, tuple[int, ...]]],
  tuple[int, ...],
]:
  """Returns (visual_feats, state_feats, env_feats, action_shape) from policy config."""
  from lerobot.configs.types import FeatureType

  visuals: list[tuple[str, tuple[int, ...]]] = []
  states: list[tuple[str, tuple[int, ...]]] = []
  envs: list[tuple[str, tuple[int, ...]]] = []
  for key, feat in (getattr(cfg, "input_features", None) or {}).items():
    shape = tuple(int(d) for d in feat.shape)
    if feat.type == FeatureType.VISUAL:
      visuals.append((str(key), shape))
    elif feat.type == FeatureType.STATE:
      states.append((str(key), shape))
    elif feat.type == FeatureType.ENV:
      envs.append((str(key), shape))

  action_shape: tuple[int, ...] = (1,)
  for feat in (getattr(cfg, "output_features", None) or {}).values():
    if feat.type == FeatureType.ACTION:
      action_shape = tuple(int(d) for d in feat.shape)
      break
  return visuals, states, envs, action_shape


def _find_vision_encoder_layers_owner(vision_tower: nn.Module) -> nn.Module | None:
  for tower in (getattr(vision_tower, "vision_model", None), vision_tower):
    encoder = getattr(tower, "encoder", None)
    if isinstance(encoder, nn.Module) and isinstance(
      getattr(encoder, "layers", None), nn.ModuleList
    ):
      return encoder
  return None


def _fold_lerobot_policy_inplace(
  policy: nn.Module,
  policy_type: str,
  *,
  fold_layers: bool,
) -> LayerFoldingInfo:
  """Folds repeated Transformer layers in place AFTER exact full param stats are computed."""
  if not fold_layers:
    return LayerFoldingInfo(folded=False, original_num_layers=0, traced_num_layers=0, mappings=[])

  if policy_type == "act":
    model = getattr(policy, "model", None)
    enc = getattr(model, "encoder", None)
    dec = getattr(model, "decoder", None)
    enc_layers = getattr(enc, "layers", None)
    dec_layers = getattr(dec, "layers", None)
    if not isinstance(enc_layers, nn.ModuleList) and not isinstance(dec_layers, nn.ModuleList):
      return LayerFoldingInfo(folded=False, original_num_layers=0, traced_num_layers=0, mappings=[])
    orig_enc = len(enc_layers) if isinstance(enc_layers, nn.ModuleList) else 0
    orig_dec = len(dec_layers) if isinstance(dec_layers, nn.ModuleList) else 0
    if orig_enc <= 1 and orig_dec <= 1:
      return LayerFoldingInfo(
        folded=False,
        original_num_layers=orig_enc + orig_dec,
        traced_num_layers=orig_enc + orig_dec,
        mappings=[],
      )
    mappings: list[LayerGroupMapping] = []
    if enc is not None and isinstance(enc_layers, nn.ModuleList) and orig_enc > 0:
      enc.layers = enc_layers[:1]
      mappings.append(
        LayerGroupMapping(
          traced_layer_idx=0,
          archetype="act_encoder",
          original_layer_indices=list(range(orig_enc)),
          repeat_count=orig_enc,
        )
      )
    if dec is not None and isinstance(dec_layers, nn.ModuleList) and orig_dec > 0:
      dec.layers = dec_layers[:1]
      mappings.append(
        LayerGroupMapping(
          traced_layer_idx=0,
          archetype="act_decoder",
          original_layer_indices=list(range(orig_dec)),
          repeat_count=orig_dec,
        )
      )
    return LayerFoldingInfo(
      folded=True,
      original_num_layers=orig_enc + orig_dec,
      traced_num_layers=len(mappings),
      mappings=mappings,
    )

  if policy_type == "vqbet":
    vqbet = getattr(policy, "vqbet", None)
    policy_head = getattr(vqbet, "policy", None)
    transformer = getattr(policy_head, "transformer", None)
    gpt_blocks = getattr(transformer, "h", None)
    if transformer is not None and isinstance(gpt_blocks, nn.ModuleList) and len(gpt_blocks) > 1:
      orig = len(gpt_blocks)
      transformer.h = gpt_blocks[:1]
      return LayerFoldingInfo(
        folded=True,
        original_num_layers=orig,
        traced_num_layers=1,
        mappings=[
          LayerGroupMapping(
            traced_layer_idx=0,
            archetype="h|gpt_block",
            original_layer_indices=list(range(orig)),
            repeat_count=orig,
          )
        ],
      )
    return LayerFoldingInfo(folded=False, original_num_layers=0, traced_num_layers=0, mappings=[])

  if policy_type == "smolvla":
    vwe = getattr(getattr(policy, "model", None), "vlm_with_expert", None)
    if vwe is None:
      return LayerFoldingInfo(folded=False, original_num_layers=0, traced_num_layers=0, mappings=[])
    mappings = []
    orig_total = 0
    traced_total = 0

    vlm_model = getattr(getattr(vwe, "vlm", None), "model", None)
    vis_mod = getattr(vlm_model, "vision_model", None)
    vis_enc = getattr(vis_mod, "encoder", None)
    vis_layers = getattr(vis_enc, "layers", None)
    if vis_enc is not None and isinstance(vis_layers, nn.ModuleList) and len(vis_layers) > 1:
      nv = len(vis_layers)
      vis_enc.layers = vis_layers[:1]
      orig_total += nv
      traced_total += 1
      mappings.append(
        LayerGroupMapping(
          traced_layer_idx=0,
          archetype="vision_encoder",
          original_layer_indices=list(range(nv)),
          repeat_count=nv,
        )
      )

    lm = getattr(vlm_model, "text_model", None)
    exp = getattr(vwe, "lm_expert", None)
    lm_layers = getattr(lm, "layers", None)
    exp_layers = getattr(exp, "layers", None)
    every_n = int(getattr(vwe, "self_attn_every_n_layers", 1) or 1)
    keep_n = 2 if every_n > 1 else 1
    if (
      lm is not None
      and exp is not None
      and isinstance(lm_layers, nn.ModuleList)
      and isinstance(exp_layers, nn.ModuleList)
      and len(lm_layers) > keep_n
      and len(exp_layers) > keep_n
    ):
      nl = len(lm_layers)
      ne = len(exp_layers)
      lm.layers = lm_layers[:keep_n]
      exp.layers = exp_layers[:keep_n]
      if hasattr(vwe, "num_vlm_layers"):
        vwe.num_vlm_layers = keep_n
      if hasattr(vwe, "num_expert_layers"):
        vwe.num_expert_layers = keep_n
      vlm_cfg = getattr(getattr(vwe, "vlm", None), "config", None)
      if vlm_cfg is not None and hasattr(vlm_cfg, "text_config"):
        vlm_cfg.text_config.num_hidden_layers = keep_n
      if hasattr(exp, "config"):
        exp.config.num_hidden_layers = keep_n
      orig_total += nl + ne
      traced_total += keep_n * 2
      mappings.append(
        LayerGroupMapping(
          traced_layer_idx=0,
          archetype="vlm_text_layers",
          original_layer_indices=list(range(nl)),
          repeat_count=nl,
        )
      )
      mappings.append(
        LayerGroupMapping(
          traced_layer_idx=0,
          archetype="action_expert_layers",
          original_layer_indices=list(range(ne)),
          repeat_count=ne,
        )
      )
    return LayerFoldingInfo(
      folded=bool(mappings),
      original_num_layers=orig_total,
      traced_num_layers=traced_total,
      mappings=mappings,
    )

  if policy_type in ("pi0", "pi05"):
    pwe = getattr(getattr(policy, "model", None), "paligemma_with_expert", None)
    if pwe is None:
      return LayerFoldingInfo(folded=False, original_num_layers=0, traced_num_layers=0, mappings=[])
    pg_model = pwe.paligemma.model
    vis_enc = _find_vision_encoder_layers_owner(pg_model.vision_tower)
    lm = pg_model.language_model
    exp = pwe.gemma_expert.model
    vis_layers = getattr(vis_enc, "layers", None)
    nv = len(vis_layers) if isinstance(vis_layers, nn.ModuleList) else 0
    nl = len(lm.layers) if isinstance(getattr(lm, "layers", None), nn.ModuleList) else 0
    ne = len(exp.layers) if isinstance(getattr(exp, "layers", None), nn.ModuleList) else 0
    if nv <= 1 and nl <= 1 and ne <= 1:
      return LayerFoldingInfo(
        folded=False,
        original_num_layers=nv + nl + ne,
        traced_num_layers=nv + nl + ne,
        mappings=[],
      )
    mappings = []
    if vis_enc is not None and isinstance(vis_layers, nn.ModuleList) and nv > 0:
      vis_enc.layers = vis_layers[:1]
      mappings.append(
        LayerGroupMapping(
          traced_layer_idx=0,
          archetype="vision_encoder",
          original_layer_indices=list(range(nv)),
          repeat_count=nv,
        )
      )
    if nl > 0:
      lm.layers = lm.layers[:1]
      pwe.paligemma.config.text_config.num_hidden_layers = 1
      mappings.append(
        LayerGroupMapping(
          traced_layer_idx=0,
          archetype="vlm_language_model",
          original_layer_indices=list(range(nl)),
          repeat_count=nl,
        )
      )
    if ne > 0:
      exp.layers = exp.layers[:1]
      pwe.gemma_expert.config.num_hidden_layers = 1
      mappings.append(
        LayerGroupMapping(
          traced_layer_idx=0,
          archetype="action_expert",
          original_layer_indices=list(range(ne)),
          repeat_count=ne,
        )
      )
    return LayerFoldingInfo(
      folded=True,
      original_num_layers=nv + nl + ne,
      traced_num_layers=len(mappings),
      mappings=mappings,
    )

  if policy_type == "xvla":
    xvla = cast("XVLAPolicy", policy).model
    mappings = []
    enc = getattr(getattr(xvla.vlm, "language_model", None), "encoder", None)
    nl = len(enc.layers) if enc is not None and hasattr(enc, "layers") else 0
    blocks = getattr(getattr(xvla, "transformer", None), "blocks", None)
    nt = len(blocks) if blocks is not None else 0
    if not fold_layers or (nl <= 1 and nt <= 1):
      return LayerFoldingInfo(
        folded=False,
        original_num_layers=nl + nt,
        traced_num_layers=nl + nt,
        mappings=[],
      )
    if nl > 0 and enc is not None:
      enc.layers = enc.layers[:1]
      mappings.append(
        LayerGroupMapping(
          traced_layer_idx=0,
          archetype="language_model/encoder/layers|vlm_encoder",
          original_layer_indices=list(range(nl)),
          repeat_count=nl,
        )
      )
    if nt > 0 and blocks is not None:
      xvla.transformer.blocks = blocks[:1]
      mappings.append(
        LayerGroupMapping(
          traced_layer_idx=0,
          archetype="transformer/blocks|action_transformer",
          original_layer_indices=list(range(nt)),
          repeat_count=nt,
        )
      )
    return LayerFoldingInfo(
      folded=True,
      original_num_layers=nl + nt,
      traced_num_layers=len(mappings),
      mappings=mappings,
    )

  if policy_type == "lingbot_va":
    transformer = getattr(policy, "transformer", None)
    blocks = getattr(transformer, "blocks", None)
    if transformer is not None and isinstance(blocks, nn.ModuleList) and len(blocks) > 1:
      orig = len(blocks)
      transformer.blocks = blocks[:1]
      return LayerFoldingInfo(
        folded=True,
        original_num_layers=orig,
        traced_num_layers=1,
        mappings=[
          LayerGroupMapping(
            traced_layer_idx=0,
            archetype="blocks|wan_block",
            original_layer_indices=list(range(orig)),
            repeat_count=orig,
          )
        ],
      )
    return LayerFoldingInfo(folded=False, original_num_layers=0, traced_num_layers=0, mappings=[])

  if policy_type == "pi0_fast":
    pwe = getattr(getattr(policy, "model", None), "paligemma_with_expert", None)
    if pwe is None:
      return LayerFoldingInfo(folded=False, original_num_layers=0, traced_num_layers=0, mappings=[])
    pg_model = pwe.paligemma.model
    vis_enc = _find_vision_encoder_layers_owner(pg_model.vision_tower)
    lm = pg_model.language_model
    vis_layers = getattr(vis_enc, "layers", None)
    nv = len(vis_layers) if isinstance(vis_layers, nn.ModuleList) else 0
    nl = len(lm.layers) if isinstance(getattr(lm, "layers", None), nn.ModuleList) else 0
    if nv <= 1 and nl <= 1:
      return LayerFoldingInfo(
        folded=False,
        original_num_layers=nv + nl,
        traced_num_layers=nv + nl,
        mappings=[],
      )
    mappings = []
    if vis_enc is not None and isinstance(vis_layers, nn.ModuleList) and nv > 0:
      vis_enc.layers = vis_layers[:1]
      mappings.append(
        LayerGroupMapping(
          traced_layer_idx=0,
          archetype="vision_tower/layers|vision_encoder",
          original_layer_indices=list(range(nv)),
          repeat_count=nv,
        )
      )
    if nl > 0:
      lm.layers = lm.layers[:1]
      pwe.paligemma.config.text_config.num_hidden_layers = 1
      mappings.append(
        LayerGroupMapping(
          traced_layer_idx=0,
          archetype="language_model/layers|vlm_language_model",
          original_layer_indices=list(range(nl)),
          repeat_count=nl,
        )
      )
    return LayerFoldingInfo(
      folded=True,
      original_num_layers=nv + nl,
      traced_num_layers=len(mappings),
      mappings=mappings,
    )

  return LayerFoldingInfo(folded=False, original_num_layers=0, traced_num_layers=0, mappings=[])


class _ActWrapper(nn.Module):
  """Calls `policy.model(batch)` directly to bypass `@torch.no_grad()` higher-order op wrapping."""

  def __init__(self, policy: nn.Module, keys: list[str], image_keys: list[str]) -> None:
    super().__init__()
    self.m = cast("ACTPolicy", policy)
    self._keys = tuple(keys)
    self._image_keys = tuple(image_keys)

  def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
    batch: dict[str, Any] = dict(zip(self._keys, tensors, strict=True))
    if self._image_keys:
      batch["observation.images"] = [batch[k] for k in self._image_keys]
    actions, _ = self.m.model(batch)
    return actions


class _DiffusionPolicyWrapper(nn.Module):
  """Traces one denoising step of Diffusion Policy (RGB encoder(s) + 1D Conditional U-Net)."""

  def __init__(self, policy: nn.Module, cond_keys: list[str]) -> None:
    super().__init__()
    self.m = cast("DiffusionPolicy", policy)
    self._cond_keys = tuple(cond_keys)

  def forward(
    self, noisy_actions: torch.Tensor, timestep: torch.Tensor, *cond_tensors: torch.Tensor
  ) -> torch.Tensor:
    batch = dict(zip(self._cond_keys, cond_tensors, strict=True))
    global_cond = self.m.diffusion._prepare_global_conditioning(batch)
    return self.m.diffusion.unet(noisy_actions, timestep, global_cond=global_cond)


class _VqBetWrapper(nn.Module):
  def __init__(self, policy: nn.Module, keys: list[str]) -> None:
    super().__init__()
    self.m = cast("VQBeTPolicy", policy)
    self._keys = tuple(keys)

  def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
    batch = dict(zip(self._keys, tensors, strict=True))
    return self.m.vqbet(batch, rollout=True)


class _TdmpcWrapper(nn.Module):
  """Traces the TD-MPC TOLD world model & policy heads (encoder, pi, dynamics, reward, Qs, V)."""

  def __init__(self, policy: nn.Module, keys: list[str]) -> None:
    super().__init__()
    self.m = cast("TDMPCPolicy", policy)
    self._keys = tuple(keys)

  def forward(
    self, *tensors: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    obs = dict(zip(self._keys, tensors, strict=True))
    told = self.m.model
    z = told.encode(obs)
    action = told.pi(z, std=0.0)
    next_z, reward = told.latent_dynamics_and_reward(z, action)
    qs = told.Qs(z, action, return_min=False)
    value = told.V(z)
    return action, next_z, reward, qs, value


class _XvlaWrapper(nn.Module):
  """Traces one static X-VLA denoising step assuming all provided camera views are valid."""

  def __init__(self, policy: nn.Module) -> None:
    super().__init__()
    self.m = cast("XVLAPolicy", policy)

  def forward(
    self,
    input_ids: torch.Tensor,
    pixel_values: torch.Tensor,
    domain_id: torch.Tensor,
    proprio: torch.Tensor,
    action_with_noise: torch.Tensor,
    timestep: torch.Tensor,
  ) -> torch.Tensor:
    xvla = self.m.model
    batch_size, num_views = pixel_values.shape[:2]
    flat_images = pixel_values.flatten(0, 1)
    features = xvla.vlm.get_image_features(flat_images)
    if isinstance(features, tuple) or features.pooler_output is None:
      raise ValueError("X-VLA requires pooled image features")
    valid_feats = features.pooler_output
    tokens_per_view, hidden_dim = valid_feats.shape[1:]
    image_features = valid_feats.view(batch_size, num_views, tokens_per_view, hidden_dim)
    inputs_embeds = xvla.vlm.get_input_embeddings()(input_ids)
    merged_embeds = torch.cat([image_features[:, 0], inputs_embeds], dim=1)
    attention_mask = torch.ones(
      merged_embeds.shape[:2], dtype=torch.long, device=merged_embeds.device
    )
    vlm_features = xvla.vlm.language_model.encoder(
      attention_mask=attention_mask,
      inputs_embeds=merged_embeds,
    )[0]
    aux_visual_inputs = image_features[:, 1:].reshape(batch_size, -1, hidden_dim)
    return xvla.transformer(
      domain_id=domain_id,
      action_with_noise=action_with_noise,
      t=timestep,
      proprio=proprio,
      vlm_features=vlm_features,
      aux_visual_inputs=aux_visual_inputs,
    )


class _LingBotVaWrapper(nn.Module):
  """Traces one video-latent step and one action step of LingBot-VA WanTransformer3DModel."""

  def __init__(self, policy: nn.Module) -> None:
    super().__init__()
    self.m = cast("LingBotVAPolicy", policy)

  def forward(
    self,
    video_latents: torch.Tensor,
    video_timesteps: torch.Tensor,
    video_grid_id: torch.Tensor,
    action_latents: torch.Tensor,
    action_timesteps: torch.Tensor,
    action_grid_id: torch.Tensor,
    text_emb: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    video_pred = self.m.transformer(
      {
        "noisy_latents": video_latents,
        "timesteps": video_timesteps,
        "grid_id": video_grid_id,
        "text_emb": text_emb,
      },
      update_cache=0,
      action_mode=False,
    )
    action_pred = self.m.transformer(
      {
        "noisy_latents": action_latents,
        "timesteps": action_timesteps,
        "grid_id": action_grid_id,
        "text_emb": text_emb,
      },
      update_cache=0,
      action_mode=True,
    )
    return video_pred, action_pred


class _Pi0FastWrapper(nn.Module):
  """Single forward pass of PI0-FAST (SigLIP vision + Gemma 2B FAST action token prediction)."""

  def __init__(self, policy: nn.Module, *, num_cameras: int) -> None:
    super().__init__()
    self.m = cast("_Pi0FastModelHolder", policy)
    self._num_cameras = num_cameras

  def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
    n_cam = self._num_cameras
    images = list(tensors[:n_cam])
    img_masks = list(tensors[n_cam : 2 * n_cam])
    cursor = 2 * n_cam
    lang_tokens = tensors[cursor]
    lang_masks = tensors[cursor + 1]
    fast_action_tokens = tensors[cursor + 2]
    fast_action_masks = tensors[cursor + 3]
    out = self.m.model.forward(
      images,
      img_masks,
      lang_tokens,
      lang_masks,
      fast_action_tokens,
      fast_action_masks,
    )
    return out["loss"]


class _VlaFlowWrapper(nn.Module):
  """Single flow-matching forward pass for SmolVLA, Pi0, and Pi0.5."""

  def __init__(
    self,
    policy: nn.Module,
    *,
    num_cameras: int,
    has_state: bool,
  ) -> None:
    super().__init__()
    self.m = policy
    self._num_cameras = num_cameras
    self._has_state = has_state

  def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
    n_cam = self._num_cameras
    images = list(tensors[:n_cam])
    img_masks = list(tensors[n_cam : 2 * n_cam])
    cursor = 2 * n_cam
    lang_tokens = tensors[cursor]
    lang_masks = tensors[cursor + 1]
    cursor += 2
    if self._has_state:
      state = tensors[cursor]
      cursor += 1
    else:
      state = None
    actions = tensors[cursor]
    noise = tensors[cursor + 1]
    timestep = tensors[cursor + 2]
    if self._has_state:
      return cast("SmolVLAPolicy | PI0Policy", self.m).model.forward(
        images, img_masks, lang_tokens, lang_masks, state, actions, noise=noise, time=timestep
      )
    return cast("PI05Policy", self.m).model.forward(
      images, img_masks, lang_tokens, lang_masks, actions, noise, timestep
    )


def _resolve_camera_hw(
  policy_type: str,
  cfg: Any,
  feat_shape: tuple[int, ...],
  height: int | None,
  width: int | None,
) -> tuple[int, int, int]:
  """Returns (C, H, W) for a camera feature respecting policy resize constraints."""
  c = feat_shape[0] if len(feat_shape) == 3 else 3
  h = feat_shape[1] if len(feat_shape) == 3 else 224
  w = feat_shape[2] if len(feat_shape) == 3 else 224
  if height is not None and width is not None:
    return c, height, width
  if policy_type in ("smolvla", "xvla"):
    resize = getattr(cfg, "resize_imgs_with_padding", None)
    if isinstance(resize, (list, tuple)) and len(resize) == 2:
      return c, int(resize[0]), int(resize[1])
  if policy_type in ("pi0", "pi05", "pi0_fast"):
    res = getattr(cfg, "image_resolution", None)
    if isinstance(res, (list, tuple)) and len(res) == 2:
      return c, int(res[0]), int(res[1])
  return c, h, w


def _build_lerobot_metadata(
  model_id: str,
  policy_type: str,
  policy_cls_name: str,
  cfg: Any,
  resolved_dtype: torch.dtype,
  folding: LayerFoldingInfo,
) -> ModelMetadata:
  attn_heads = getattr(cfg, "num_attention_heads", None)
  attn_head_dim = getattr(cfg, "attention_head_dim", None)
  wan_hidden = (
    int(attn_heads) * int(attn_head_dim)
    if isinstance(attn_heads, int) and isinstance(attn_head_dim, int)
    else None
  )
  hidden_size = (
    getattr(cfg, "dim_model", None)
    or getattr(cfg, "gpt_hidden_dim", None)
    or getattr(cfg, "hidden_size", None)
    or wan_hidden
    or getattr(cfg, "latent_dim", None)
    or (
      cfg.down_dims[-1]
      if isinstance(getattr(cfg, "down_dims", None), (list, tuple)) and cfg.down_dims
      else None
    )
  )
  num_heads = (
    getattr(cfg, "n_heads", None)
    or getattr(cfg, "gpt_n_head", None)
    or getattr(cfg, "num_heads", None)
    or attn_heads
  )
  ffn_dim = (
    getattr(cfg, "dim_feedforward", None)
    or getattr(cfg, "mlp_dim", None)
    or getattr(cfg, "ffn_dim", None)
  )
  head_dim = (
    hidden_size // num_heads
    if isinstance(hidden_size, int) and isinstance(num_heads, int) and num_heads > 0
    else None
  )
  return ModelMetadata(
    model_id=model_id,
    model_type=f"lerobot_{policy_type}",
    architectures=[policy_cls_name],
    component="policy",
    dtype=normalize_dtype(resolved_dtype),
    hidden_size=int(hidden_size) if isinstance(hidden_size, int) else None,
    num_hidden_layers=folding.original_num_layers or None,
    num_attention_heads=int(num_heads) if isinstance(num_heads, int) else None,
    num_key_value_heads=int(num_heads) if isinstance(num_heads, int) else None,
    head_dim=head_dim,
    intermediate_size=int(ffn_dim) if isinstance(ffn_dim, int) else None,
  )


def prepare_lerobot_model(
  probe: RepoProbeResult,
  *,
  batch_size: int = 1,
  seq_len: int = 16,
  fold_layers: bool = True,
  dtype_override: str | None = None,
  height: int | None = None,
  width: int | None = None,
) -> PreparedModel:
  """Loads a LeRobot robot policy config zero-weight on `meta` and builds meta inputs."""
  _require_lerobot(probe)
  raw_cfg = _read_lerobot_config_dict(probe)
  policy_type = probe.lerobot_policy_type or str(raw_cfg.get("type") or "").lower()
  if policy_type not in SUPPORTED_LEROBOT_POLICIES:
    raise ValueError(_format_unsupported_policy_error(policy_type, probe.source))
  model_id = probe.local_dir.name if probe.local_dir is not None else probe.source
  return prepare_lerobot_config_dict(
    raw_cfg,
    policy_type=policy_type,
    model_id=model_id,
    batch_size=batch_size,
    seq_len=seq_len,
    fold_layers=fold_layers,
    dtype_override=dtype_override,
    height=height,
    width=width,
  )


def prepare_lerobot_config_dict(
  raw_cfg: dict[str, Any],
  *,
  policy_type: str | None = None,
  model_id: str | None = None,
  batch_size: int = 1,
  seq_len: int = 16,
  fold_layers: bool = True,
  dtype_override: str | None = None,
  height: int | None = None,
  width: int | None = None,
) -> PreparedModel:
  """Prepares a LeRobot policy config dict zero-weight on `meta` without downloading weights."""
  _require_lerobot()
  pol_type = (policy_type or str(raw_cfg.get("type") or "")).lower()
  if pol_type not in SUPPORTED_LEROBOT_POLICIES:
    raise ValueError(_format_unsupported_policy_error(pol_type))

  from lerobot.policies.factory import get_policy_class

  cfg = _parse_lerobot_config(raw_cfg, pol_type)
  policy_cls = get_policy_class(pol_type)

  raw_dtype = dtype_override or raw_cfg.get("dtype")
  if isinstance(raw_dtype, str) and normalize_dtype(raw_dtype).lower() in _DTYPE_MAP:
    target_dtype = _DTYPE_MAP[normalize_dtype(raw_dtype).lower()]
  else:
    target_dtype = torch.float32

  if pol_type in ("diffusion", "vqbet"):
    with torch.device("meta"):
      policy = policy_cls(cfg).eval()
  elif pol_type == "smolvla":
    with _stub_smolvla_processor(), init_params_on_meta():
      policy = policy_cls(cfg).eval()
  elif pol_type in ("pi0", "pi05"):
    cfg.device = "meta"
    with init_params_on_meta():
      policy = policy_cls(cfg).eval()
  elif pol_type == "pi0_fast":
    from lerobot.policies.pi0_fast.modeling_pi0_fast import PI0FastPytorch

    cfg.device = "meta"
    with init_params_on_meta():
      policy = _Pi0FastModelHolder(PI0FastPytorch(cfg)).eval()
  else:
    with init_params_on_meta():
      policy = policy_cls(cfg).eval()

  if dtype_override is not None:
    _cast_floating_params_inplace(policy, target_dtype)
  else:
    first_float = next(
      (p.dtype for p in policy.parameters() if p.is_floating_point()),
      torch.float32,
    )
    target_dtype = first_float
  _move_all_tensors_to_meta(policy)

  # Measure exact unfolded full_param_count / full_param_bytes / breakdown BEFORE layer slicing.
  unfolded = LayerFoldingInfo(folded=False, original_num_layers=0, traced_num_layers=0, mappings=[])
  _, _, full_count, full_bytes, _, param_breakdown = compute_param_stats(policy, unfolded)
  buffers = compute_buffer_stats(policy, unfolded)
  folding = _fold_lerobot_policy_inplace(policy, pol_type, fold_layers=fold_layers)
  traced_count, traced_bytes = _count_unique_params(policy)

  visuals, states, envs, action_shape = _extract_feature_groups(cfg)
  action_dim = action_shape[-1] if action_shape else 1
  n_obs = max(1, int(getattr(cfg, "n_obs_steps", 1) or 1))
  chunk_size = max(1, int(getattr(cfg, "chunk_size", getattr(cfg, "horizon", 1)) or 1))

  wrapper: nn.Module
  example_inputs: tuple[torch.Tensor, ...]
  input_names: list[str]
  output_names: list[str]

  if pol_type == "act":
    keys: list[str] = []
    tensors: list[torch.Tensor] = []
    for k, shape in visuals:
      c, h, w = _resolve_camera_hw(pol_type, cfg, shape, height, width)
      keys.append(k)
      tensors.append(torch.empty((batch_size, c, h, w), dtype=target_dtype, device="meta"))
    for k, shape in states:
      keys.append(k)
      tensors.append(torch.empty((batch_size, *shape), dtype=target_dtype, device="meta"))
    for k, shape in envs:
      keys.append(k)
      tensors.append(torch.empty((batch_size, *shape), dtype=target_dtype, device="meta"))
    image_keys = [k for k, _ in visuals]
    wrapper = _ActWrapper(policy, keys, image_keys)
    example_inputs = tuple(tensors)
    input_names = keys
    output_names = ["action_chunk"]

  elif pol_type == "diffusion":
    horizon = max(1, int(getattr(cfg, "horizon", chunk_size) or 16))
    noisy_act = torch.empty((batch_size, horizon, action_dim), dtype=target_dtype, device="meta")
    timestep = torch.empty((batch_size,), dtype=torch.long, device="meta")
    cond_keys: list[str] = []
    cond_tensors: list[torch.Tensor] = []
    if visuals:
      _, first_shape = visuals[0]
      c, h, w = _resolve_camera_hw(pol_type, cfg, first_shape, height, width)
      cond_keys.append("observation.images")
      cond_tensors.append(
        torch.empty(
          (batch_size, n_obs, len(visuals), c, h, w),
          dtype=target_dtype,
          device="meta",
        )
      )
    for k, shape in states:
      cond_keys.append(k)
      cond_tensors.append(
        torch.empty((batch_size, n_obs, *shape), dtype=target_dtype, device="meta")
      )
    for k, shape in envs:
      cond_keys.append(k)
      cond_tensors.append(
        torch.empty((batch_size, n_obs, *shape), dtype=target_dtype, device="meta")
      )
    wrapper = _DiffusionPolicyWrapper(policy, cond_keys)
    example_inputs = (noisy_act, timestep, *cond_tensors)
    input_names = ["noisy_actions", "timestep", *cond_keys]
    output_names = ["noise_pred"]

  elif pol_type == "vqbet":
    keys = []
    tensors = []
    if visuals:
      _, first_shape = visuals[0]
      c, h, w = _resolve_camera_hw(pol_type, cfg, first_shape, height, width)
      keys.append("observation.images")
      tensors.append(
        torch.empty(
          (batch_size, n_obs, len(visuals), c, h, w),
          dtype=target_dtype,
          device="meta",
        )
      )
    for k, shape in states:
      keys.append(k)
      tensors.append(torch.empty((batch_size, n_obs, *shape), dtype=target_dtype, device="meta"))
    wrapper = _VqBetWrapper(policy, keys)
    example_inputs = tuple(tensors)
    input_names = keys
    output_names = ["predicted_action"]

  elif pol_type == "tdmpc":
    keys = []
    tensors = []
    if visuals:
      cam_key, cam_shape = visuals[0]
      c, h, w = _resolve_camera_hw(pol_type, cfg, cam_shape, height, width)
      keys.append(cam_key)
      tensors.append(torch.empty((batch_size, c, h, w), dtype=target_dtype, device="meta"))
    for k, shape in envs:
      keys.append(k)
      tensors.append(torch.empty((batch_size, *shape), dtype=target_dtype, device="meta"))
    for k, shape in states:
      keys.append(k)
      tensors.append(torch.empty((batch_size, *shape), dtype=target_dtype, device="meta"))
    wrapper = _TdmpcWrapper(policy, keys)
    example_inputs = tuple(tensors)
    input_names = keys
    output_names = ["action", "next_latent", "reward", "q_values", "value"]

  elif pol_type == "xvla":
    cam_list = visuals or [("observation.images.camera0", (3, 224, 224))]
    _, first_shape = cam_list[0]
    c, h, w = _resolve_camera_hw(pol_type, cfg, first_shape, height, width)
    num_views = max(1, int(getattr(cfg, "num_image_views", len(cam_list)) or len(cam_list)))
    dim_action = int(getattr(policy.model, "dim_action", action_dim) or action_dim)
    dim_proprio = (
      int(getattr(cfg, "max_state_dim", 20) or 20) if bool(getattr(cfg, "use_proprio", True)) else 0
    )
    input_ids = torch.empty((batch_size, seq_len), dtype=torch.long, device="meta")
    pixel_values = torch.empty((batch_size, num_views, c, h, w), dtype=target_dtype, device="meta")
    domain_id = torch.empty((batch_size,), dtype=torch.long, device="meta")
    proprio = torch.empty((batch_size, dim_proprio), dtype=target_dtype, device="meta")
    action_with_noise = torch.empty(
      (batch_size, chunk_size, dim_action), dtype=target_dtype, device="meta"
    )
    timestep = torch.empty((batch_size,), dtype=target_dtype, device="meta")
    wrapper = _XvlaWrapper(policy)
    example_inputs = (input_ids, pixel_values, domain_id, proprio, action_with_noise, timestep)
    input_names = [
      "input_ids",
      "pixel_values",
      "domain_id",
      "proprio",
      "action_with_noise",
      "timestep",
    ]
    output_names = ["predicted_action"]

  elif pol_type == "lingbot_va":
    patch_size = tuple(int(p) for p in getattr(cfg, "patch_size", (1, 2, 2)))
    patch_f, patch_h, patch_w = patch_size[0], patch_size[1], patch_size[2]
    in_channels = int(getattr(cfg, "in_channels", 48) or 48)
    lva_action_dim = int(getattr(cfg, "action_dim", 30) or 30)
    text_dim = int(getattr(cfg, "text_dim", 4096) or 4096)
    num_frames = max(patch_f, int(getattr(cfg, "frame_chunk_size", 4) or 4))
    if num_frames % patch_f != 0:
      num_frames = ((num_frames + patch_f - 1) // patch_f) * patch_f
    act_per_frame = max(1, int(getattr(cfg, "action_per_frame", 4) or 4))
    raw_h = int(height or getattr(cfg, "height", 128) or 128)
    raw_w = int(width or getattr(cfg, "width", 128) or 128)
    lat_h = max(patch_h, (raw_h // 16 // patch_h) * patch_h)
    lat_w = max(patch_w, (raw_w // 16 // patch_w) * patch_w)
    num_video_tokens = (num_frames // patch_f) * (lat_h // patch_h) * (lat_w // patch_w)
    num_action_tokens = num_frames * act_per_frame

    video_latents = torch.empty(
      (batch_size, in_channels, num_frames, lat_h, lat_w),
      dtype=target_dtype,
      device="meta",
    )
    video_timesteps = torch.empty((batch_size, num_frames), dtype=torch.float32, device="meta")
    video_grid_id = torch.empty((batch_size, 3, num_video_tokens), dtype=torch.long, device="meta")
    action_latents = torch.empty(
      (batch_size, lva_action_dim, num_frames, act_per_frame, 1),
      dtype=target_dtype,
      device="meta",
    )
    action_timesteps = torch.empty((batch_size, num_frames), dtype=torch.float32, device="meta")
    action_grid_id = torch.empty(
      (batch_size, 3, num_action_tokens), dtype=torch.long, device="meta"
    )
    text_emb = torch.empty((batch_size, seq_len, text_dim), dtype=target_dtype, device="meta")
    wrapper = _LingBotVaWrapper(policy)
    example_inputs = (
      video_latents,
      video_timesteps,
      video_grid_id,
      action_latents,
      action_timesteps,
      action_grid_id,
      text_emb,
    )
    input_names = [
      "video_latents",
      "video_timesteps",
      "video_grid_id",
      "action_latents",
      "action_timesteps",
      "action_grid_id",
      "text_emb",
    ]
    output_names = ["video_velocity", "action_velocity"]

  elif pol_type == "pi0_fast":
    cam_list = visuals or [("observation.images.base_0_rgb", (3, 224, 224))]
    img_dtype = torch.float32 if dtype_override is None else target_dtype
    fast_len = max(2, min(seq_len, int(getattr(cfg, "max_action_tokens", 256) or 256)))
    img_tensors = []
    img_names = []
    mask_tensors = []
    mask_names = []
    for k, shape in cam_list:
      c, h, w = _resolve_camera_hw(pol_type, cfg, shape, height, width)
      img_tensors.append(torch.empty((batch_size, c, h, w), dtype=img_dtype, device="meta"))
      img_names.append(k)
      mask_tensors.append(torch.empty((batch_size,), dtype=torch.bool, device="meta"))
      mask_names.append(f"{k}_mask")
    lang_tokens = torch.empty((batch_size, seq_len), dtype=torch.long, device="meta")
    lang_masks = torch.empty((batch_size, seq_len), dtype=torch.bool, device="meta")
    fast_action_tokens = torch.empty((batch_size, fast_len), dtype=torch.long, device="meta")
    fast_action_masks = torch.empty((batch_size, fast_len), dtype=torch.bool, device="meta")
    wrapper = _Pi0FastWrapper(policy, num_cameras=len(cam_list))
    example_inputs = (
      *img_tensors,
      *mask_tensors,
      lang_tokens,
      lang_masks,
      fast_action_tokens,
      fast_action_masks,
    )
    input_names = [
      *img_names,
      *mask_names,
      "lang_tokens",
      "lang_masks",
      "fast_action_tokens",
      "fast_action_masks",
    ]
    output_names = ["fast_ce_loss"]

  else:
    # SmolVLA, Pi0, and Pi0.5 share multi-camera + language + action-chunk flow matching.
    cam_list = visuals or [("observation.images.camera0", (3, 224, 224))]
    max_state = int(getattr(cfg, "max_state_dim", 32) or 32)
    max_action = int(getattr(cfg, "max_action_dim", 32) or 32)
    has_state = pol_type in ("smolvla", "pi0")
    # Note: PI0/PI05 project state/action in float32 internally when dtype is float32.
    act_dtype = (
      torch.float32 if pol_type in ("pi0", "pi05") and dtype_override is None else target_dtype
    )
    img_tensors: list[torch.Tensor] = []
    img_names: list[str] = []
    mask_tensors: list[torch.Tensor] = []
    mask_names: list[str] = []
    for k, shape in cam_list:
      c, h, w = _resolve_camera_hw(pol_type, cfg, shape, height, width)
      img_tensors.append(torch.empty((batch_size, c, h, w), dtype=act_dtype, device="meta"))
      img_names.append(k)
      mask_tensors.append(torch.empty((batch_size,), dtype=torch.bool, device="meta"))
      mask_names.append(f"{k}_mask")
    lang_tokens = torch.empty((batch_size, seq_len), dtype=torch.long, device="meta")
    lang_masks = torch.empty((batch_size, seq_len), dtype=torch.bool, device="meta")
    tail_tensors: list[torch.Tensor] = [lang_tokens, lang_masks]
    tail_names: list[str] = ["lang_tokens", "lang_masks"]
    if has_state:
      tail_tensors.append(torch.empty((batch_size, max_state), dtype=act_dtype, device="meta"))
      tail_names.append("observation.state")
    tail_tensors.extend(
      [
        torch.empty((batch_size, chunk_size, max_action), dtype=act_dtype, device="meta"),
        torch.empty((batch_size, chunk_size, max_action), dtype=act_dtype, device="meta"),
        torch.empty((batch_size,), dtype=act_dtype, device="meta"),
      ]
    )
    tail_names.extend(["actions", "noise", "timestep"])
    wrapper = _VlaFlowWrapper(
      policy,
      num_cameras=len(cam_list),
      has_state=has_state,
    )
    example_inputs = (*img_tensors, *mask_tensors, *tail_tensors)
    input_names = [*img_names, *mask_names, *tail_names]
    output_names = ["flow_matching_loss"]

  metadata = _build_lerobot_metadata(
    model_id=model_id or f"lerobot_{pol_type}",
    policy_type=pol_type,
    policy_cls_name=policy_cls.__name__,
    cfg=cfg,
    resolved_dtype=target_dtype,
    folding=folding,
  )
  # PI0-FAST bypasses the policy constructor to avoid loading its tokenizer.
  resolved = policy.model if isinstance(policy, _Pi0FastModelHolder) else policy
  metadata.resolved_class = type(resolved).__name__
  return PreparedModel(
    wrapper=wrapper,
    example_inputs=example_inputs,
    input_names=input_names,
    output_names=output_names,
    metadata=metadata,
    folding=folding,
    traced_param_count=traced_count,
    traced_param_bytes=traced_bytes,
    full_param_count=full_count,
    full_param_bytes=full_bytes,
    estimated_quantized_param_bytes=None,
    warnings=[],
    root_config=None,
    param_breakdown=param_breakdown,
    buffers=buffers,
  )
