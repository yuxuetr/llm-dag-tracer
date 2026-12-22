"""Run pytest and reject unreviewed warnings without changing warning filters."""

import re
import sys

import pytest

ENCODER = r"self\.m\.encoder\.layers\.13\.lstm\._flat_weights\[\d+\]"
DECODER = r"self\.m\.decoder\.layers\.1\.lstm\._flat_weights\[\d+\]"
MIMI = r"self\.m\.quantizer\.(acoustic|semantic)_residual_vector_quantizer\.layers\.\d+\.codebook\._embed"
OOBLECK = "tests/test_diffusers.py::test_audio_diffusion_stable_audio_oobleck_and_audioldm_unet"
ATTRIBUTES = {
  "tests/test_audio.py::test_encodec_static_export_and_legacy_weight_norm_audit": (ENCODER,),
  "tests/test_audio.py::test_mimi_codec_and_musicgen_audio_encoder_resolution": (ENCODER, MIMI),
  "tests/test_audio.py::test_encodec_and_mimi_encode_decode_exact_folding_parity": (
    ENCODER,
    DECODER,
    MIMI,
  ),
  "tests/test_audio.py::test_musicgen_all_subcomponents_and_t5_exact_folding": (ENCODER, DECODER),
  "tests/test_calibration_offline.py::test_flops_exact_parity_with_flop_counter_mode": (DECODER,),
  "tests/test_calibration_offline.py::test_all_estimate_op_flops_branches_against_flop_counter_mode": (
    r"self\.lstm\._flat_weights\[\d+\]",
  ),
  OOBLECK: (r"self\.m\.(encoder|decoder)\.(block\.\d+\.(res_unit[123]\.)?)?conv(_t)?[12]\.weight",),
  "tests/test_meta_loader.py::test_folding_readonly_properties_and_heterogeneous_configs": (
    r"self\.m\.model\.layers\.\d+\.temporal_block\.rg_lru\.recurrent_states",
  ),
}


def reviewed(nodeid: str, category: type[Warning], message: str) -> bool:
  if category is FutureWarning and nodeid == OOBLECK:
    return message == (
      "`torch.nn.utils.weight_norm` is deprecated in favor of "
      "`torch.nn.utils.parametrizations.weight_norm`."
    )
  patterns = ATTRIBUTES.get(nodeid)
  if category is not UserWarning or not patterns:
    return False
  match = re.fullmatch(
    r"The tensor attributes (.+) were assigned during export\. "
    r"Such attributes must be registered as buffers using the `register_buffer` API "
    r"\(https://pytorch\.org/docs/stable/generated/torch\.nn\.Module\.html#torch\.nn\.Module\.register_buffer\)\.",
    message,
  )
  return bool(match) and all(
    any(re.fullmatch(pattern, name) for pattern in patterns) for name in match[1].split(", ")
  )


class WarningCheck:
  def __init__(self):
    self.unexpected = set()

  def pytest_warning_recorded(self, warning_message, when, nodeid):
    category = warning_message.category
    if when != "runtest" or not reviewed(nodeid, category, str(warning_message.message)):
      self.unexpected.add(f"{nodeid or when} ({category.__name__})")


if __name__ == "__main__":
  check = WarningCheck()
  status = pytest.main(sys.argv[1:], plugins=[check])
  for origin in sorted(check.unexpected):
    print(f"Unexpected warning in {origin}", file=sys.stderr)
  sys.exit(status or int(bool(check.unexpected)))
