"""Run pytest and reject unreviewed warnings without changing warning filters."""

import os
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

ENCODER = r"self\.m\.encoder\.layers\.13\.lstm\._flat_weights\[\d+\]"
DECODER = r"self\.m\.decoder\.layers\.1\.lstm\._flat_weights\[\d+\]"
MIMI = r"self\.m\.quantizer\.(acoustic|semantic)_residual_vector_quantizer\.layers\.\d+\.codebook\._embed"
OOBLECK = "tests/test_diffusers.py::test_audio_diffusion_stable_audio_oobleck_and_audioldm_unet"
# Maximum observed assignments per test and the permitted tensor paths.
ATTRIBUTES: dict[str, tuple[int, tuple[str, ...]]] = {
  "tests/test_audio.py::test_encodec_static_export_and_legacy_weight_norm_audit": (1, (ENCODER,)),
  "tests/test_audio.py::test_mimi_codec_and_musicgen_audio_encoder_resolution": (
    2,
    (ENCODER, MIMI),
  ),
  "tests/test_audio.py::test_encodec_and_mimi_encode_decode_exact_folding_parity": (
    4,
    (ENCODER, DECODER, MIMI),
  ),
  "tests/test_audio.py::test_musicgen_all_subcomponents_and_t5_exact_folding": (
    2,
    (ENCODER, DECODER),
  ),
  "tests/test_calibration_offline.py::test_flops_exact_parity_with_flop_counter_mode": (
    1,
    (DECODER,),
  ),
  "tests/test_calibration_offline.py::test_all_estimate_op_flops_branches_against_flop_counter_mode": (
    5,
    (r"self\.lstm\._flat_weights\[\d+\]",),
  ),
  OOBLECK: (
    2,
    (r"self\.m\.(encoder|decoder)\.(block\.\d+\.(res_unit[123]\.)?)?conv(_t)?[12]\.weight",),
  ),
  "tests/test_meta_loader.py::test_folding_readonly_properties_and_heterogeneous_configs": (
    1,
    (r"self\.m\.model\.layers\.\d+\.temporal_block\.rg_lru\.recurrent_states",),
  ),
}


def reviewed(nodeid: str, category: type[Warning], message: str) -> bool:
  if category is FutureWarning and nodeid == OOBLECK:
    return message == (
      "`torch.nn.utils.weight_norm` is deprecated in favor of "
      "`torch.nn.utils.parametrizations.weight_norm`."
    )
  _, patterns = ATTRIBUTES.get(nodeid, (0, ()))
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
    self.counts = Counter()

  def pytest_addoption(self, parser):
    parser.addoption(
      "--with-generation", action="store_true", help="include pinned offline generator tests"
    )

  def pytest_configure(self, config):
    if config.getoption("--with-generation"):
      os.environ["HF_HUB_OFFLINE"] = "1"
      # Passing both a directory and a file under it can drop the explicit file.
      config.addinivalue_line("python_files", "generation_components.py")

  def pytest_collection_finish(self, session):
    if session.config.getoption("--with-generation") and not any(
      item.path.name == "generation_components.py" for item in session.items
    ):
      raise pytest.UsageError("--with-generation collected no tests from generation_components.py")

  def pytest_warning_recorded(self, warning_message, when, nodeid):
    category = warning_message.category
    origin = Path(warning_message.filename).name
    expected = "weight_norm.py" if category is FutureWarning else "contextlib.py"
    if (
      when != "runtest"
      or origin != expected
      or not reviewed(nodeid, category, str(warning_message.message))
    ):
      self.unexpected.add(f"{nodeid or when} ({category.__name__} in {origin})")
      return
    limit = 1 if category is FutureWarning else ATTRIBUTES[nodeid][0]
    self.counts[nodeid, category] += 1
    if self.counts[nodeid, category] > limit:
      self.unexpected.add(f"{nodeid} ({category.__name__} exceeded {limit})")


if __name__ == "__main__":
  check = WarningCheck()
  status = pytest.main(sys.argv[1:], plugins=[check])
  for (test, category), count in sorted(
    check.counts.items(), key=lambda item: (item[0][0], item[0][1].__name__)
  ):
    cause = (
      "legacy torch.nn.utils.weight_norm"
      if category is FutureWarning
      else "torch.export tensor assignment"
    )
    print(f"{test} — {cause} × {count}")
  for origin in sorted(check.unexpected):
    print(f"Unexpected warning in {origin}", file=sys.stderr)
  sys.exit(status or int(bool(check.unexpected)))
