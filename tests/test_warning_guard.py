"""The CI warning check must observe pytest without changing export behavior."""

import subprocess
import sys
from pathlib import Path


def test_warning_guard_checks_every_attribute_and_origin():
  from check_warnings import reviewed

  test = "tests/test_audio.py::test_encodec_and_mimi_encode_decode_exact_folding_parity"
  prefix = "self.m.quantizer.acoustic_residual_vector_quantizer.layers."
  a, b = (f"{prefix}{i}.codebook._embed" for i in (0, 3))

  def assignment(*paths):
    return (
      f"The tensor attributes {', '.join(paths)} were assigned during export. "
      "Such attributes must be registered as buffers using the `register_buffer` API "
      "(https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_buffer)."
    )

  assert reviewed(test, UserWarning, assignment(a, b))
  assert reviewed(test, UserWarning, assignment(b, a))
  assert not reviewed(test, UserWarning, assignment(a, "self.m.other._embed"))
  assert not reviewed(test, RuntimeWarning, assignment(a, b))
  assert not reviewed(test + "_new", UserWarning, assignment(a, b))
  assert not reviewed(test, UserWarning, "unrelated warning")


def test_warning_guard_rejects_additional_copies():
  from warnings import WarningMessage

  from check_warnings import OOBLECK, WarningCheck

  message = FutureWarning(
    "`torch.nn.utils.weight_norm` is deprecated in favor of "
    "`torch.nn.utils.parametrizations.weight_norm`."
  )
  warning = WarningMessage(message, FutureWarning, "weight_norm.py", 145)
  check = WarningCheck()
  check.pytest_warning_recorded(
    WarningMessage(message, FutureWarning, "other.py", 145), "runtest", OOBLECK
  )
  assert check.unexpected
  check = WarningCheck()
  check.pytest_warning_recorded(warning, "runtest", OOBLECK)
  assert not check.unexpected
  check.pytest_warning_recorded(warning, "runtest", OOBLECK)
  assert check.unexpected


def test_warning_guard_exit_status(tmp_path):
  guard = Path(__file__).with_name("check_warnings.py")
  test = tmp_path / "test_probe.py"
  test.write_text(
    'import warnings\ndef test_probe():\n  warnings.warn("unreviewed export state")\n'
    "def test_clean():\n  pass\n"
  )

  def run(name):
    return subprocess.run(
      [sys.executable, str(guard), "-q", f"{test}::{name}"],
      cwd=tmp_path,
      check=False,
      capture_output=True,
      text=True,
    )

  assert run("test_clean").returncode == 0
  result = run("test_probe")
  assert result.returncode == 1
  assert "1 passed" in result.stdout
  assert "unreviewed export state" in result.stdout
  assert "Unexpected warning" in result.stderr


def test_generation_gate_runs_both_suites_offline(tmp_path):
  guard = Path(__file__).with_name("check_warnings.py")
  tests = tmp_path / "tests"
  tests.mkdir()
  (tests / "test_default.py").write_text("def test_default():\n  pass\n")
  optional = tests / "generation_components.py"
  optional.write_text(
    "import os, warnings\ndef test_generation():\n  assert os.environ['HF_HUB_OFFLINE'] == '1'\n"
  )

  def run(*args):
    return subprocess.run(
      [sys.executable, str(guard), "-q", *args],
      cwd=tmp_path,
      check=False,
      capture_output=True,
      text=True,
    )

  assert "1 passed" in run().stdout
  result = run("--with-generation")
  assert result.returncode == 0 and "2 passed" in result.stdout
  optional.write_text(optional.read_text() + "  warnings.warn('new scheduler warning')\n")
  result = run("--with-generation")
  assert result.returncode == 1 and "2 passed" in result.stdout
  assert "new scheduler warning" in result.stdout
  assert "tests/generation_components.py::test_generation" in result.stderr
  optional.rename(tests / "absent.py")
  missing = run("--with-generation")
  assert missing.returncode != 0 and "generation_components.py" in missing.stderr
