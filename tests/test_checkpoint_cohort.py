"""Public checkpoint coverage must keep the original identities and denominators."""

import pytest
from generative_cohort import load_pins


@pytest.fixture
def capture():
  pin = load_pins()[0]
  return pin, {
    "identity": {
      "config_origin": "declared",
      "model_id": pin["repo"],
      "raw_config_sha256": pin["sha256"],
      "source_revision": pin["revision"],
    },
    "components": [
      {
        "id": "text",
        "model_type": pin["family"],
        "resolved_class": pin["architecture"],
        "traces": [
          {
            "mode": mode,
            "batch_size": 1,
            "seq_len": seq,
            "cache_len": cache,
            "weights": {"status": status},
          }
          for mode, seq, cache, status in [
            ("prefill", 8, 0, "absent"),
            ("decode", 1, 13, "index_only"),
          ]
        ],
      }
    ],
  }


def test_capture_preserves_each_mode(capture):
  from checkpoint_cohort import check_capture

  pin, doc = capture
  assert check_capture(pin, doc) == {"prefill": "absent", "decode": "index_only"}


@pytest.mark.parametrize(
  "key,value",
  [
    ("model_id", "some/other"),
    ("source_revision", "a" * 40),
    ("raw_config_sha256", "a" * 64),
    ("config_origin", "effective"),
    ("source", "another/repo"),
  ],
)
def test_capture_requires_pinned_identity(capture, key, value):
  from checkpoint_cohort import check_capture

  pin, doc = capture
  doc["identity"][key] = value
  with pytest.raises(ValueError, match="identity"):
    check_capture(pin, doc)


@pytest.mark.parametrize(
  "key,value",
  [("resolved_class", "Other"), ("id", "vision"), ("model_type", "other")],
)
def test_capture_requires_exact_task(capture, key, value):
  from checkpoint_cohort import check_capture

  pin, doc = capture
  doc["components"][0][key] = value
  with pytest.raises(ValueError, match="component"):
    check_capture(pin, doc)


@pytest.mark.parametrize(
  "change", ["duplicate", "missing", "batch_size", "seq_len", "cache_len", "mode"]
)
def test_capture_checks_profiles(capture, change):
  from checkpoint_cohort import check_capture

  pin, doc = capture
  traces = doc["components"][0]["traces"]
  if change == "duplicate":
    traces.append(traces[0])
  elif change == "missing":
    traces.pop()
  else:
    traces[1][change] = 2 if change != "mode" else "prefill"
  with pytest.raises(ValueError, match="profile"):
    check_capture(pin, doc)


@pytest.mark.parametrize("expansion,count", [(False, 15), (True, 54)])
def test_batch_reports_require_exact_filenames(tmp_path, expansion, count):
  from checkpoint_cohort import batch_reports
  from evidence_mutations import unavailable_pins

  for pin in load_pins(expansion=expansion):
    if pin["repo"] not in unavailable_pins(expansion):
      (tmp_path / (pin["repo"].replace("/", "--") + ".json")).touch()
  files = batch_reports(tmp_path, expansion)
  assert len(files) == count
  first = next(iter(files))
  first.unlink()
  with pytest.raises(ValueError, match="missing"):
    batch_reports(tmp_path, expansion)
  (tmp_path / "wrong.json").touch()
  with pytest.raises(ValueError, match="extra"):
    batch_reports(tmp_path, expansion)
  first.touch()
  with pytest.raises(ValueError, match="extra"):
    batch_reports(tmp_path, expansion)
