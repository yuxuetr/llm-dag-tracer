"""Public checkpoint coverage must keep the original identities and denominators."""

import pytest
from generative_cohort import load_pins


@pytest.fixture
def capture():
  pin = load_pins()[0]
  return pin, {
    "identity": {
      "config_origin": "declared",
      "config_sha256": "f" * 64,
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


@pytest.mark.parametrize(
  "change",
  [
    "version",
    "compute",
    "dtype",
    "layer",
    "origin",
    "absent",
    "digest",
    "model_id",
    "config_sha256",
    "raw_config_sha256",
  ],
)
def test_archive_must_match_capture_and_storage(capture, change):
  from copy import deepcopy

  from checkpoint_cohort import compare_replay

  _, doc = capture
  doc["provenance"] = {"transformers_version": "5.26.0"}
  item = doc["components"][0]
  item["layers"] = [{"index": 0, "type": "full_attention"}]
  for t in item["traces"]:
    t.update(dtype="float32", compute={"coverage": "partial"}, weights={"status": "absent"})
  archived = deepcopy(doc)
  del archived["identity"]["source_revision"]
  weights = {"status": "complete", "all_shards_parsed": True, "header_sha256": "b" * 64}
  other = archived["components"][0]
  for t in other["traces"]:
    t["weights"] = weights.copy()
  original = deepcopy(doc)
  compare_replay(doc, archived)
  assert doc == original and all(t["weights"] == weights for t in other["traces"])
  trace = other["traces"][1]
  if change == "version":
    archived["provenance"]["transformers_version"] = "5.28.0.dev0"
  elif change == "compute":
    trace["compute"]["coverage"] = "complete"
  elif change == "dtype":
    trace["dtype"] = "float16"
  elif change == "layer":
    other["layers"][0]["type"] = "linear_attention"
  elif change == "origin":
    archived["identity"]["source_revision"] = doc["identity"]["source_revision"]
  elif change == "absent":
    trace["weights"] = {"status": "absent"}
  elif change in archived["identity"]:
    archived["identity"][change] = "d" * 64
  else:
    trace["weights"]["header_sha256"] = "c" * 64
  with pytest.raises(ValueError):
    compare_replay(doc, archived)
