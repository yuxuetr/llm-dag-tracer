"""Independent local checks for releases without an accepted native task."""

import hashlib
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from llm_dag_tracer.schema import read_json_unique
from llm_dag_tracer.verify import _pinned_inventory


def observation(
  group: str, field: str, scope: dict, expected, actual, unit: str, source: str, locator: str
):
  numeric = (
    unit in ("base", "epsilon") and type(expected) in (int, float) and type(actual) in (int, float)
  )
  status = (
    "unknown"
    if actual is None
    else "verified"
    if (numeric or type(expected) is type(actual)) and expected == actual
    else "mismatch"
  )
  return {
    "component": "text",
    "group": group,
    "field": field,
    "profile": scope,
    "unit": unit,
    "status": status,
    "comparisons": [
      {
        "expected": expected,
        "observed": actual,
        "source": source,
        "pointer": locator,
        "status": "match" if status == "verified" else status,
        "reason": "missing_observation"
        if actual is None
        else "exact"
        if status == "verified"
        else "different_value",
      }
    ],
  }


EXAMPLES = {
  "deepseek-ai/DeepSeek-V4.1-Flash": "deepseek_v41",
  "deepseek-ai/DeepSeek-OCR": "deepseek_ocr/deepseek-ocr",
  "baidu/Unlimited-SVG": "deepseek_ocr/unlimited-svg",
  "apple/OpenELM-270M": "openelm",
  "NX-AI/xLSTM-7b": "xlstm",
}


def bind_control(case: dict, result: dict) -> None:
  repo = case["repo"]
  identity = result.get("config", result)
  digest = identity.get("raw_sha256", identity.get("sha256"))
  scope = "local_replay"
  if repo == "deepseek-ai/DeepSeek-V4.1-Flash":
    digest = identity["sources"]["config.json"]["sha256"]
    scope = "local_components"
  elif repo == "NX-AI/xLSTM-7b":
    scope = "native_control"
  if (
    identity.get("repo") != repo
    or identity.get("revision") != case["revision"]
    or digest != case["sha256"]
    or result.get("scope") != scope
    or (
      repo in ("baidu/Unlimited-SVG", "deepseek-ai/DeepSeek-OCR", "NX-AI/xLSTM-7b")
      and result.get("task_class") != case["architecture"]
    )
    or result.get("parent_verified")
    or result.get("requested_backend_verified")
  ):
    raise ValueError(f"invalid control scope for {repo}")


def unavailable(component: str, field: str, backend: str, reason: str) -> dict:
  return {
    "group": "control",
    "component": component,
    "field": field,
    "unit": "execution",
    "profile": {"backend": backend},
    "comparisons": [],
    "status": "unsupported",
    "reason": reason,
  }


def example_cells(case: dict, folder: Path):
  summary = read_json_unique((folder / "summary.json").read_bytes())
  bind_control(case, summary)
  case["control_digests"] = {
    p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.json"))
  }
  scope = {"backend": summary["scope"]}
  if summary["scope"] == "local_components":
    config = summary["config"]
    for field, data in config["fields"].items():
      claims = data["claims"]
      if len(claims) == 2:
        (a, x), (b, y) = claims.items()
        yield observation("control", field, scope, x, y, "config", a, b) | {"component": "model"}
    yield unavailable("model", "parent_execution", "publisher", "missing_root_mapping")
    for name in summary["unsupported_kernels"]:
      yield unavailable("model", name, "publisher", "unverified_kernel")
    for name, check in summary["component_checks"].items():
      if not check["passed"] or check["identity"] != "captured" or check["local_issues"]:
        raise ValueError(f"invalid component replay for {name}")
      for r in check["rows"]:
        if r["status"] == "match" and r["source"]:
          yield observation(
            "control",
            r["field"],
            scope,
            r["expected"],
            r["observed"],
            r["unit"],
            r["source"],
            r["pointer"],
          ) | {"component": name}
    return
  evidence = read_json_unique((folder / "model.evidence.json").read_bytes())
  (item,) = evidence["components"]
  (decode,) = [t for t in item["traces"] if t["mode"] == "decode"]
  cache = decode["cache"]
  inv = summary.get("inventory", summary)
  if inv["issues"] or not inv["matched"]:
    raise ValueError("unverified storage control")

  def measured(key, expected, actual, unit, where):
    return observation("control", key, scope, expected, actual, unit, "pinned_release", where) | {
      "component": item["id"]
    }

  yield measured(
    "unique",
    inv["unique_params"],
    item["parameters"]["unique"],
    "parameters",
    "/components/0/parameters/unique",
  )
  if "layers" in summary:
    layers = summary["layers"]
    case["control_layers"] = layers
    yield measured(
      "qkv_rows",
      [(r["query_heads"] + 2 * r["kv_heads"]) * 64 for r in layers],
      [r["qkv_rows"] for r in layers],
      "channels",
      "/layers",
    )
    yield measured(
      "layer_cache_bytes",
      [2 * r["kv_heads"] * 64 * 4 for r in layers],
      summary["kv_bytes_per_layer_per_token"],
      "bytes",
      "/kv_bytes_per_layer_per_token",
    )
    yield measured(
      "total_bytes_per_token",
      sum(summary["kv_bytes_per_layer_per_token"]),
      cache["total_bytes_per_token"],
      "bytes",
      "/cache",
    )
  elif summary["scope"] == "native_control":
    case["kernel_control"] = {
      k: summary[k]
      for k in ("requested_kernels", "native_kernels", "requested_runtime", "native_padded_batch")
    }
    scope = dict(scope, backend="transformers_native", device="meta")
    for field in ("fixed_state_bytes", "total_bytes_per_token"):
      yield measured(
        field,
        summary["fixed_state_bytes"] if field == "fixed_state_bytes" else 0,
        cache[field],
        "bytes",
        "/cache",
      )
    for key, name in summary["requested_kernels"].items():
      yield unavailable("text", key, name, "requested_kernel_not_executed")
  else:
    if (
      summary["resolved_class"] != "ParentReplay"
      or not summary["graph_checks"]
      or set(summary["graph_checks"].values()) != {"match"}
    ):
      raise ValueError("incomplete visual replay")
    case["visual_control"] = {
      k: summary[k]
      for k in ("groups", "graph_checks", "parameter_activity", "image_size", "task_class")
    }
    yield unavailable("model", "parent_execution", "publisher", "local_replay_only")
    side = summary["image_size"] // 64
    yield measured(
      "image_positions",
      side * (side + 1) + 1,
      summary["image_positions"],
      "tokens",
      "/image_positions",
    )
    yield measured(
      "continuation", summary["prefill_tokens"], decode["cache_len"], "tokens", "/cache_len"
    )
    yield measured(
      "total_bytes_per_token",
      12 * 2 * 10 * 128 * 2,
      cache["total_bytes_per_token"],
      "bytes",
      "/cache",
    )


def release_controls(cases: list[dict], binary: Path) -> None:
  from test_phimoe import PHI, phi_generation_control, phi_pair

  if not __debug__:
    raise ValueError("control checks require enabled assertions")
  public = {c["repo"]: c for c in cases if c["cohort"] == "public"}
  with TemporaryDirectory() as tmp:
    root = Path(tmp)
    for repo, name in EXAMPLES.items():
      example = name.split("/")[0]
      if not (root / example).exists():
        script = Path(__file__).resolve().parents[1] / "examples" / f"verify_{example}.py"
        subprocess.run(
          [sys.executable, script, root / example, "--tracer", binary],
          check=True,
          stdout=subprocess.DEVNULL,
        )
      case = public[repo]
      case["cells"].extend(example_cells(case, root / name))
    case = public[PHI]
    model, index, lock = phi_pair(root)
    if (lock["model_id"], lock["revision"], lock["raw_sha256"]) != (
      PHI,
      case["revision"],
      case["sha256"],
    ):
      raise ValueError("foreign Phi release")
    inv = _pinned_inventory(index, lock, "text")
    if inv["issues"]:
      raise ValueError("invalid Phi inventory")
    scope = {"backend": "builtin_meta"}
    case["cells"].append(
      observation(
        "control",
        "task_class",
        scope,
        case["architecture"],
        type(model).__name__,
        "class",
        "config",
        "/architectures/0",
      )
    )
    case["cells"].append(
      observation(
        "control",
        "unique",
        scope,
        inv["unique_params"],
        sum(p.numel() for p in model.parameters()),
        "parameters",
        "checkpoint_header",
        inv["header_sha256"],
      )
    )
    steps = phi_generation_control(model, (index.parent / "config.json").read_bytes())
    case["generation_control"] = steps
    for i, step in enumerate(steps):
      profile = dict(scope, step=i, length=step["length"], cache=step["cache"])
      for field, expected, unit in (
        ("emitted_grid", step["selected_buffer"], "grid"),
        ("logits_dtype", "float32", "dtype"),
        ("sparsemixer_slots", model.config.num_hidden_layers * step["tokens"] * 2, "slots"),
      ):
        case["cells"].append(
          observation(
            "control",
            field,
            profile,
            expected,
            step[field],
            unit,
            "publisher",
            f"/generation_control/{i}/{field}",
          )
        )
