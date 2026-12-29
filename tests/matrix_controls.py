"""Independent local checks for releases without an accepted native task."""

import hashlib
import math
import os
import shutil
import subprocess
import sys
from collections import Counter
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


SUITES = {
  "recurrent": (59, "synthetic_cpu"),
  "attention": (50, "synthetic_cpu"),
  "multimodal": (4, "synthetic_cpu_from_packed_pixels"),
  "diffusion": (32, "synthetic_cpu_diffusion_transformers"),
}


def numerical_group(suite: str, variant: str, report: dict, size: int) -> dict:
  rows = report["profiles"]
  if (
    variant not in ("native", "patched")
    or report["scope"] != SUITES[suite][1]
    or len(rows) != size
    or not size
    or Counter(r["status"] for r in rows) != report["counts"]
  ):
    raise ValueError(f"invalid numerical scope or population for {suite}")
  for row in rows:
    errors = row.get("max_absolute_errors") or {}
    if (
      row["status"] not in ("verified", "conflict", "unknown")
      or row["status"] == "verified"
      and not errors
      or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in errors.values())
    ):
      raise ValueError(f"invalid numerical observations for {suite}")
    for check in [*row.get("row_controls", []), row.get("explicit_position_control")]:
      if check is not None and check["status"] != "verified":
        raise ValueError("failed independent numerical control")
  return {
    **report,
    "suite": suite,
    "variant": variant,
    "tensor_comparison": {
      "floating_dtype": "per_profile" if suite == "recurrent" else "torch.float32",
      "comparison": "per_profile" if suite in ("recurrent", "attention") else "fp32_vs_fp64",
      "absolute": 2e-6,
      "relative": 2e-5,
      "reference": "recurrent_numerics.compare",
    },
  }


def run_suites(variant: str, source: Path):
  from transformers import __version__

  env = dict(
    os.environ,
    HF_HUB_OFFLINE="1",
    PYTHONDONTWRITEBYTECODE="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    PYTHONPATH=os.pathsep.join([str(source), os.environ.get("PYTHONPATH", "")]),
  )
  for suite, (size, _) in SUITES.items():
    path = Path(__file__).with_name(suite + "_numerics.py")
    run = subprocess.run([sys.executable, path], check=False, env=env, stdout=subprocess.PIPE)
    if run.returncode not in (0, 1):
      run.check_returncode()
    report = read_json_unique(run.stdout)
    if report["transformers"] != __version__ or run.returncode != int(
      report["counts"].get("verified", 0) != size
    ):
      raise ValueError(f"wrong {suite} environment or exit status")
    for name in ("rwkv", "qwen2_5_vl"):
      key = f"modeling_{name}_sha256"
      if key in report:
        file = source / "transformers" / "models" / name / f"modeling_{name}.py"
        if report[key] != hashlib.sha256(file.read_bytes()).hexdigest():
          raise ValueError(f"unexpected {name} implementation")
    yield numerical_group(suite, variant, report, size)


def numerical_controls(patched: bool) -> dict:
  import torch
  import transformers
  from attention_numerics import causal_precision

  original = Path(transformers.__file__).resolve().parent
  groups = list(run_suites("native", original.parent))
  if patched:
    with TemporaryDirectory() as tmp:
      root = Path(tmp)
      target = root / "src"
      shutil.copytree(
        original, target / "transformers", ignore=shutil.ignore_patterns("__pycache__")
      )
      patches = ["rwkv-batch"]
      if transformers.__version__ == "5.26.0":
        patches.append("qwen2-5-vl-positions")
      for name in patches:
        file = Path(__file__).resolve().parents[1] / "calibration" / (name + ".patch")
        subprocess.run(
          ["patch", "-f", "-p1"],
          cwd=root,
          input=file.read_bytes(),
          stdout=subprocess.DEVNULL,
          check=True,
        )
      groups.extend(run_suites("patched", target))
  direct = []
  for implicit in (False, True):
    measured = causal_precision("bamba", 717, torch.float32, implicit=implicit)
    actual = measured["positions"][1:]
    expected = [[[i]] * (1 if implicit else 2) for i in (4, 5)]
    direct.append(
      {
        "scope": "synthetic_cpu",
        "family": "bamba",
        "seed": 717,
        "implicit": implicit,
        "dtype": "float32",
        "expected_positions": expected,
        "observed_positions": actual,
        "status": "verified" if expected == actual else "conflict",
        "key_error": measured["errors"]["decode.1.key_1"],
      }
    )
  return {"suites": groups, "direct_cached_calls": direct}
