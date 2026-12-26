//! Portable, offline evidence projected from one compatible GraphIR set.
use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;
use serde_json::{Value, json};

use crate::atlas::{check_graph_set, public_identifier};
use crate::{GraphIr, TracerError};

mod validate;
pub use validate::{read_json, validate_evidence};

/// The wire contract, also available without Python or filesystem access.
pub const SCHEMA: &str = include_str!("../schema/model-evidence-v1.json");

fn invalid(reason: &str) -> TracerError {
  TracerError::IntegrityViolation(reason.to_owned())
}

fn token(value: &str) -> bool {
  public_identifier(value) && !value.contains('/')
}

fn repository(value: &str) -> bool {
  value
    .split_once('/')
    .is_some_and(|(owner, name)| token(owner) && token(name))
}

fn known(kind: &str, locator: &str) -> Value {
  json!({"state":"known","sources":[{"kind":kind,"locator":locator}]})
}

fn unknown(reason: &str) -> Value {
  json!({"state":"unknown","reason":reason})
}

type Group<'a> = [(&'a GraphIr, &'a Value)];

fn config_source(ir: &GraphIr, key: &str) -> Value {
  let tag = ir
    .model
    .config_sources
    .get(key)
    .map(String::as_str)
    .unwrap_or_default();
  let (kind, locator) = match tag {
    "config" => ("effective_config", key),
    "default" => ("framework_default", key),
    "fallback" | "override" | "derived" | "inferred" => (tag, key),
    _ => match tag.strip_prefix("declared:").filter(|k| token(k)) {
      Some(k) => ("config", k),
      None => ("graph", key),
    },
  };
  json!({"kind":kind,"locator":locator,"component":ir.model.component,"mode":ir.trace.mode})
}

// Resolve only observations in the same component and field scope. Preserve both
// observations on disagreement, regardless of which mode sorted first.
fn field(group: &Group<'_>, key: &str, pointer: &str, evidence: &mut Value) -> Value {
  let mut values = Vec::new();
  let mut sources = Vec::new();
  for (ir, raw) in group {
    let v = &raw["model"][key];
    if v.is_null() || v.as_str().is_some_and(|s| !token(s)) {
      continue;
    }
    if key == "rope_scaling" {
      let settings = rope_settings(v);
      if settings.is_null() {
        continue;
      }
      values.push(settings);
    } else {
      values.push(v.clone());
    }
    sources.push(config_source(ir, key));
  }
  let Some(first) = values.first() else {
    evidence[pointer] = unknown("unavailable_metadata");
    return Value::Null;
  };
  if values.iter().any(|v| v != first) {
    for (source, v) in sources.iter_mut().zip(values) {
      source["value"] = v;
    }
    evidence[pointer] =
      json!({"state":"conflict","sources":sources,"reason":"different_observations"});
    return Value::Null;
  }
  if key == "resolved_class" {
    sources.push(json!({"kind":"framework_model","locator":"model.resolved_class"}));
  }
  evidence[pointer] = json!({"state":"known","sources":sources});
  first.clone()
}

// Vendor RoPE dictionaries may also contain arbitrary private metadata.
fn rope_settings(raw: &Value) -> Value {
  let mut out = Value::Null;
  if let Some(map) = raw.as_object() {
    for (k, v) in map {
      match k.as_str() {
        "mrope_interleaved" if v.is_boolean() => out[k] = v.clone(),
        "rope_type" | "type" if v.as_str().is_some_and(token) => out[k] = v.clone(),
        "full_attention" | "sliding_attention" | "global" | "local" if v.is_object() => {
          let child = rope_settings(v);
          if !child.is_null() {
            out[k] = child;
          }
        }
        "rope_theta"
        | "factor"
        | "partial_rotary_factor"
        | "original_max_position_embeddings"
        | "low_freq_factor"
        | "high_freq_factor"
        | "beta_fast"
        | "beta_slow"
        | "attention_factor"
        | "mscale"
        | "mscale_all_dim"
        | "short_mscale"
        | "long_mscale"
          if v.is_number() =>
        {
          out[k] = v.clone()
        }
        "long_factor" | "short_factor" | "mrope_section"
          if v.as_array().is_some_and(|a| a.iter().all(Value::is_number)) =>
        {
          out[k] = v.clone()
        }
        _ => (),
      }
    }
  }
  out
}

fn tensors(specs: &[crate::TensorSpec]) -> Result<Value, TracerError> {
  let mut items = Vec::new();
  for (i, spec) in specs.iter().enumerate() {
    if spec.shape.iter().any(|&d| d < -1) || !token(&spec.dtype) {
      return Err(invalid("invalid tensor metadata"));
    }
    let name = if token(&spec.name) {
      spec.name.clone()
    } else {
      format!("tensor_{i}")
    };
    items.push(json!({"name":name,"shape":spec.shape,"dtype":spec.dtype}));
  }
  Ok(Value::Array(items))
}

fn logical_layers(ir: &GraphIr) -> Result<Vec<Value>, TracerError> {
  let f = &ir.layer_folding;
  let types = &ir.model.layer_types;
  if ir.model.component == "policy" {
    return Ok(vec![]);
  }
  let mut ordered = BTreeMap::new();
  for m in &f.mappings {
    let (stack, kind) = m.stack_and_kind();
    if !stack.is_empty() && !stack.split('/').all(token) {
      return Err(invalid("invalid layer stack"));
    }
    for &i in &m.original_layer_indices {
      let kind = types
        .get(i)
        .filter(|_| stack.is_empty())
        .map_or(kind, String::as_str);
      let mut layer = json!({"stack":if stack.is_empty(){"layers"}else{stack},"index":i,
        "type":token(kind).then_some(kind)});
      if f.folded {
        layer["representative"] = json!(m.traced_layer_idx);
      }
      ordered.insert((stack, i), layer);
    }
  }
  if ordered.is_empty() {
    // An untrusted scalar alone must not trigger an unbounded expansion.
    if f.original_num_layers > 100_000 {
      return Err(invalid("excessive unmapped layer count"));
    }
    for i in 0..f.original_num_layers {
      ordered.insert(
        ("", i),
        json!({"stack":"layers","index":i,"type":types.get(i).filter(|v|token(v))}),
      );
    }
  }
  if !types.is_empty() && ordered.len() != types.len() {
    return Err(invalid("layer_types length disagrees with stack"));
  }
  Ok(ordered.into_values().collect())
}

fn measurements(raw: &Value, keys: &[&str], path: &str, evidence: &mut Value) -> Value {
  let mut out = json!({});
  for &key in keys {
    let v = &raw[key];
    if v.is_null() || v.as_array().is_some_and(Vec::is_empty) {
      out[key] = Value::Null;
      evidence[format!("{path}/{key}")] = unknown("missing_measurement");
    } else {
      out[key] = v.clone();
    }
  }
  out
}

// Read only known Transformers layouts. A fused gate/up must agree with the
// reverse projection on every sparse representative, including hybrid stacks.
fn expert_geometry((ir, raw): (&GraphIr, &Value)) -> Option<[Option<i64>; 3]> {
  let family = ir.model.model_type.as_str();
  let (block, router, shared) = match family {
    "nemotron_h" => return nemotron_h_geometry(ir, raw),
    "deepseek_v2" | "deepseek_v3" | "deepseek_v32" | "dots1" => {
      ("mlp", "gate.weight", Some("shared_experts"))
    }
    "qwen2_moe" | "qwen3_next" | "qwen4_moe_text" => ("mlp", "gate.weight", Some("shared_expert")),
    "mixtral" | "qwen3_moe" | "olmoe" => ("mlp", "gate.weight", None),
    "phimoe" => ("mlp", "router.weight", None),
    "lfm2_moe" => ("feed_forward", "gate.weight", None),
    "granitemoe" | "granitemoehybrid" => ("block_sparse_moe", "router.weight", None),
    _ => return None,
  };
  let hidden = i64::try_from(ir.model.hidden_size.filter(|&h| h > 0)?).ok()?;
  // Granite Micro keeps the fused shared MLP in every block. A missing
  // expert count still needs both zero inventory checks below.
  let experts = match ir.model.num_experts {
    Some(n) if n > 0 => i64::try_from(n).ok()?,
    None if family == "granitemoehybrid" && ir.model.num_experts_per_tok.is_none() => 0,
    _ => return None,
  };
  let mut weights = BTreeMap::new();
  for w in ir
    .weights
    .iter()
    .filter(|w| w.kind == crate::WeightKind::Param)
  {
    if (experts == 0 && w.fqn.contains(".block_sparse_moe."))
      || weights.insert(w.fqn.as_str(), w.shape.as_slice()).is_some()
    {
      return None;
    }
  }
  let mut found = None;
  let mut depth = 0_i64;
  let gated = shared == Some("shared_expert");
  let suffix = if experts == 0 {
    "|dense"
  } else if family == "deepseek_v32" {
    "|sparse"
  } else {
    "|moe"
  };
  for layer in &ir.layer_folding.mappings {
    if !layer.archetype.ends_with(suffix) {
      continue;
    }
    depth = depth.checked_add(i64::try_from(layer.repeat_count).ok()?)?;
    let prefix = format!("model.layers.{}", layer.traced_layer_idx);
    let shape = |key: &str| {
      weights
        .get(format!("{prefix}.{block}.{key}").as_str())
        .copied()
    };
    let width = if experts == 0 {
      0
    } else {
      let &[n, h, width] = shape("experts.down_proj")? else {
        return None;
      };
      if n != experts
        || h != hidden
        || width <= 0
        || shape(router)? != [n, h]
        || shape("experts.gate_up_proj")? != [n, width.checked_mul(2)?, h]
      {
        return None;
      }
      width
    };
    let (size, count) = if family == "granitemoehybrid" {
      let shared = |key: &str| {
        weights
          .get(format!("{prefix}.shared_mlp.{key}.weight").as_str())
          .copied()
      };
      let &[h, size] = shared("output_linear")? else {
        return None;
      };
      if h != hidden || size <= 0 || shared("input_linear")? != [size.checked_mul(2)?, h] {
        return None;
      }
      (size, 1)
    } else if let Some(name) = shared {
      let &[h, size] = shape(&format!("{name}.down_proj.weight"))? else {
        return None;
      };
      if h != hidden
        || size <= 0
        || shape(&format!("{name}.gate_proj.weight"))? != [size, h]
        || shape(&format!("{name}.up_proj.weight"))? != [size, h]
      {
        return None;
      }
      // Only DeepSeek and Dots concatenate equal-width shared experts.
      let count = if gated {
        if shape("shared_expert_gate.weight")? != [1, h] {
          return None;
        }
        1
      } else if size % width == 0 {
        size / width
      } else {
        return None;
      };
      (size, count)
    } else {
      (0, 0)
    };
    let current = [width, size, count];
    if found.replace(current).is_some_and(|old| old != current) {
      return None;
    }
  }
  // A missing bucket in an older graph must not imply a measured zero.
  // Check all expanded layers, including the scalar gate on Qwen's shared path.
  let [width, size, count] = found?;
  let rows = depth.checked_mul(hidden)?;
  let routed = rows
    .checked_mul(3)?
    .checked_mul(experts)?
    .checked_mul(width)?;
  let shared = rows.checked_mul(size.checked_mul(3)?.checked_add(i64::from(gated))?)?;
  let counts = &raw["summary"]["param_breakdown"];
  if matches!(family, "qwen4_moe_text" | "granitemoehybrid")
    && (depth != i64::try_from(ir.model.num_hidden_layers?).ok()?
      || depth != i64::try_from(ir.layer_folding.original_num_layers).ok()?
      || counts["router"].as_i64()? != rows.checked_mul(experts)?)
  {
    return None;
  }
  if counts["moe_routed"].as_i64()? != routed || counts["moe_shared"].as_i64()? != shared {
    return None;
  }
  Some([(experts > 0).then_some(width), Some(size), Some(count)])
}

// Nemotron-H runs one ungated mixer per block. Latent maps surround the routed
// bank and run once per token, so they count toward dense FFN parameters.
fn nemotron_h_geometry(ir: &GraphIr, raw: &Value) -> Option<[Option<i64>; 3]> {
  let h = i64::try_from(ir.model.hidden_size?).ok()?;
  let n = i64::try_from(ir.model.num_experts?).ok()?;
  let top = i64::try_from(ir.model.num_experts_per_tok?).ok()?;
  let kinds = &ir.model.layer_types;
  if h <= 0
    || !(1..=n).contains(&top)
    || kinds.len() != ir.model.num_hidden_layers?
    || kinds.len() != ir.layer_folding.original_num_layers
  {
    return None;
  }
  let mut blocks = BTreeMap::<usize, BTreeMap<&str, &[i64]>>::new();
  for w in ir
    .weights
    .iter()
    .filter(|w| w.kind == crate::WeightKind::Param)
  {
    if let Some((i, name)) = w
      .fqn
      .strip_prefix("model.layers.")
      .and_then(|s| s.split_once(".mixer."))
      && blocks
        .entry(i.parse().ok()?)
        .or_default()
        .insert(name, &w.shape)
        .is_some()
    {
      return None;
    }
  }
  let mut layout = None;
  let mut bias = None;
  let mut totals = [0_i64; 4];
  for layer in &ir.layer_folding.mappings {
    let (kind, suffix) = layer.archetype.split_once('|')?;
    if layer
      .original_layer_indices
      .iter()
      .any(|&i| kinds.get(i).map(String::as_str) != Some(kind))
      || suffix != if kind == "moe" { "moe" } else { "dense" }
    {
      return None;
    }
    let mut weights = blocks.remove(&layer.traced_layer_idx)?;
    if matches!(kind, "full_attention" | "linear_attention") {
      if weights.keys().any(|k| {
        k.starts_with("experts.") || k.starts_with("shared_experts.") || k.starts_with("gate.")
      }) {
        return None;
      }
      continue;
    }
    let biased = weights.keys().any(|k| k.ends_with(".bias"));
    if bias.replace(biased).is_some_and(|old| old != biased) {
      return None;
    }
    let pair = |weights: &mut BTreeMap<&str, &[i64]>, up: &str, down: &str, size: i64| {
      if size <= 0
        || weights.remove(format!("{up}.weight").as_str())? != [size, h]
        || weights.remove(format!("{down}.weight").as_str())? != [h, size]
        || (biased
          && (weights.remove(format!("{up}.bias").as_str())? != [size]
            || weights.remove(format!("{down}.bias").as_str())? != [h]))
      {
        return None;
      }
      let extra = if biased { h.checked_add(size)? } else { 0 };
      h.checked_mul(size)?.checked_mul(2)?.checked_add(extra)
    };
    let elements = match kind {
      "mlp" => {
        let size = i64::try_from(ir.model.intermediate_size?).ok()?;
        [pair(&mut weights, "up_proj", "down_proj", size)?, 0, 0, 0]
      }
      "moe" => {
        let &[count, inner, width] = weights.remove("experts.down_proj")? else {
          return None;
        };
        let &[_, size] = *weights.get("shared_experts.down_proj.weight")? else {
          return None;
        };
        let latent = weights.contains_key("fc1_latent_proj.weight");
        let current = (width, size, inner, latent);
        if count != n
          || width <= 0
          || inner <= 0
          || (!latent && inner != h)
          || weights.remove("experts.up_proj")? != [n, width, inner]
          || weights.remove("gate.weight")? != [n, h]
          || layout.replace(current).is_some_and(|old| old != current)
        {
          return None;
        }
        let dense = if latent {
          pair(&mut weights, "fc1_latent_proj", "fc2_latent_proj", inner)?
        } else {
          0
        };
        let shared = pair(
          &mut weights,
          "shared_experts.up_proj",
          "shared_experts.down_proj",
          size,
        )?;
        let routed = n.checked_mul(inner)?.checked_mul(width)?.checked_mul(2)?;
        [dense, shared, routed, n.checked_mul(h)?]
      }
      _ => return None,
    };
    if !weights.is_empty() {
      return None;
    }
    let repeats = i64::try_from(layer.repeat_count).ok()?;
    for (total, count) in totals.iter_mut().zip(elements) {
      *total = total.checked_add(count.checked_mul(repeats)?)?;
    }
  }
  let counts = &raw["summary"]["param_breakdown"];
  for (role, total) in ["dense_ffn", "moe_shared", "moe_routed", "router"]
    .into_iter()
    .zip(totals)
  {
    if counts[role].as_i64()? != total {
      return None;
    }
  }
  let (width, size, _, _) = layout?;
  blocks
    .is_empty()
    .then_some([Some(width), Some(size), Some(1)])
}

fn router_bias_elements(ir: &GraphIr) -> Result<Option<u64>, TracerError> {
  let Some(experts) = ir.model.num_experts.filter(|n| *n > 0) else {
    return Ok(None);
  };
  let mut indices = BTreeSet::new();
  let nemotron = ir.model.model_type == "nemotron_h";
  let suffix = if nemotron {
    ".mixer.gate.e_score_correction_bias"
  } else {
    ".mlp.gate.e_score_correction_bias"
  };
  for w in &ir.weights {
    let Some(index) = w
      .fqn
      .strip_prefix("model.layers.")
      .and_then(|name| name.strip_suffix(suffix))
      .and_then(|i| i.parse::<usize>().ok())
    else {
      continue;
    };
    if w.kind != crate::WeightKind::Buffer {
      continue;
    }
    if w.shape != [experts as i64]
      || w.numel != experts as u64
      || index >= ir.layer_folding.traced_num_layers
    {
      return Err(invalid("invalid router bias geometry"));
    }
    indices.insert(index);
  }
  if indices.is_empty() {
    return Ok(None);
  }
  if nemotron {
    let expected: BTreeSet<_> = ir
      .layer_folding
      .mappings
      .iter()
      .filter(|m| m.archetype == "moe|moe")
      .map(|m| m.traced_layer_idx)
      .collect();
    if indices != expected {
      return Ok(None);
    }
  }
  let layers = if ir.layer_folding.folded {
    let mut depth = 0;
    for i in indices {
      let mapping = ir
        .layer_folding
        .mappings
        .iter()
        .find(|m| m.traced_layer_idx == i && m.stack_and_kind().0.is_empty())
        .ok_or_else(|| invalid("router bias lacks a layer mapping"))?;
      depth += mapping.repeat_count;
    }
    depth
  } else {
    indices.len()
  };
  let elements = (layers as u64)
    .checked_mul(experts as u64)
    .ok_or_else(|| invalid("router bias count overflow"))?;
  Ok(Some(elements))
}

fn inventory(group: &Group<'_>, path: &str, evidence: &mut Value) -> Result<Value, TracerError> {
  evidence[path] = known("framework_model", "summary");
  let mut out = json!({"unique":group[0].0.summary.full_param_count});
  let mut identities = group.iter().filter_map(|(ir, _)| {
    match ir.model.config_sources.get("tie_word_embeddings")?.as_str() {
      "shared_parameter" => Some(true),
      "distinct_parameters" => Some(false),
      _ => None,
    }
  });
  if let Some(tied) = identities.next() {
    if identities.any(|other| other != tied) {
      return Err(invalid("conflicting embedding parameter identity"));
    }
    out["tie_word_embeddings"] = json!(tied);
    evidence[format!("{path}/tie_word_embeddings")] =
      known("framework_model", "input_output_parameter_identity");
  }
  for (key, source) in [
    ("breakdown", "param_breakdown"),
    ("buffers", "buffers"),
    ("sparse_ple_params", "sparse_ple_params"),
    ("active_incl_embedding", "active_param_count_incl_embedding"),
    ("active_excl_embedding", "active_param_count_excl_embedding"),
  ] {
    let mut observations = group
      .iter()
      .map(|(_, g)| &g["summary"][source])
      .filter(|v| !v.is_null());
    let pointer = format!("{path}/{key}");
    if let Some(value) = observations.next() {
      if observations.any(|v| v != value) {
        return Err(invalid("conflicting component inventories"));
      }
      // Older inputs can omit entire buckets. Do not infer a zero for each.
      if key == "breakdown" && value.as_object().is_some_and(|v| v.len() != 9) {
        continue;
      }
      out[key] = value.clone();
      if key.starts_with("active_") {
        evidence[pointer] = known("derived", &format!("summary.{source}"));
      }
    } else if key.starts_with("active_") {
      out[key] = Value::Null;
      evidence[pointer] = unknown("activity_unavailable");
    }
  }
  if out["buffers"].is_object() {
    let mut counts = BTreeSet::new();
    for (ir, _) in group {
      if let Some(n) = router_bias_elements(ir)? {
        counts.insert(n);
      }
    }
    if counts.len() > 1 {
      return Err(invalid("conflicting router bias counts"));
    }
    if let Some(n) = counts.first() {
      out["buffers"]["router_bias_elements"] = json!(n);
      evidence[format!("{path}/buffers/router_bias_elements")] =
        known("derived", "weights.e_score_correction_bias");
    }
  }
  let mut aliases = BTreeSet::new();
  for w in group.iter().flat_map(|(g, _)| &g.weights) {
    if let Some(names) = &w.tied_aliases
      && !names.is_empty()
    {
      let set = names
        .iter()
        .chain([&w.fqn])
        .filter(|s| token(s))
        .collect::<BTreeSet<_>>();
      if set.len() > 1 {
        aliases.insert(set);
      }
    }
  }
  if !aliases.is_empty() {
    out["aliases"] = json!(aliases);
    evidence[format!("{path}/aliases")] = known("framework_model", "weights.tied_aliases");
  }
  Ok(out)
}

fn checkpoint(
  ir: &GraphIr,
  raw: &Value,
  path: &str,
  evidence: &mut Value,
) -> Result<Value, TracerError> {
  let mut out = json!({"status":ir.weight_coverage_status()});
  evidence[path] = known("graph", "enrichment.safetensors");
  let Some(sf) = ir.enrichment.as_ref().and_then(|e| e.safetensors.as_ref()) else {
    return Ok(out);
  };
  if sf.dtype_breakdown.iter().any(|d| !token(&d.dtype)) {
    return Err(invalid("invalid header dtype"));
  }
  let header = &raw["enrichment"]["safetensors"];
  for key in [
    "num_shards",
    "parsed_shards",
    "all_shards_parsed",
    "header_sha256",
    "lm_head_tied",
    "total_tensors",
    "total_params",
    "total_bytes",
    "dtype_breakdown",
    "quant_aux_tensor_count",
    "quant_aux_elements",
    "quant_aux_bytes",
  ] {
    if !header[key].is_null()
      && (sf.parsed_shards > 0
        || matches!(key, "num_shards" | "parsed_shards" | "all_shards_parsed"))
    {
      out[key] = header[key].clone();
      if sf.parsed_shards > 0 {
        evidence[format!("{path}/{key}")] =
          known("checkpoint_header", &format!("safetensors.{key}"));
      }
    }
  }
  if let Some(c) = &sf.coverage {
    let mut coverage = json!(c);
    for key in ["missing", "shape_mismatches"] {
      if let Some(names) = coverage[key].as_array_mut() {
        for (i, name) in names.iter_mut().enumerate() {
          if !name.as_str().is_some_and(token) {
            *name = json!(format!("redacted_{i}"));
          }
        }
      }
    }
    out["coverage"] = coverage;
    evidence[format!("{path}/coverage")] = known("graph", "enrichment.safetensors.coverage");
  }
  Ok(out)
}

// A positive counter alone cannot certify the arithmetic inside a fused or
// unfamiliar op. Check the contraction and output axes before multiplying.
fn matrix_flops(node: &crate::OpNode) -> Option<u64> {
  let ([a, b], [out]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
    return None;
  };
  if !matches!(
    a.dtype.as_str(),
    "float16" | "bfloat16" | "float32" | "float64"
  ) || a.dtype != b.dtype
    || a.dtype != out.dtype
  {
    return None;
  }
  let (&k, rows) = a.shape.split_last()?;
  let (&n, output_rows) = out.shape.split_last()?;
  if rows != output_rows {
    return None;
  }
  let rank = a.shape.len();
  let compatible = match node.op.as_str() {
    "nn.Linear" | "aten.linear.default" => b.shape == [n, k],
    "aten.mm.default" | "aten.bmm.default" | "aten.matmul.default" => {
      let valid_rank = match node.op.as_str() {
        "aten.mm.default" => rank == 2,
        "aten.bmm.default" => rank == 3,
        _ => rank >= 2,
      };
      valid_rank
        && b.shape.len() == rank
        && b.shape[..rank - 2] == a.shape[..rank - 2]
        && b.shape[rank - 2..] == [k, n]
    }
    _ => false,
  };
  if !compatible {
    return None;
  }
  out
    .shape
    .iter()
    .chain([&k])
    .try_fold(2_u64, |cost, &d| cost.checked_mul(u64::try_from(d).ok()?))
}

fn flops_coverage(ir: &GraphIr, raw: &Value) -> &'static str {
  if ir.summary.num_ops == 0 || raw["summary"]["traced_flops"].is_null() {
    return "unknown";
  }
  if raw["summary"]["full_flops"].is_null()
    || ir
      .inputs
      .iter()
      .chain(&ir.outputs)
      .any(|t| t.shape.iter().any(|&d| d < 0))
  {
    return "partial";
  }
  let mut expanded = 0_u64;
  for (i, node) in ir.nodes.iter().enumerate() {
    if node
      .inputs
      .iter()
      .chain(&node.outputs)
      .any(|t| t.shape.iter().any(|&d| d < 0))
    {
      return "partial";
    }
    if node.kind != crate::NodeKind::Op {
      continue;
    }
    // A missing legacy counter deserializes as zero. Only explicit zero
    // measurements on known layout operations can establish zero arithmetic.
    let layout = matches!(
      node.op.as_str(),
      "aten.view.default"
        | "aten.reshape.default"
        | "aten.transpose.int"
        | "aten.permute.default"
        | "aten.unsqueeze.default"
        | "aten.squeeze.dim"
        | "aten.squeeze.default"
        | "aten.expand.default"
        | "aten.select.int"
        | "aten.slice.Tensor"
        | "aten.flatten.using_ints"
        | "aten.unflatten.int"
        | "aten.split_with_sizes.default"
        | "aten.contiguous.default"
    );
    let expected = if layout {
      Some(0)
    } else {
      matrix_flops(node).filter(|&n| n > 0)
    };
    if node.inputs.is_empty()
      || node.outputs.is_empty()
      || raw["nodes"][i]["flops"].as_u64() != expected
      || expected.is_none()
    {
      return "partial";
    }
    let Some(total) = node
      .repeat_count
      .and_then(|n| node.flops.checked_mul(n as u64))
      .and_then(|cost| expanded.checked_add(cost))
    else {
      return "partial";
    };
    expanded = total;
  }
  "complete"
}

/// Validate before filtering any private metadata. Keep the original JSON beside
/// each typed graph so a missing legacy counter stays distinct from a real zero.
pub fn export_evidence(inputs: &[Value]) -> Result<Value, TracerError> {
  let graphs = inputs
    .iter()
    .map(GraphIr::deserialize)
    .collect::<Result<Vec<_>, _>>()?;
  let first = graphs
    .first()
    .ok_or_else(|| invalid("empty evidence input"))?;
  let mut groups = BTreeMap::<&str, Vec<(&GraphIr, &Value)>>::new();
  let mut origin = None;
  for (ir, raw) in graphs.iter().zip(inputs) {
    ir.validate_invariants()?;
    if !token(&ir.model.component) || !token(&ir.model.model_type) {
      return Err(invalid("invalid component or model type"));
    }
    if let Some(value) = ir
      .model
      .config_sources
      .get("config_sha256")
      .map(String::as_str)
      && matches!(value, "declared" | "effective")
      && origin.replace(value).is_some_and(|old| old != value)
    {
      return Err(invalid("conflicting config digest origins"));
    }
    groups
      .entry(&ir.model.component)
      .or_default()
      .push((ir, raw));
  }
  check_graph_set(&graphs)?;
  let m = &first.model;
  let t = &first.trace;
  let id = repository(&m.model_id).then_some(&m.model_id);
  let mut identity = json!({"model_id":id, "config_sha256":m.config_sha256});
  let mut evidence = json!({"/identity":known("graph","model"),"/provenance":known("graph","trace"),
    "/provenance/graph_ir_version":known("graph","schema_version")});
  let mut diagnostics = Vec::new();
  if id.is_none() {
    evidence["/identity/model_id"] = unknown("no_portable_id");
  }
  if m.config_sha256.is_none() {
    evidence["/identity/config_sha256"] = unknown("missing_digest");
  } else if let Some(value) = origin {
    identity["config_origin"] = json!(value);
  }
  if let Some(raw) = m.config_sources.get("raw_config_sha256") {
    if origin != Some("declared") || m.config_sha256.is_none() {
      return Err(invalid("raw config digest requires a declared config"));
    }
    identity["raw_config_sha256"] = json!(raw);
  }
  if let Some(source) = graphs
    .iter()
    .find_map(|g| g.enrichment.as_ref())
    .map(|e| &e.source)
    && repository(source)
  {
    identity["source"] = json!(source);
    evidence["/identity/source"] = known("graph", "enrichment.source");
  }
  if let Some(rev) = m.source_revision.as_deref().filter(|s| token(s)) {
    identity["source_revision"] = json!(rev);
  }
  let weak = match (id, identity["source_revision"].as_str()) {
    (Some(repo), _) if !identity["source"].is_null() && identity["source"] != *repo => {
      Some("conflicting_repository")
    }
    (Some(_), Some(rev)) if m.config_sha256.is_some() => {
      let immutable =
        rev.len() == 40 && rev.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
      (!immutable).then_some("mutable_revision")
    }
    _ => Some("incomplete_origin"),
  };
  if let Some(reason) = weak {
    diagnostics.push(json!({"code":"weak_identity","pointer":"/identity","reason":reason}));
  }
  let mut provenance = json!({"graph_ir_version":first.schema_version});
  for (key, value) in [
    ("torch_version", &t.torch_version),
    ("tracer_version", &t.tracer_version),
    ("transformers_version", &t.transformers_version),
  ] {
    if let Some(v) = value.as_deref().filter(|s| token(s)) {
      provenance[key] = json!(v);
    }
  }
  if (groups.contains_key("vision") || groups.contains_key("audio")) && !groups.contains_key("text")
    || graphs.iter().any(|ir| {
      ir.model.model_type.ends_with("_text")
        || ir
          .model
          .config_sources
          .values()
          .any(|s| s.starts_with("declared:text_config.") || s.contains(".text_config."))
    }) && !groups.contains_key("vision")
  {
    diagnostics.push(json!({"code":"component_scope","pointer":"/components","reason":"only_traced_components_known"}));
  }
  let mut parents = graphs
    .iter()
    .filter_map(|g| g.summary.seq2seq_params.as_ref());
  let parent = parents.next();
  if let Some(p) = parent {
    if parents.any(|x| x != p) {
      return Err(invalid("parent inventory disagrees with component scopes"));
    }
    if !p.shared_names.iter().all(|n| token(n)) {
      return Err(invalid("invalid shared parameter name"));
    }
    evidence["/parent_parameters"] = known("framework_model", "summary.seq2seq_params");
  }
  let mut components = Vec::new();
  for (i, (id, mut group)) in groups.into_iter().enumerate() {
    group.sort_by_key(|(ir, _)| ir.trace.mode.as_str());
    let path = format!("/components/{i}");
    let mut component = json!({"id":id,"model_type":group[0].0.model.model_type});
    evidence[&path] = known("graph", "model");
    let model = &group[0].0.model;
    component["architectures"] = json!(
      model
        .architectures
        .iter()
        .filter(|s| token(s))
        .collect::<Vec<_>>()
    );
    if let Some(pooling) = model
      .config_sources
      .get("sentence_embedding")
      .and_then(|s| s.rsplit_once(':'))
      .map(|(_, mode)| mode)
      && matches!(pooling, "lasttoken" | "cls_token")
    {
      component["pooling"] = json!(pooling);
      evidence[format!("{path}/pooling")] = known("config", "1_Pooling/config.json");
    }
    component["resolved_class"] = field(
      &group,
      "resolved_class",
      &format!("{path}/resolved_class"),
      &mut evidence,
    );
    for key in [
      "hidden_size",
      "num_hidden_layers",
      "num_attention_heads",
      "num_key_value_heads",
      "head_dim",
      "intermediate_size",
      "num_experts",
      "num_experts_per_tok",
      "activation",
      "norm_eps",
      "rope_theta",
      "rope_scaling",
      "vocab_size",
      "max_position_embeddings",
    ] {
      component["architecture"][key] = field(
        &group,
        key,
        &format!("{path}/architecture/{key}"),
        &mut evidence,
      );
    }
    if let Some(dims) = expert_geometry(group[0])
      && group[1..]
        .iter()
        .all(|&pair| expert_geometry(pair) == Some(dims))
    {
      for (key, value) in [
        "moe_intermediate_size",
        "shared_intermediate_size",
        "num_shared_experts",
      ]
      .into_iter()
      .zip(dims)
      {
        let Some(value) = value else { continue };
        component["architecture"][key] = json!(value);
        evidence[format!("{path}/architecture/{key}")] =
          known("derived", "weights.expert_projections");
      }
    }
    component["parameters"] = inventory(&group, &format!("{path}/parameters"), &mut evidence)?;
    let layers = logical_layers(group[0].0)?;
    for (other, _) in &group[1..] {
      if layers != logical_layers(other)? {
        return Err(invalid("conflicting layer schedules"));
      }
    }
    if !layers.is_empty() {
      evidence[format!("{path}/layers")] = known("graph", "layer_folding");
      for (k, layer) in layers.iter().enumerate() {
        let pointer = format!("{path}/layers/{k}/type");
        if layer["type"].is_null() {
          evidence[pointer] = unknown("missing_layer_type");
        } else if !model.layer_types.is_empty() {
          evidence[pointer] = known("effective_config", "model.layer_types");
        }
      }
      component["layers"] = Value::Array(layers);
    }
    let mut traces = Vec::new();
    for (j, &(ir, raw)) in group.iter().enumerate() {
      let tp = format!("{path}/traces/{j}");
      evidence[&tp] = known("graph", "trace");
      let mut trace = measurements(
        &raw["trace"],
        &[
          "batch_size",
          "seq_len",
          "cache_len",
          "granularity",
          "export_strategy",
        ],
        &tp,
        &mut evidence,
      );
      trace["mode"] = json!(ir.trace.mode);
      trace["folded"] = json!(ir.layer_folding.folded);
      evidence[format!("{tp}/folded")] = known("graph", "layer_folding.folded");
      for (key, specs) in [("inputs", &ir.inputs), ("outputs", &ir.outputs)] {
        if !specs.is_empty() {
          trace[key] = tensors(specs)?;
          evidence[format!("{tp}/{key}")] = known("graph", key);
        }
      }
      trace["dtype"] = field(&[(ir, raw)], "dtype", &format!("{tp}/dtype"), &mut evidence);
      let compute_path = format!("{tp}/compute");
      let mut compute = measurements(
        &raw["summary"],
        &[
          "traced_flops",
          "full_flops",
          "traced_activation_bytes",
          "full_activation_bytes",
        ],
        &compute_path,
        &mut evidence,
      );
      compute["coverage"] = json!(flops_coverage(ir, raw));
      evidence[compute_path] = known("graph", "summary");
      if !compute["full_flops"].is_null() || !compute["traced_flops"].is_null() {
        compute["flops_per_mac"] = json!(2);
        evidence[format!("{tp}/compute/flops_per_mac")] = known("derived", "two_flops_per_mac");
      }
      evidence[format!("{tp}/compute/coverage")] = known("derived", "nodes.flops");
      trace["compute"] = compute;
      if let Some(kv) = &ir.summary.kv_cache {
        if ir.trace.mode != crate::TraceMode::Decode {
          return Err(invalid("cache growth requires decode"));
        }
        let cp = format!("{tp}/cache");
        let mut cache = measurements(
          &raw["summary"]["kv_cache"],
          &[
            "per_layer_elems_per_token",
            "total_elems_per_token",
            "total_bytes_per_token",
            "fixed_state_bytes",
          ],
          &cp,
          &mut evidence,
        );
        cache["cache_kind"] = json!(kv.cache_kind);
        evidence[cp] = known("derived", "summary.kv_cache");
        trace["cache"] = cache;
      }
      trace["weights"] = checkpoint(ir, raw, &format!("{tp}/weights"), &mut evidence)?;
      traces.push(trace);
    }
    component["traces"] = Value::Array(traces);
    components.push(component);
  }
  if let Some(entries) = evidence.as_object() {
    for (pointer, entry) in entries {
      if entry["state"] == "conflict" {
        diagnostics.push(json!({"code":"conflict","pointer":pointer,"reason":entry["reason"]}));
      }
    }
  }
  let mut report = json!({"schema":"model-evidence","schema_version":"1.1.0","identity":identity,
    "provenance":provenance,"components":components,"evidence":evidence,"diagnostics":diagnostics});
  if let Some(p) = parent {
    report["parent_parameters"] = json!(p);
  }
  validate_evidence(&report)?;
  Ok(report)
}
