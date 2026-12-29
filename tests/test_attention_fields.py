import pytest
from attention_fields import attention_fields, read_pair
from test_generative_cohort import indexed_config
from transformers import AutoConfig

from llm_dag_tracer import trace_model
from llm_dag_tracer.causal_inventory import full_model


@pytest.fixture(scope="module", params=["granite", "qwen3", "deepseek_v32", "deepseek_v2"])
def pair(request):
  family = request.param
  if family == "deepseek_v32":
    cfg = indexed_config(index_topk=10, attention_bias=False)
    cfg.architectures = ["DeepseekV32ForCausalLM"]
  elif family == "deepseek_v2":
    cfg = AutoConfig.for_model(
      family,
      architectures=["DeepseekV2ForCausalLM"],
      vocab_size=64,
      hidden_size=32,
      intermediate_size=64,
      num_attention_heads=4,
      num_key_value_heads=4,
      num_hidden_layers=2,
      q_lora_rank=None,
      kv_lora_rank=8,
      qk_nope_head_dim=4,
      qk_rope_head_dim=4,
      v_head_dim=8,
      first_k_dense_replace=2,
      attention_bias=False,
    )
  else:
    cfg = AutoConfig.for_model(
      family,
      architectures=["GraniteForCausalLM" if family == "granite" else "Qwen3ForCausalLM"],
      vocab_size=64,
      hidden_size=32,
      intermediate_size=64,
      num_attention_heads=4,
      num_key_value_heads=2,
      num_hidden_layers=2,
      head_dim=8,
      attention_bias=False,
      **(
        {
          "embedding_multiplier": 2.0,
          "residual_multiplier": 0.25,
          "attention_multiplier": 0.125,
          "logits_scaling": 8.0,
          "mlp_bias": False,
        }
        if family == "granite"
        else {}
      ),
    )
  raw = cfg.to_dict()
  graphs = [
    trace_model(cfg, mode="prefill", seq_len=8, enrich=False),
    trace_model(cfg, mode="decode", seq_len=1, cache_len=13, enrich=False),
  ]
  return raw, full_model(raw).eval(), graphs


def test_individual_attention_fields(pair):
  raw, model, graphs = pair
  clean = attention_fields(raw, model, graphs)
  checks = clean["checks"]
  assert all(c["status"] == "verified" for c in checks.values())
  assert clean["attention_layers"] == [0, 1]
  assert checks["attention_bias"]["observed"] is False
  assert checks["mlp_bias"]["observed"] is False
  assert checks["num_key_value_groups"]["observed"] == 4 // raw["num_key_value_heads"]
  edits: dict = {"attention_bias": 0, "num_key_value_heads": 1}
  if raw["model_type"] == "granite":
    edits.update(
      attention_multiplier=0.5,
      embedding_multiplier=3.0,
      residual_multiplier=0.5,
      logits_scaling=4.0,
      mlp_bias=True,
    )
  elif raw["model_type"] == "qwen3":
    assert checks["qk_normalization"]["observed"] == "per_head"
    edits.update(use_qk_norm=False)
  elif raw["model_type"] == "deepseek_v2":
    assert checks["q_lora_rank"]["observed"] is None
    edits.update(q_lora_rank=8)
  else:
    assert checks["index_topk"]["selected"] == {"prefill": 8, "decode": 10}
    edits.update(q_lora_rank=8, kv_lora_rank=4, index_topk=11, index_n_heads=4, index_head_dim=4)
    changed = dict(raw, qk_nope_head_dim=2, qk_rope_head_dim=6, v_head_dim=10, kv_lora_rank=6)
    # The Q, KV-A and KV-B projection totals are all unchanged.
    result = attention_fields(changed, model, graphs)
    assert {k for k, c in result["checks"].items() if c["status"] != "verified"} == {
      "qk_nope_head_dim",
      "qk_rope_head_dim",
      "v_head_dim",
      "kv_lora_rank",
    }
    missing = {k: v for k, v in raw.items() if k != "q_lora_rank"}
    assert attention_fields(missing, model, graphs)["checks"]["q_lora_rank"]["status"] == "unknown"
  for key, value in edits.items():
    field = "num_key_value_groups" if key == "num_key_value_heads" else key
    result = attention_fields(dict(raw, **{key: value}), model, graphs)
    assert result["checks"][field]["status"] == "mismatch", key
  assert attention_fields(raw, model, graphs) == clean


def test_both_graphs_and_late_owners_are_required(pair, monkeypatch):
  raw, model, graphs = pair
  with pytest.raises(ValueError, match="prefill and decode"):
    attention_fields(raw, model, graphs[:1])
  last = model.model.layers[-1].self_attn
  with monkeypatch.context() as patch:
    patch.setattr(last, "num_key_value_groups", 17)
    with pytest.raises(ValueError, match="grouping"):
      attention_fields(raw, model, graphs)
  op = next(n for n in graphs[1].nodes if n.op == "aten.scaled_dot_product_attention.default")
  with monkeypatch.context() as patch:
    patch.setitem(op.attrs, "scale", "3.25")
    with pytest.raises(ValueError, match="scale"):
      attention_fields(raw, model, graphs)
  assert attention_fields(raw, model, graphs)["checks"]["attention_bias"]["status"] == "verified"


def test_bind_each_graph_to_the_release(pair, tmp_path):
  import hashlib
  from copy import deepcopy

  graphs = deepcopy(pair[2])
  group = tmp_path / ("a" * 64)
  group.mkdir()
  digests = {}
  for i, g in enumerate(graphs):
    g.model.model_id = "local/fixture"
    g.model.source_revision = "c" * 40
    g.model.config_sources.update(config_sha256="declared", raw_config_sha256="b" * 64)
    data = g.model_dump_json().encode()
    (group / f"{i}.json").write_bytes(data)
    digests[g.trace.mode] = hashlib.sha256(data).hexdigest()
  (group / "graphs.sha256").write_text("\n".join(digests.values()))
  case = {
    "report_sha256": group.name,
    "graph_sha256": digests,
    "repo": "local/fixture",
    "revision": "c" * 40,
    "sha256": "b" * 64,
    "provenance": {
      "graph_ir_version": graphs[0].schema_version,
      **{
        k: getattr(graphs[0].trace, k)
        for k in ("tracer_version", "torch_version", "transformers_version")
      },
    },
  }
  assert read_pair(case, tmp_path) == graphs
  with pytest.raises(ValueError, match="digest"):
    read_pair(dict(case, graph_sha256=dict(digests, decode=digests["prefill"])), tmp_path)
  for key, value in (
    ("repo", "local/other"),
    ("revision", "d" * 40),
    ("sha256", "e" * 64),
    ("provenance", dict(case["provenance"], transformers_version="other")),
  ):
    with pytest.raises(ValueError, match="source"):
      read_pair(dict(case, **{key: value}), tmp_path)
  assert read_pair(case, tmp_path) == graphs
