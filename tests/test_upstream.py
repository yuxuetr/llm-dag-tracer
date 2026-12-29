"""Independent, full-depth references from public config.json files and upstream classes."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
import transformers as tf

FIXTURES = Path(__file__).parent / "fixtures" / "upstream"

# https://huggingface.co/{repo}/resolve/{revision}/config.json
# The Phi-3 fixture normalizes upstream CRLF to LF before hashing.
SOURCES = {
  "mistral-7b-v0.1": (
    "mistralai/Mistral-7B-v0.1",
    "27d67f1b5f57dc0953326b2601d68371d40ea8da",
    "cf25cdf4719f181d1d1d371973285d9afe9afde0d0c6a6fd48de857555ce1e0d",
  ),
  "phi-3-mini-4k-instruct": (
    "microsoft/Phi-3-mini-4k-instruct",
    "f39ac1d28e925b323eae81227eaba4464caced4e",
    "93b8ac65a3a142a33d492fdfc14461d86aa6e8c7701f188a0f42d8daa74346af",
  ),
  "qwen2.5-0.5b": (
    "Qwen/Qwen2.5-0.5B",
    "060db6499f32faf8b98477b0a26969ef7d8b9987",
    "479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b",
  ),
  "bert-large-uncased": (
    "google-bert/bert-large-uncased",
    "6da4b6a26a1877e173fca3225479512db81a5e5b",
    "f9a38c9ffa369f288c3206d0bf352dfed11d7bdee93aa5b2de6d7fdc7bff7871",
  ),
  "bloom-560m": (
    "bigscience/bloom-560m",
    "ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971",
    "5a255f97efaea3c0dabef5e743d2dd969cf1f733a9c5fd6ef41a42c1aae822e9",
  ),
  "distilbert-base-uncased": (
    "distilbert/distilbert-base-uncased",
    "12040accade4e8a0f71eabdb258fecc2e7e948be",
    "69c94b0222d5d1f4b0ad027ca7416cdafb98378cbbb8305d0bf47c9365c60c83",
  ),
  "falcon-7b": (
    "tiiuae/falcon-7b",
    "ec89142b67d748a1865ea4451372db8313ada0d8",
    "ef0b96fb53bf7627eb115138bdfd36edb5661891816546f41ed91fb80f19ab31",
  ),
  "gpt-j-6b": (
    "EleutherAI/gpt-j-6b",
    "47e169305d2e8376be1d31e765533382721b2cc1",
    "9328fc6e157f344fbbcd8c605a876c1fe2f7441a40a00c3046f4e8f99ab619e6",
  ),
  "gpt-neo-125m": (
    "EleutherAI/gpt-neo-125m",
    "21def0189f5705e2521767faed922f1f15e7d7db",
    "dace197ce91788731063527367b0a6766d7d3a4ab72c671fabf16dbbf9037e16",
  ),
  "gpt-neox-20b": (
    "EleutherAI/gpt-neox-20b",
    "c292233c833e336628618a88a648727eb3dff0a7",
    "0c13687d6cfccbe23d0cc980a31605c180e3e93145bfc0192468f0e37cc418be",
  ),
  "gpt2-xl": (
    "openai-community/gpt2-xl",
    "15ea56dee5df4983c59b2538573817e1667135e2",
    "be48115d52314bc27327e160bf10197760db02ea689d10adb24db4102edf7a8a",
  ),
  "mamba-130m-hf": (
    "state-spaces/mamba-130m-hf",
    "1e76775f628fbf1350fbe4dbb3d971ba64af25a1",
    "784825b6b6cdde47a1602278db0e66d6764169af4a8e662404701bc636a2686a",
  ),
  "opt-1.3b": (
    "facebook/opt-1.3b",
    "3f5c25d0bc631cb57ac65913f76e22c2dfb61d62",
    "f1aaceefb7d34d346e9b0400d95fdb4970567bcbe1d4aba1068c5402099b644f",
  ),
  "opt-125m": (
    "facebook/opt-125m",
    "27dcfa74d334bc871f3234de431e71c6eeba5dd6",
    "54162c9cd0377110df1859dfabebb106fc0988c8aadb88207ce1ee0d34985df6",
  ),
  "opt-350m": (
    "facebook/opt-350m",
    "08ab08cc4b72ff5593870b5d527cf4230323703c",
    "3ec75df0e166476e342cf95226ba775d8155449a7b1e430728b3ca26b425e4ab",
  ),
  "phi-2": (
    "microsoft/phi-2",
    "810d367871c1d460086d9f82db8696f2e0a0fcd0",
    "fbd955b298fdbd35fb81b3350a0d68d12616da7b7e9d81397ef632038ccc1111",
  ),
  "pythia-70m": (
    "EleutherAI/pythia-70m",
    "a39f36b100fe8a5377810d56c3f4789b9c53ac42",
    "002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43",
  ),
  "qwen4-35b-a3b": (
    "Qwen/Qwen4-35B-A3B",
    "c93e56b88723044caa5fb44d752795e41f7a0cc8",
    "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
  ),
  "qwen2-5-omni-7b": (
    "Qwen/Qwen2.5-Omni-7B",
    "ae9e1690543ffd5c0221dc27f79834d0294cba00",
    "f85f5a078951471e32d6ce5dd169acf619e3480c83daf195e5016ef3eb89b1a9",
  ),
  "qwen2-5-vl-72b": (
    "Qwen/Qwen2.5-VL-72B-Instruct",
    "89c86200743eec961a297729e7990e8f2ddbc4c5",
    "3e912dd38a24ccec2c2b148ed391b13efbb9204c242feb69c32da8b50b0b7a45",
  ),
  "bart-base": (
    "facebook/bart-base",
    "aadd2ab0ae0c8268c7c9693540e9904811f36177",
    "c4022c931216afcb778991477332e5312aca8be478027ee3a8bf34b7004c44e2",
  ),
  "t5-small": (
    "google-t5/t5-small",
    "df1b051c49625cf57a3d0d8d3863ed4d13564fe4",
    "530e25060e3a8d5f7b0fcf53bfea9f3601165161f3b1914676e98d97cf07bcf1",
  ),
  "bge-m3": (
    "BAAI/bge-m3",
    "5617a9f61b028005a4858fdac845db406aefb181",
    "26159e7ad065073448460117eb24b7a4572f6f4e78eadff65dc0a11c052449fa",
  ),
  "roberta-large-mnli": (
    "FacebookAI/roberta-large-mnli",
    "2a8f12d27941090092df78e4ba6f0928eb5eac98",
    "8257a87d5b4677a17c727ffcd4d1bbc9f0dd4b6ec4e0e2a5af30f94a5e253464",
  ),
  "electra-base-discriminator": (
    "google/electra-base-discriminator",
    "1ae76a97c7e84a4e640876a07453fccd636f0667",
    "0a2f56f315dfa0c24d29126fc645031dedb65789c8ac73df486404501c4cdabb",
  ),
  "qwen3-embedding-8b": (
    "Qwen/Qwen3-Embedding-8B",
    "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
    "dcccf7c7890c8debc4af8dace8d6acd8dd50bd56d50d4d8b60529381ba3de3d7",
  ),
  "qwen3-8b": (
    "Qwen/Qwen3-8B",
    "b968826d9c46dd6066d109eabc6255188de91218",
    "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
  ),
}

# Replayed separately to retain the original 27-report drift comparison.
T5_VARIANTS = {
  "mt5-small": (
    "google/mt5-small",
    "73fb5dbe4756edadc8fbe8c769b0a109493acf7a",
    "b25aaf4603a85d703b28eec4e72ca8c768fca30d987b4a544f4f1d158ae4e1b5",
  ),
  "long-t5-local-base": (
    "google/long-t5-local-base",
    "495147576566a61d910384ed880fcefa6ec40b49",
    "9a919649afe6e317ecc27f78af739f5883ccafdf6cb9342f9168de94b02f8b4f",
  ),
  "umt5-small": (
    "google/umt5-small",
    "8c63c2b77efbf8e41206a2c8d994846cc9392360",
    "c7baef5f48de62da2b413477120bffafe9a248627a1a07c8e26f19f989386c27",
  ),
}

# The Qwen2-Audio fixture strips a trailing space after the architectures array.
SPEECH_CONFIGS = {
  "whisper-large-v3": (
    "openai/whisper-large-v3",
    "06f233fe06e710322aca913c1bc4249a0d71fce1",
    "ad0e8d1e46f4d01f7861a21509e5d0f977d6cc1f367a370603c92541d819807b",
  ),
  "qwen2-audio-7b": (
    "Qwen/Qwen2-Audio-7B-Instruct",
    "0a095220c30b7b31434169c3086508ef3ea5bf0a",
    "45a426bcb53104a66c2cd87f86c5c8141bd199ca13e7fa1b7ff1df21f060f39c",
  ),
}

# The embedding case covers the backbone only. Pooling is a separate pipeline stage.
REFERENCES = [
  (
    "roberta-large-mnli",
    tf.RobertaForSequenceClassification,
    "logits",
    (1, 3),
    355_362_819,
    "classifier.out_proj.weight",
    (3, 1024),
  ),
  (
    "electra-base-discriminator",
    tf.ElectraForPreTraining,
    "logits",
    (1, 8),
    109_483_009,
    "discriminator_predictions.dense_prediction.weight",
    (1, 768),
  ),
  (
    "qwen3-embedding-8b",
    tf.Qwen3Model,
    "last_hidden_state",
    (1, 8, 4096),
    7_567_295_488,
    "layers.35.self_attn.k_proj.weight",
    (1024, 4096),
  ),
  (
    "qwen3-8b",
    tf.Qwen3ForCausalLM,
    "logits",
    (1, 8, 151936),
    8_190_735_360,
    "lm_head.weight",
    (151936, 4096),
  ),
]


# These parents run with joint modality inputs, outside the single-component export cohort.
JOINT_CONFIGS = {
  "qwen3-omni-30b-a3b-instruct": (
    "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    "26291f793822fb6be9555850f06dfe95f2d7e695",
    "eab5093d47807aaf894119506b238b2b1cee70d08456e894fee9a012d88f2e0d",
  ),
  "qwen3.5-2b": (
    "Qwen/Qwen3.5-2B",
    "15852e8c16360a2fea060d615a32b45270f8a8fc",
    "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4",
  ),
  "qwen3.5-35b-a3b": (
    "Qwen/Qwen3.5-35B-A3B",
    "2508b2437e382c605eb0fc52b83f5545960f6b4a",
    "5e4d7f74fec2f360eb9cfbfcd6ec0c4c76e684d3a11caaed259d9fd9bfbc7944",
  ),
}


def public_config(name: str) -> dict:
  repo, revision, digest = (SOURCES | T5_VARIANTS | SPEECH_CONFIGS | JOINT_CONFIGS)[name]
  raw = (FIXTURES / f"{name}.json").read_bytes()
  assert hashlib.sha256(raw).hexdigest() == digest, f"{repo}@{revision}"
  return json.loads(raw)


@pytest.mark.parametrize(
  "name,cls,path,length",
  [
    ("whisper-large-v3", tf.WhisperForConditionalGeneration, "model.encoder", 1500),
    ("qwen2-audio-7b", tf.Qwen2AudioForConditionalGeneration, "model.audio_tower", 750),
  ],
)
def test_speech_input_matches_official_encoder(name, cls, path, length):
  from llm_dag_tracer.meta_loader import prepare_meta_model

  raw = public_config(name)
  with torch.device("meta"), torch.no_grad():
    parent = cls(cls.config_class.from_dict(raw.copy())).eval()
    encoder = parent.get_submodule(path)
    conv1, conv2 = encoder.get_submodule("conv1"), encoder.get_submodule("conv2")
    assert isinstance(conv1, torch.nn.Conv1d) and isinstance(conv2, torch.nn.Conv1d)
    positions = encoder.get_parameter("embed_positions.weight").shape[0]
    shape = (1, conv1.in_channels, positions * conv1.stride[0] * conv2.stride[0])
    assert shape == (1, 128, 3000)
    expected = encoder(torch.empty(shape)).last_hidden_state
    assert tuple(expected.shape) == (1, length, 1280)
    assert sum(p.numel() for p in encoder.parameters()) == 636_968_960
    for fold in (False, True):
      prepared = prepare_meta_model(raw, component="audio", fold_layers=fold)
      assert prepared.metadata.resolved_class == type(encoder).__name__
      assert prepared.example_inputs[0].shape == shape
      assert prepared.full_param_count == 636_968_960
      assert prepared.wrapper(*prepared.example_inputs).shape == expected.shape


# The remaining three public probes have distinct output or component contracts.
# ELECTRA is covered by test_declared_task_matches_reference, BART and T5 by
# test_shared_seq2seq_inventory. All counts here come from full upstream models.
LOGIT_PROBES = [
  ("gpt-j-6b", tf.GPTJForCausalLM, 50_400, 6_050_882_784),
  ("gpt-neo-125m", tf.GPTNeoForCausalLM, 50_257, 125_198_592),
  ("gpt-neox-20b", tf.GPTNeoXForCausalLM, 50_432, 20_554_567_680),
  ("pythia-70m", tf.GPTNeoXForCausalLM, 50_304, 70_426_624),
  ("qwen2.5-0.5b", tf.Qwen2ForCausalLM, 151_936, 494_032_768),
  ("bloom-560m", tf.BloomForCausalLM, 250_880, 559_214_592),
  ("distilbert-base-uncased", tf.DistilBertForMaskedLM, 30_522, 66_985_530),
  ("opt-1.3b", tf.OPTForCausalLM, 50_272, 1_315_758_080),
  ("opt-125m", tf.OPTForCausalLM, 50_272, 125_239_296),
  ("opt-350m", tf.OPTForCausalLM, 50_272, 331_196_416),
  ("bert-large-uncased", tf.BertForMaskedLM, 30_522, 335_174_458),
  ("phi-3-mini-4k-instruct", tf.Phi3ForCausalLM, 32_064, 3_821_079_552),
  ("phi-2", tf.PhiForCausalLM, 51_200, 2_779_683_840),
  ("mistral-7b-v0.1", tf.MistralForCausalLM, 32_000, 7_241_732_096),
  ("gpt2-xl", tf.GPT2LMHeadModel, 50_257, 1_557_611_200),
  ("mamba-130m-hf", tf.MambaForCausalLM, 50_280, 129_135_360),
  ("falcon-7b", tf.FalconForCausalLM, 65_024, 6_921_720_704),
]


@pytest.mark.parametrize("name,cls,vocab,count", LOGIT_PROBES)
def test_public_config_logits(name, cls, vocab, count) -> None:
  from llm_dag_tracer import trace_model

  cfg = cls.config_class.from_dict(public_config(name))
  with torch.device("meta"), torch.no_grad():
    model = cls(cfg).eval()
    model.tie_weights()
    logits = model(input_ids=torch.ones((1, 8), dtype=torch.long)).logits
    assert tuple(logits.shape) == (1, 8, vocab)
    assert sum(p.numel() for p in model.parameters()) == count

  ir = trace_model(FIXTURES / f"{name}.json", seq_len=8, enrich=False)
  assert ir.model.resolved_class == cls.__name__
  assert ir.model.num_hidden_layers == cfg.num_hidden_layers
  assert ir.model.hidden_size == cfg.hidden_size
  assert ir.model.vocab_size == vocab
  assert [(o.name, tuple(o.shape)) for o in ir.outputs] == [("logits", tuple(logits.shape))]
  assert ir.summary.full_param_count == count
  assert ir.summary.param_breakdown is not None
  assert ir.summary.param_breakdown.total() == count


@pytest.mark.parametrize(
  "name",
  [case[0] for case in LOGIT_PROBES] + ["electra-base-discriminator", "bart-base", "t5-small"],
)
def test_public_config_rejects_wrong_head(name: str) -> None:
  from llm_dag_tracer.meta_loader import prepare_meta_model

  raw = public_config(name)
  raw["architectures"] = ["WrongHead"]
  component = "decoder" if name in ("bart-base", "t5-small") else "text"
  with pytest.raises(ValueError, match="WrongHead"):
    prepare_meta_model(raw, component=component)


@pytest.mark.parametrize("name,cls,role,shape,count,key,weight_shape", REFERENCES)
def test_full_model_reference(
  name: str,
  cls: type[tf.PreTrainedModel],
  role: str,
  shape: tuple[int, ...],
  count: int,
  key: str,
  weight_shape: tuple[int, ...],
) -> None:
  assert cls.config_class is not None
  cfg = cls.config_class.from_dict(public_config(name))
  with torch.device("meta"), torch.no_grad():
    model = cls(cfg).eval()
    model.tie_weights()
    assert all(p.is_meta for p in model.parameters())
    # Unpadded inputs avoid value-dependent padding checks in the attention mask.
    output = model(input_ids=torch.ones((1, 8), dtype=torch.long))
    assert tuple(output[role].shape) == shape
    assert sum(p.numel() for p in model.parameters()) == count
    assert tuple(model.get_parameter(key).shape) == weight_shape


def test_same_family_lm_head_changes_the_reference() -> None:
  cfg = tf.RobertaConfig.from_dict(public_config("roberta-large-mnli"))
  with torch.device("meta"), torch.no_grad():
    model = tf.RobertaForMaskedLM(cfg).eval()
    model.tie_weights()
    logits = model(input_ids=torch.ones((1, 8), dtype=torch.long)).logits
    assert tuple(logits.shape) == (1, 8, 50265)
    assert sum(p.numel() for p in model.parameters()) == 355_412_057


@pytest.mark.parametrize(
  "name,cls,role,shape,count,key,weight_shape",
  [case for case in REFERENCES if case[0] != "qwen3-embedding-8b"],
)
def test_declared_task_matches_reference(
  name: str,
  cls: type[tf.PreTrainedModel],
  role: str,
  shape: tuple[int, ...],
  count: int,
  key: str,
  weight_shape: tuple[int, ...],
) -> None:
  from llm_dag_tracer import trace_model

  ir = trace_model(public_config(name), seq_len=8, enrich=False)
  assert tuple(ir.outputs[0].shape) == shape
  assert ir.outputs[0].name == role
  assert ir.summary.full_param_count == count
  assert ir.model.resolved_class == cls.__name__
  assert any(w.fqn.endswith(key) and tuple(w.shape) == weight_shape for w in ir.weights)


@pytest.mark.parametrize(
  "cls,outputs",
  [
    (tf.BertModel, {"last_hidden_state": [1, 8, 32]}),
    (tf.BertForMaskedLM, {"logits": [1, 8, 128]}),
    (tf.BertForPreTraining, {"prediction_logits": [1, 8, 128], "seq_relationship_logits": [1, 2]}),
  ],
)
def test_bert_task_selection(cls: type[tf.PreTrainedModel], outputs: dict) -> None:
  from llm_dag_tracer import trace_model

  cfg = tf.BertConfig(
    architectures=[cls.__name__],
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    vocab_size=128,
  )
  with torch.device("meta"):
    model = cls(cfg)
    model.tie_weights()
  ir = trace_model(cfg, seq_len=8, enrich=False)
  assert {o.name: o.shape for o in ir.outputs} == outputs
  assert ir.summary.full_param_count == sum(p.numel() for p in model.parameters())
  assert ir.model.resolved_class == cls.__name__


def test_ambiguous_unmapped_and_non_generative_heads() -> None:
  from llm_dag_tracer.meta_loader import prepare_meta_model

  data = public_config("roberta-large-mnli")
  with pytest.raises(ValueError, match="decode"):
    prepare_meta_model(data, mode="decode")
  data["architectures"].append("RobertaForMaskedLM")
  with pytest.raises(ValueError, match="Ambiguous"):
    prepare_meta_model(data)
  data["architectures"] = ["BertForSequenceClassification"]
  with pytest.raises(ValueError, match="BertForSequenceClassification"):
    prepare_meta_model(data)
  data.pop("architectures")
  assert any("architectures" in msg for msg in prepare_meta_model(data).warnings)


def test_encoder_only_backbone_rejects_decode() -> None:
  from llm_dag_tracer.meta_loader import prepare_meta_model

  with pytest.raises(ValueError, match="decode"):
    prepare_meta_model(tf.BertConfig(architectures=["BertModel"]), mode="decode")


@pytest.mark.parametrize("tied", [True, False])
def test_embedding_identity_survives_folding(tied) -> None:
  from llm_dag_tracer.meta_loader import _embedding_identity, prepare_meta_model

  raw = public_config("qwen3-8b")
  raw["tie_word_embeddings"] = tied
  with torch.device("meta"):
    parent = tf.Qwen3ForCausalLM(tf.Qwen3Config.from_dict(raw.copy()))
    parent.tie_weights()
  assert (parent.get_input_embeddings().weight is parent.lm_head.weight) is tied
  expected = "shared_parameter" if tied else "distinct_parameters"
  assert _embedding_identity(parent) == expected
  for fold in (False, True):
    model = prepare_meta_model(raw, fold_layers=fold)
    assert model.metadata.config_sources["tie_word_embeddings"] == expected
    assert model.full_param_count == sum(p.numel() for p in parent.parameters())
  assert _embedding_identity(parent.model) is None
  parent.lm_head.register_parameter("weight", None)
  assert _embedding_identity(parent) is None


def test_qwen3_decode_evidence_sources() -> None:
  from llm_dag_tracer import trace_model

  data = public_config("qwen3-8b")
  ir = trace_model(data, mode="decode", seq_len=1, cache_len=13, enrich=False)
  m = ir.model
  assert m.source_revision is None and ir.enrichment is None
  assert m.config_sources["config_sha256"] == "declared"
  assert m.config_sha256 == "fd4b10f2795e3d106d9452f6b36aba1bc573c1a3a846f8968ae209cd0e191ce9"
  assert m.config_sha256 != SOURCES["qwen3-8b"][2]
  assert m.config_sources["resolved_class"] == "declared:architectures"
  for field in (
    "hidden_size",
    "num_hidden_layers",
    "vocab_size",
    "num_attention_heads",
    "head_dim",
    "num_key_value_heads",
    "intermediate_size",
    "max_position_embeddings",
    "rope_theta",
    "activation",
    "norm_eps",
    "dtype",
  ):
    key = {"activation": "hidden_act", "norm_eps": "rms_norm_eps", "dtype": "torch_dtype"}.get(
      field, field
    )
    assert getattr(m, field) == data[key]
    assert m.config_sources[field] == f"declared:{key}"

  with torch.device("meta"), torch.no_grad():
    model = tf.Qwen3ForCausalLM(tf.Qwen3Config.from_dict(data)).eval().bfloat16()
    cache = model(input_ids=torch.ones((1, 13), dtype=torch.long), use_cache=True).cache
  assert m.resolved_class == type(model).__name__
  assert ir.summary.full_param_count == sum(p.numel() for p in model.parameters())
  assert (ir.outputs[0].name, ir.outputs[0].shape) == ("logits", [1, 1, data["vocab_size"]])
  kv = ir.summary.kv_cache
  assert kv is not None
  sizes = [(layer.keys.numel() + layer.values.numel()) // 13 for layer in cache.layers]
  assert kv.per_layer_elems_per_token == sizes == [2048] * 36
  assert kv.total_elems_per_token == sum(sizes) == 73_728
  assert kv.total_bytes_per_token == 147_456 and kv.fixed_state_bytes == 0

  data.pop("architectures")
  inferred = trace_model(data, seq_len=8, enrich=False).model
  assert inferred.architectures == [] and inferred.resolved_class == m.resolved_class
  assert inferred.config_sources["resolved_class"] == "inferred"


def test_vl_text_decode_matches_full_parent_cache() -> None:
  from llm_dag_tracer import trace_model

  raw = public_config("qwen2-5-vl-72b")
  with torch.device("meta"):
    parent = tf.Qwen2_5_VLForConditionalGeneration(tf.Qwen2_5_VLConfig.from_dict(raw.copy()))
    text = parent.model.language_model.eval().bfloat16()
  for length in (5, 13):
    with torch.device("meta"), torch.no_grad():
      out = text(input_ids=torch.ones((1, length), dtype=torch.long), use_cache=True)
    layers = out.cache.layers
    assert len(layers) == 80
    ir = trace_model(raw, component="text", mode="decode", cache_len=length, enrich=False)
    assert ir.model.resolved_class == type(text).__name__
    assert ir.outputs[0].name == "last_hidden_state"
    summary = ir.summary.kv_cache
    assert summary is not None
    sizes = [(layer.keys.numel() + layer.values.numel()) // length for layer in layers]
    assert summary.per_layer_elems_per_token == sizes == [2048] * 80
    assert summary.total_elems_per_token == sum(sizes)
    assert summary.fixed_state_bytes == 0
    assert sum(layer.keys.nbytes + layer.values.nbytes for layer in layers) == (
      summary.total_bytes_per_token * length
    )
    for mapping in ir.layer_folding.mappings:
      for index in mapping.original_layer_indices:
        for kind in ("key", "value"):
          cache = getattr(layers[index], kind + "s")
          name = f"{kind}_{mapping.traced_layer_idx}"
          past = next(t for t in ir.inputs if t.name == "past_" + name)
          present = next(t for t in ir.outputs if t.name == "present_" + name)
          assert past.shape == list(cache.shape) == [1, 8, length, 128]
          assert present.shape == [1, 8, length + 1, 128]
          assert past.dtype == present.dtype == "bfloat16" and cache.dtype == torch.bfloat16


def write_sentence_repo(root: Path, name: str, mode: str) -> None:
  """Pinned public backbone config, minimal declarative pipeline, no executable files."""
  data = public_config(name)
  (root / "config.json").write_text(json.dumps(data))
  write_pooling(root, mode, data["hidden_size"])


def write_pooling(root: Path, mode: str, width: int) -> None:
  modules = [
    {"idx": i, "path": f"{i}_{kind}" if i else "", "type": f"sentence_transformers.models.{kind}"}
    for i, kind in enumerate(("Transformer", "Pooling", "Normalize"))
  ]
  (root / "modules.json").write_text(json.dumps(modules))
  (root / "1_Pooling").mkdir()
  (root / "1_Pooling/config.json").write_text(
    json.dumps(
      {
        "word_embedding_dimension": width,
        "pooling_mode_lasttoken": mode == "lasttoken",
        "pooling_mode_cls_token": mode == "cls_token",
        "pooling_mode_mean_tokens": False,
      }
    )
  )


@pytest.mark.parametrize(
  "name,mode,cls,width",
  [
    ("qwen3-embedding-8b", "lasttoken", tf.Qwen3Model, 4096),
    ("bge-m3", "cls_token", tf.XLMRobertaModel, 1024),
  ],
)
def test_sentence_pipeline_and_config_only_scope(
  tmp_path: Path,
  name: str,
  mode: str,
  cls: type[tf.PreTrainedModel],
  width: int,
) -> None:
  from llm_dag_tracer import trace_model

  write_sentence_repo(tmp_path, name, mode)
  assert cls.config_class is not None
  with torch.device("meta"):
    model = cls(cls.config_class.from_dict(public_config(name)))
    model.tie_weights()
  ir = trace_model(tmp_path, seq_len=8, batch_size=2)
  assert ir.model.resolved_class == cls.__name__
  assert ir.summary.full_param_count == sum(p.numel() for p in model.parameters())
  assert [(o.name, o.shape) for o in ir.outputs] == [("sentence_embedding", [2, width])]
  assert mode in ir.model.config_sources["sentence_embedding"]
  assert ir.enrichment is not None
  assert {"modules.json", "1_Pooling/config.json"} <= set(ir.enrichment.files_loaded)
  assert any("checkpoint" in warning.lower() for warning in ir.trace.warnings)
  assert not any(w.fqn.endswith("lm_head.weight") for w in ir.weights)
  assert any("linalg_vector_norm" in node.op for node in ir.nodes)
  with pytest.raises(ValueError, match="decode"):
    trace_model(tmp_path, mode="decode")

  raw = trace_model(public_config(name), seq_len=8, enrich=False)
  assert raw.model.config_sources["resolved_class"] == "declared:architectures"
  assert "sentence_embedding" not in raw.model.config_sources
  if mode == "lasttoken":
    assert ir.model.config_sources["resolved_class"] == "declared:modules.json"
    assert ir.model.architectures == raw.model.architectures == ["Qwen3ForCausalLM"]
    assert ir.model.config_sha256 == raw.model.config_sha256
    assert ir.summary.full_param_count == 7_567_295_488
    assert ir.enrichment.safetensors is None and raw.enrichment is None
    assert raw.outputs[0].name == "logits" and raw.outputs[0].shape == [1, 8, 151665]
    assert raw.summary.full_param_count == 8_188_515_328
  else:
    assert raw.outputs[0].name == "last_hidden_state" and raw.outputs[0].shape == [1, 8, width]


def test_embedding_conflicts_and_incomplete_evidence(tmp_path: Path) -> None:
  from llm_dag_tracer import trace_model

  write_sentence_repo(tmp_path, "qwen3-embedding-8b", "lasttoken")
  index = tmp_path / "model.safetensors.index.json"
  index.write_text(json.dumps({"weight_map": {"lm_head.weight": "absent.safetensors"}}))
  ir = trace_model(tmp_path, seq_len=8)
  assert any("lm_head.weight" in warning for warning in ir.trace.warnings)
  ignored = trace_model(tmp_path, seq_len=8, enrich=False)
  assert ignored.outputs[0].name == "logits"
  assert any("modules.json" in msg for msg in ignored.trace.warnings)
  pooling = tmp_path / "1_Pooling/config.json"
  data = json.loads(pooling.read_text())
  pooling.write_text(json.dumps({**data, "word_embedding_dimension": 4095}))
  with pytest.raises(ValueError, match="word_embedding_dimension"):
    trace_model(tmp_path)
  pooling.write_text(json.dumps({**data, "pooling_mode_mean_tokens": True}))
  ir = trace_model(tmp_path)
  assert ir.outputs[0].name != "sentence_embedding"
  assert any("pooling" in msg.lower() for msg in ir.trace.warnings)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_last_token_pooling_with_left_right_and_empty_padding(dtype: torch.dtype) -> None:
  from llm_dag_tracer.meta_loader import _pool_sentence
  from llm_dag_tracer.repo_probe import SentencePooling

  states = torch.tensor([[[3, 4], [0, 2], [2, 0]]] * 3, dtype=dtype)
  mask = torch.tensor([[1, 1, 0], [0, 1, 1], [0, 0, 0]])
  assert torch.equal(
    _pool_sentence(states, mask, SentencePooling("cls_token", 2, False)), states[:, 0]
  )
  result = _pool_sentence(states, mask, SentencePooling("lasttoken", 2, True))
  assert torch.equal(result, torch.tensor([[0, 1], [1, 0], [0, 0]], dtype=dtype))


def test_config_evidence_is_content_based_and_excludes_location(tmp_path: Path) -> None:
  from llm_dag_tracer.meta_loader import prepare_meta_model

  data = public_config("qwen3-8b")
  data["_name_or_path"] = str(tmp_path)
  digest = prepare_meta_model(data).metadata.config_sha256
  assert digest is not None and len(digest) == 64
  del data["_name_or_path"]
  file = tmp_path / "config.json"
  file.write_text(json.dumps(data, indent=2, sort_keys=True))
  local = prepare_meta_model(file).metadata
  assert local.config_sha256 == digest
  assert local.config_sources["raw_config_sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
  assert "raw_config_sha256" not in prepare_meta_model(data).metadata.config_sources
  data["rms_norm_eps"] *= 2
  assert prepare_meta_model(data).metadata.config_sha256 != digest


def test_inline_revision_cannot_establish_capture(tmp_path: Path):
  from llm_dag_tracer.meta_loader import prepare_meta_model

  repo, revision, _ = SOURCES["qwen3-8b"]
  data = dict(public_config("qwen3-8b"), _name_or_path=repo, _commit_hash=revision)
  config = tf.Qwen3Config.from_dict(data.copy())
  config._commit_hash = revision
  path = tmp_path / "snapshots" / revision / "config.json"
  path.parent.mkdir(parents=True)
  path.write_text(json.dumps(data))
  for source in (data, path, config):
    assert prepare_meta_model(source).metadata.source_revision is None


def test_embedding_header_evidence_from_full_upstream_backbone(tmp_path: Path) -> None:
  from llm_dag_tracer import trace_model

  name = "qwen3-embedding-8b"
  write_sentence_repo(tmp_path, name, "lasttoken")
  with torch.device("meta"):
    backbone = tf.Qwen3Model(tf.Qwen3Config.from_dict(public_config(name)))
  header = {}
  offset = 0
  for key, param in backbone.named_parameters():
    end = offset + 2 * param.numel()
    header[key] = {"dtype": "BF16", "shape": list(param.shape), "data_offsets": [offset, end]}
    offset = end
  # Only the prefix and JSON header are needed for an offline shape inventory.
  raw = json.dumps(header).encode()
  (tmp_path / "model.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw)
  ir = trace_model(tmp_path, seq_len=8)
  assert ir.enrichment is not None and ir.enrichment.safetensors is not None
  checkpoint = ir.enrichment.safetensors
  assert ir.summary.full_param_count == checkpoint.total_params == 7_567_295_488
  assert not checkpoint.missing_traced_weights
  coverage = checkpoint.coverage
  assert coverage is not None
  assert coverage.expected == coverage.verified == len(header)
  assert coverage.verified_params == ir.summary.full_param_count
  assert not ir.trace.warnings


def test_full_checkpoint_coverage_includes_first_and_last_k() -> None:
  from llm_dag_tracer import trace_model
  from llm_dag_tracer.repo_probe import (
    _RawSafetensorsData,
    _RawTensorHeader,
    audit_safetensors_against_ir,
  )

  with torch.device("meta"):
    model = tf.Qwen3ForCausalLM(tf.Qwen3Config.from_dict(public_config("qwen3-8b")))
  tensors = {
    key: _RawTensorHeader("bfloat16", list(p.shape), 2 * p.numel(), "model.safetensors")
    for key, p in model.named_parameters()
  }
  raw = _RawSafetensorsData(
    sharded=False,
    num_shards=1,
    parsed_shards=1,
    all_shards_parsed=True,
    weight_map={},
    tensors=tensors,
    index_total_size=None,
    format_metadata={},
    files_loaded=[],
  )
  ir = trace_model(public_config("qwen3-8b"), seq_len=8, enrich=False)
  assert ir.layer_folding.traced_num_layers == 1
  audit = audit_safetensors_against_ir(raw, ir)
  full = audit.coverage
  assert full is not None
  assert full.expected == full.verified == len(tensors) == 399
  assert full.verified_params == 8_190_735_360
  digest = audit.header_sha256
  assert digest is not None and len(digest) == 64
  for idx in (0, 35):
    key = f"model.layers.{idx}.self_attn.k_proj.weight"
    original = tensors.pop(key)
    gap = audit_safetensors_against_ir(raw, ir).coverage
    assert gap is not None
    assert gap.missing == [key]
    assert gap.verified == full.verified - 1
    raw.weight_map[key] = "other.safetensors"
    raw.sharded, raw.num_shards, raw.all_shards_parsed = True, 2, False
    partial = audit_safetensors_against_ir(raw, ir).coverage
    assert partial is not None
    assert partial.index_only == 1
    assert not partial.missing
    assert partial.verified == gap.verified
    raw.weight_map.clear()
    raw.sharded, raw.num_shards, raw.all_shards_parsed = False, 1, True
    tensors[key] = _RawTensorHeader("bfloat16", [4096, 1024], original.nbytes, original.shard)
    changed = audit_safetensors_against_ir(raw, ir)
    assert changed.coverage is not None and changed.coverage.shape_mismatches == [key]
    assert changed.header_sha256 is not None and changed.header_sha256 != digest
    tensors[key] = original
    assert audit_safetensors_against_ir(raw, ir).coverage == full


def test_malformed_pooling_does_not_override_config(tmp_path: Path) -> None:
  from llm_dag_tracer import trace_model

  write_sentence_repo(tmp_path, "qwen3-embedding-8b", "lasttoken")
  path = tmp_path / "1_Pooling/config.json"
  data = json.loads(path.read_text())
  data["pooling_mode_mean_tokens"] = "true"
  path.write_text(json.dumps(data))
  ir = trace_model(tmp_path, seq_len=8)
  assert ir.outputs[0].name == "logits"
  assert any("pooling" in msg.lower() for msg in ir.trace.warnings)


def test_deepseek_router_buffers_are_not_parameters_or_scales() -> None:
  from llm_dag_tracer import trace_model

  cfg = tf.DeepseekV3Config()
  with torch.device("meta"):
    model = tf.DeepseekV3ForCausalLM(cfg)
    model.tie_weights()
  params = dict(model.named_parameters())
  buffers = dict(model.named_buffers())
  state = model.state_dict()
  persistent = {k: b for k, b in buffers.items() if k in state}
  assert all(k.endswith("gate.e_score_correction_bias") for k in persistent)
  assert len(persistent) == 58
  assert sum(b.numel() for b in persistent.values()) == 58 * 256
  ir = trace_model(cfg, seq_len=8, enrich=False)
  summary = ir.summary
  assert summary.full_param_count == sum(p.numel() for p in params.values()) == 671_026_404_352
  assert summary.full_param_bytes == sum(p.nbytes for p in params.values())
  assert summary.param_breakdown is not None
  assert summary.param_breakdown.total() == summary.full_param_count
  # Read the upstream module tree directly, including the two low-rank attention norms.
  layers = model.model.layers

  def size(module: torch.nn.Module, path: str) -> int:
    return sum(p.numel() for p in module.get_submodule(path).parameters())

  low_rank_norms = sum(
    size(layer, "self_attn.q_a_layernorm") + size(layer, "self_attn.kv_a_layernorm")
    for layer in layers
  )
  experts = layers[cfg.first_k_dense_replace :]
  assert summary.param_breakdown.model_dump() == {
    "embedding": size(model, "model.embed_tokens"),
    "attention_or_ssm": sum(size(layer, "self_attn") for layer in layers) - low_rank_norms,
    "dense_ffn": sum(size(layer, "mlp") for layer in layers[: cfg.first_k_dense_replace]),
    "moe_routed": sum(size(layer, "mlp.experts") for layer in experts),
    "moe_shared": sum(size(layer, "mlp.shared_experts") for layer in experts),
    "router": sum(size(layer, "mlp.gate") for layer in experts),
    "norm": size(model, "model.norm")
    + low_rank_norms
    + sum(
      size(layer, "input_layernorm") + size(layer, "post_attention_layernorm") for layer in layers
    ),
    "output_head": size(model, "lm_head"),
    "other": 0,
  }
  assert summary.buffers is not None
  assert summary.buffers.persistent_elements == 14_848
  assert summary.buffers.persistent_bytes == sum(b.nbytes for b in persistent.values())
  assert summary.buffers.non_persistent_elements == sum(
    b.numel() for n, b in buffers.items() if n not in state
  )
  assert summary.buffers.non_persistent_bytes == sum(
    b.nbytes for n, b in buffers.items() if n not in state
  )


@pytest.mark.parametrize("tied", [True, False])
def test_equal_shape_parameters_and_buffers_use_object_identity(tied: bool) -> None:
  from llm_dag_tracer import trace_nn_module

  class SharedModel(torch.nn.Module):
    def __init__(self) -> None:
      super().__init__()
      self.lm_head = torch.nn.Linear(8, 8, bias=False)
      self.embed_tokens = torch.nn.Embedding(8, 8)
      if tied:
        self.lm_head.weight = self.embed_tokens.weight
      bias = torch.zeros(8)
      self.register_buffer("scratch", bias, persistent=False)
      self.register_buffer("bias", bias if tied else torch.zeros(8))
      self.register_buffer("duplicate", self.get_buffer("bias"))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
      return self.lm_head(self.embed_tokens(ids)) + self.bias + self.scratch

  with torch.device("meta"):
    model = SharedModel()
    ids = torch.ones(1, 2, dtype=torch.long)
  assert model.lm_head.weight.data_ptr() == model.embed_tokens.weight.data_ptr() == 0
  ir = trace_nn_module(model, (ids,), model_id="identity", model_type="synthetic")
  assert (
    ir.summary.full_param_count
    == sum(p.numel() for p in model.parameters())
    == (64 if tied else 128)
  )
  assert ir.summary.param_breakdown is not None
  assert ir.summary.param_breakdown.embedding == 64
  assert ir.summary.param_breakdown.output_head == (0 if tied else 64)
  assert ir.summary.active_param_count_excl_embedding == (0 if tied else 64)
  assert ir.summary.active_param_count_incl_embedding == (64 if tied else 128)
  assert ir.summary.buffers is not None
  assert ir.summary.buffers.persistent_elements == 8
  assert ir.summary.buffers.non_persistent_elements == (0 if tied else 8)


@pytest.mark.parametrize("history,before,after", [(11, 3, 3), (12, 3, 4), (13, 4, 4)])
def test_qwen4_grouped_decode(history, before, after):
  from generative_cohort import check_cache_step

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.semantics import _Paths

  cfg = public_config("qwen4-35b-a3b")
  graph = trace_model(
    cfg, component="text", mode="decode", batch_size=2, cache_len=history, enrich=False
  )
  ports = {s.name: s for s in graph.inputs + graph.outputs}
  for prefix, groups in (("past", before), ("present", after)):
    assert ports[f"{prefix}_indexer_2"].shape == [2, groups, 128]
    assert ports[f"{prefix}_compression_tail_2"].shape == [2, 4, 256]
    assert ports[f"{prefix}_conv_1_1"].shape == [2, 8192, 9]
    assert ports[f"{prefix}_conv_1_2"].shape == [2, 2]
    assert ports[f"{prefix}_conv_1_2"].dtype == "int64"
  with torch.device("meta"):
    text = tf.Qwen4MoeConfig.from_dict(cfg).text_config
    assert isinstance(text, tf.Qwen4MoeTextConfig)
    model = tf.Qwen4MoeForCausalLM(text)
  assert verify.qwen4_hybrid_paths(model, graph) == {
    "indexed_layers": 10,
    "ple_layers": 1,
    "expert_layers": 40,
    "expert_projection_macs": 40 * 2 * 3 * 2048 * 512 * 9,
  }
  assert check_cache_step(model, graph) == {
    "layers": 40,
    "fixed_state_bytes": 65_048_592,
    "total_bytes_per_token": 21_120,
  }
  paths = _Paths(graph)
  (sdpa,) = [n for n in graph.nodes if n.op == "aten.scaled_dot_product_attention.default"]
  (top,) = [n for n in graph.nodes if n.op == "aten.topk.default" and "/indexer" in n.namespace]
  assert top.id in paths.ancestors(sdpa, set())
  assert top.inputs[0].shape[-1] == after
  sources = {n.label: n for n in graph.nodes if n.kind in ("input", "output")}
  for slot in ("indexer_2", "compression_tail_2", "conv_1_1", "conv_1_2"):
    prev = sources["past_" + slot]
    assert prev.id in paths.ancestors(sources["present_" + slot], set())
    assert prev.id in paths.ancestors(top, set())
  trace: dict = {
    "mode": "decode",
    "batch_size": 2,
    "seq_len": 1,
    "cache_len": history,
    "folded": True,
    "dtype": "bfloat16",
  }
  assert graph.summary.kv_cache
  trace["cache"] = graph.summary.kv_cache.model_dump()
  for side in ("inputs", "outputs"):
    trace[side] = [t.model_dump(include={"name", "dtype", "shape"}) for t in getattr(graph, side)]
  owners = {
    i: m.traced_layer_idx for m in graph.layer_folding.mappings for i in m.original_layer_indices
  }
  assert text.layer_types
  layers = [
    {"index": i, "stack": "layers", "type": k, "representative": owners[i]}
    for i, k in enumerate(text.layer_types)
  ]
  doc = {
    "components": [
      {"id": "text", "model_type": "qwen4_moe_text", "layers": layers, "traces": [trace]}
    ],
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "graph"}]}},
  }

  def cache():
    return {
      r["field"]: r["status"]
      for r in verify.compare_config(cfg, doc, "text")
      if r["field"].startswith("cache_")
    }

  assert cache() == dict.fromkeys(("cache_input", "cache_output", "cache_storage"), "match")
  cfg["text_config"]["ple_layer_ids"] = [1]
  assert cache()["cache_input"] == "mismatch"
  cfg["text_config"]["ple_layer_ids"] = [2]
  ratio = cfg["text_config"].pop("indexer_compress_ratio")
  assert cache()["cache_storage"] == "unknown"
  cfg["text_config"]["indexer_compress_ratio"] = ratio
  cfg["text_config"]["indexer_head_dim"] += 1
  with pytest.raises(ValueError, match="indexer geometry"):
    cache()
  cfg["text_config"]["indexer_head_dim"] -= 1
  trace["inputs"].pop()
  assert cache()["cache_input"] == "unknown"
  trace["outputs"][-2]["shape"][1] += 1
  assert cache()["cache_output"] == "mismatch"
  trace["cache"]["fixed_state_bytes"] -= 20480
  assert cache()["cache_storage"] == "mismatch"
  if history == 12:
    ports["present_indexer_2"].shape[1] -= 1
    with pytest.raises(ValueError, match="present_indexer_2"):
      check_cache_step(model, graph)
  elif history == 13:
    graph.inputs.remove(ports["past_compression_tail_2"])
    with pytest.raises(ValueError, match="past_compression_tail_2"):
      check_cache_step(model, graph)
  else:
    ports["past_conv_1_2"].dtype = "bfloat16"
    with pytest.raises(ValueError, match="past_conv_1_2"):
      check_cache_step(model, graph)


@pytest.mark.parametrize("history", [0, 12, 13])
def test_qwen4_hybrid_paths(history, monkeypatch):
  from test_semantics import find, parent, rewire

  from llm_dag_tracer import trace_model, verify

  raw = public_config("qwen4-35b-a3b")
  graph = trace_model(
    raw,
    component="text",
    mode="decode" if history else "prefill",
    batch_size=1,
    seq_len=1 if history else 8,
    cache_len=history,
    enrich=False,
  )
  with torch.device("meta"):
    text = tf.Qwen4MoeConfig.from_dict(raw).text_config
    assert isinstance(text, tf.Qwen4MoeTextConfig)
    model = tf.Qwen4MoeForCausalLM(text)

  def check():
    return verify.qwen4_hybrid_paths(model, graph)

  expected = {
    "indexed_layers": 10,
    "ple_layers": 1,
    "expert_layers": 40,
    "expert_projection_macs": 40 * (1 if history else 8) * 3 * 2048 * 512 * 9,
  }
  assert check() == expected

  def op(scope, name):
    return next(n for n in graph.nodes if n.namespace.endswith(scope) and n.op == "aten." + name)

  def reject(node, key, wrong):
    with monkeypatch.context() as patch:
      patch.setattr(node, key, wrong)
      with pytest.raises(ValueError, match="Qwen4"):
        check()

  def swap(node, port, replacement):
    original = parent(graph, node, port)
    index = node.inputs[port].source_output_index
    rewire(graph, node, port, replacement)
    with pytest.raises(ValueError, match="Qwen4"):
      check()
    rewire(graph, node, port, original, index)

  reject(model.get_submodule("model.layers.39.mlp.gate"), "top_k", 2)
  indexer = model.get_submodule("model.layers.39.self_attn.indexer")
  reject(indexer, "layer_idx", 3)
  reject(getattr(indexer, "selector", indexer), "token_budget", 4)
  reject(model.config, "ple_layer_ids", [])
  reject(op("/ple", "sigmoid.default"), "op", "aten.neg.default")
  reject(op("/ple", "conv1d.default"), "attrs", {})
  reject(op("/ple/ple_embedding", "remainder.Tensor"), "op", "aten.mul.Tensor")
  reject(op("/mlp/shared_expert/act_fn", "silu.default"), "op", "aten.neg.default")
  reject(op("/mlp/experts", "bmm.default"), "flops", 0)
  reject(op("/mlp/experts", "bmm.default"), "repeat_count", 1)
  reject(op("/indexer", "select.int"), "attrs", {"arg_1": "2", "arg_2": "1"})
  for i in range(3):
    reject(op(f"layers.{i}/mlp/gate", "topk.default"), "attrs", {"arg_1": "2"})
  # These all have the right shape and dtype, including the stale outputs below.
  other = parent(graph, find(graph, "layers.0.mlp.shared_expert_gate.weight"))
  swap(find(graph, "layers.1.mlp.shared_expert_gate.weight"), 0, other)
  swap(find(graph, "layers.2.mlp.shared_expert.gate_proj.weight"), 0, other)
  swap(find(graph, "layers.1.ple.value_proj.weight"), 0, find(graph, "model.embed_tokens.weight"))
  swap(
    find(graph, "indexer.index_qk_proj.weight"), 0, op("layers.0/mlp_hyper_connection", "mean.dim")
  )
  swap(op("layers.2/mlp", "add.Tensor"), 0, parent(graph, op("layers.1/mlp", "add.Tensor")))
  bigram, trigram = [
    n
    for n in graph.nodes
    if n.namespace.endswith("/ple_embedding") and n.op == "aten.remainder.Tensor"
  ]
  swap(trigram, 0, parent(graph, bigram))
  reject(
    op("/indexer", "split_with_sizes.default"), "attrs", {"arg_1": "[128, 512]", "arg_2": "-1"}
  )
  reject(op("/ple", "squeeze.dim"), "attrs", {"arg_1": "0"})
  edge = next(e for e in graph.edges if e.dst_node == op("/ple", "sigmoid.default").id)
  reject(graph, "edges", [e for e in graph.edges if e is not edge])
  if history:
    ports = {n.label: n for n in graph.nodes if n.kind in ("input", "output")}
    for name in ("conv_1_1", "conv_1_2", "compression_tail_2", "indexer_2"):
      if history == 12 and name == "indexer_2":
        swap(ports["present_" + name], 0, parent(graph, op("/indexer", "index_put_.default")))
      else:
        swap(ports["present_" + name], 0, ports["past_" + name])
    reject(op("/indexer", "index_put_.default"), "attrs", {"arg_3": "True"})
    reject(op("/indexer", "sub.Tensor"), "op", "aten.add.Tensor")
    reject(graph, "outputs", [t for t in graph.outputs if t.name != "present_conv_1_2"])
  assert check() == expected


def test_qwen4_active_experts_and_sparse_lookup_scope() -> None:
  from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

  from llm_dag_tracer import trace_model

  data = public_config("qwen4-35b-a3b")
  with torch.device("meta"):
    text = tf.Qwen4MoeConfig.from_dict(data).text_config
    assert isinstance(text, tf.Qwen4MoeTextConfig)
    model = tf.Qwen4MoeForCausalLM(text)
  layers = model.model.layers
  lookup = model.get_parameter("model.layers.1.ple.ple_embedding.ngram_embedding.weight")
  assert tuple(lookup.shape) == (160_003_584, 128)
  tokens = model.get_parameter("model.embed_tokens.weight")
  assert model.lm_head.weight is not tokens
  assert model.lm_head.weight.numel() == tokens.numel() == 508_559_360
  inactive = shared = 0
  for index, layer in enumerate(layers):
    assert isinstance(layer, Qwen4MoeTextDecoderLayer)
    assert (layer.ple is not None) == (index == 1)
    mlp = layer.mlp
    assert mlp.gate.top_k == 8
    assert mlp.experts.down_proj.shape == (256, 2048, 512)
    assert mlp.shared_expert.down_proj.weight.shape == (2048, 512)
    for p in mlp.experts.parameters():
      assert p.shape[0] == 256
      inactive += p[mlp.gate.top_k :].numel()
    shared += sum(p.numel() for p in mlp.shared_expert.parameters())
    shared += mlp.shared_expert_gate.weight.numel()

  ir = trace_model(data, component="text", seq_len=8, enrich=False)
  s = ir.summary
  assert s.full_param_count == sum(p.numel() for p in model.parameters()) == 55_518_065_792
  assert s.param_breakdown is not None
  assert s.param_breakdown.moe_shared == shared == 125_911_040
  assert s.param_breakdown.moe_routed == 32_212_254_720
  assert s.param_breakdown.router == 20_971_520
  assert s.param_breakdown.embedding == lookup.numel() + tokens.numel()
  assert s.active_param_count_incl_embedding is not None and s.sparse_ple_params is not None
  assert s.active_param_count_incl_embedding == s.full_param_count - inactive == 24_312_444_032
  assert s.active_param_count_excl_embedding == 3_323_425_920
  assert s.sparse_ple_params == lookup.numel() == 20_480_458_752
  assert s.active_param_count_incl_embedding - s.sparse_ple_params == 3_831_985_280


@pytest.mark.parametrize(
  "cls,kind,options",
  [
    (tf.Qwen3ForCausalLM, "standard_kv", {"num_key_value_heads": 2, "head_dim": 16}),
    (
      tf.DeepseekV3ForCausalLM,
      "mla_compressed",
      {
        "num_key_value_heads": 4,
        "first_k_dense_replace": 4,
        "kv_lora_rank": 16,
        "q_lora_rank": 32,
        "qk_rope_head_dim": 8,
        "qk_nope_head_dim": 16,
        "v_head_dim": 16,
      },
    ),
    (
      tf.MambaForCausalLM,
      "linear_state",
      {"state_size": 8, "expand": 2, "conv_kernel": 4},
    ),
    (
      tf.Mamba2ForCausalLM,
      "linear_state",
      {"state_size": 16, "num_heads": 4, "head_dim": 32, "n_groups": 2, "chunk_size": 16},
    ),
    (
      tf.Qwen3_5ForCausalLM,
      "hybrid",
      {
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "layer_types": ["linear_attention", "full_attention"] * 2,
      },
    ),
  ],
)
def test_decode_inputs_match_upstream_cache_growth(cls, kind, options) -> None:
  from llm_dag_tracer import trace_model

  cfg = cls.config_class(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    vocab_size=128,
    dtype="bfloat16",
    **options,
  )
  with torch.device("meta"):
    model = cls(cfg).eval().bfloat16()
  total = sum(p.numel() for p in model.parameters())
  embedding = model.get_input_embeddings().weight.numel()
  sizes = []
  for length in (5, 13):
    with torch.device("meta"), torch.no_grad():
      cache = model(input_ids=torch.ones((1, length), dtype=torch.long), use_cache=True).cache
    expected = {}
    per_layer = []
    fixed = 0
    for i, layer in enumerate(cache.layers):
      if hasattr(layer, "keys"):
        k, v = ("kv_latent", "k_rope") if kind == "mla_compressed" else ("key", "value")
        expected[f"past_{k}_{i}"] = layer.keys
        expected[f"past_{v}_{i}"] = layer.values
        per_layer.append((layer.keys.numel() + layer.values.numel()) // length)
      else:
        conv, recurrent = layer.conv_states[0], layer.recurrent_states[0]
        expected[f"past_conv_{i}"] = conv
        expected[f"past_recurrent_{i}"] = recurrent
        fixed += conv.nbytes + recurrent.nbytes
        per_layer.append(0)
    sizes.append(sum(t.nbytes for t in expected.values()))
    ir = trace_model(cfg, mode="decode", cache_len=length, fold_layers=False, enrich=False)
    assert ir.summary.full_param_count == total
    assert ir.summary.active_param_count_incl_embedding == total
    assert ir.summary.active_param_count_excl_embedding == total - embedding
    assert [(x.name, x.shape, x.dtype) for x in ir.inputs if x.name.startswith("past_")] == [
      (name, list(t.shape), str(t.dtype).removeprefix("torch.")) for name, t in expected.items()
    ]
    summary = ir.summary.kv_cache
    assert summary is not None
    present = {state.name: state for state in ir.outputs}
    for name, source in expected.items():
      if name.startswith(("past_conv_", "past_recurrent_")):
        state = present[name.replace("past_", "present_")]
        assert (state.shape, state.dtype) == (list(source.shape), str(source.dtype).split(".")[-1])
    assert summary.cache_kind == kind
    assert summary.per_layer_elems_per_token == per_layer
    assert summary.total_elems_per_token == sum(per_layer)
    assert summary.fixed_state_bytes == fixed
    assert sizes[-1] == fixed + length * summary.total_bytes_per_token
  folded = trace_model(cfg, mode="decode", cache_len=13, fold_layers=True, enrich=False)
  assert (
    folded.summary.full_param_count == folded.summary.active_param_count_incl_embedding == total
  )
  assert folded.summary.active_param_count_excl_embedding == total - embedding
  assert folded.summary.kv_cache == summary
  assert sizes[1] - sizes[0] == 8 * summary.total_bytes_per_token
  if kind in ("standard_kv", "mla_compressed"):
    names = ("key", "value") if kind == "standard_kv" else ("kv_latent", "k_rope")
    for length, batch, dtype, fold in [
      (1, 2, torch.float32, False),
      (5, 2, torch.float32, True),
      (13, 1, torch.bfloat16, True),
    ]:
      with torch.device("meta"), torch.no_grad():
        model.to(dtype=dtype)
        ids = torch.ones((batch, length), dtype=torch.long)
        cache = model(input_ids=ids, use_cache=True).cache
        pairs = [(layer.keys, layer.values) for layer in cache.layers]
        step = model(input_ids=ids[:, :1], cache=cache, use_cache=True).cache
      graph = trace_model(
        cfg,
        mode="decode",
        cache_len=length,
        batch_size=batch,
        dtype=str(dtype).split(".")[-1],
        fold_layers=fold,
        enrich=False,
      )
      measured = graph.summary.kv_cache
      assert measured is not None and measured.cache_kind == kind
      assert measured.total_bytes_per_token == summary.total_bytes_per_token * dtype.itemsize // 2
      past = {x.name: x for x in graph.inputs if x.name.startswith("past_")}
      present = {x.name: x for x in graph.outputs if x.name.startswith("present_")}
      assert len(past) == len(present) == (2 if fold else 8)
      for i, (pair, layer) in enumerate(zip(pairs, step.layers, strict=True)):
        delta = 0
        for name, before, after in zip(names, pair, (layer.keys, layer.values), strict=True):
          for specs, prefix, ref in ((past, "past", before), (present, "present", after)):
            spec = specs[f"{prefix}_{name}_{0 if fold else i}"]
            assert (spec.shape, spec.dtype) == (list(ref.shape), str(ref.dtype).split(".")[-1])
          delta += after.nbytes - before.nbytes
        assert delta == batch * measured.per_layer_elems_per_token[i] * dtype.itemsize
  if kind == "hybrid":
    assert per_layer == [0, 64, 0, 64] and fixed == 5_632
    assert [m.original_layer_indices for m in folded.layer_folding.mappings] == [[0, 2], [1, 3]]
    cfg.layer_types[1] = "linear_attention"
    with torch.device("meta"):
      uneven = cls(cfg).eval().bfloat16()
    graph = trace_model(cfg, mode="decode", cache_len=7, enrich=False)
    assert graph.summary.full_param_count == sum(p.numel() for p in uneven.parameters())
    assert graph.summary.active_param_count_incl_embedding == graph.summary.full_param_count
    assert graph.summary.kv_cache is not None
    assert graph.summary.kv_cache.fixed_state_bytes == 3 * fixed // 2
    assert graph.summary.kv_cache.per_layer_elems_per_token == [0, 0, 0, 64]


@pytest.mark.parametrize("field,value", [("state_size", 0), ("n_groups", 3), ("conv_kernel", 0)])
def test_invalid_mamba2_state_geometry(field, value):
  from llm_dag_tracer.meta_loader import load_config, plan_layer_folding

  cfg = tf.Mamba2Config(hidden_size=64, num_heads=4, head_dim=32, n_groups=2)
  setattr(cfg, field, value)
  with pytest.raises(ValueError, match=field):
    load_config({"model_type": "mamba2", field: value})
  for fold in (True, False):
    with pytest.raises(ValueError, match=field):
      plan_layer_folding(cfg, fold)


def test_uneven_expert_inventory_has_unknown_activity() -> None:
  from llm_dag_tracer.schema import ParamBreakdown
  from llm_dag_tracer.tracer import _compute_active_param_counts

  assert _compute_active_param_counts(9, ParamBreakdown(moe_routed=9), 4, 2) == (None, None)
  assert _compute_active_param_counts(8, ParamBreakdown(moe_routed=8), 4, 2) == (4, 4)


def test_unfolded_auxiliary_buffers_are_counted_once() -> None:
  from llm_dag_tracer.meta_loader import (
    compute_buffer_stats,
    compute_param_stats,
    plan_layer_folding,
  )

  _, folding = plan_layer_folding(tf.Qwen3Config(num_hidden_layers=3))
  with torch.device("meta"):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.BatchNorm1d(2)])
    model.aux = torch.nn.Module()
    model.aux.layers = torch.nn.ModuleList([torch.nn.BatchNorm1d(2) for _ in range(3)])
  assert compute_param_stats(model, folding)[2] == 6 * 4
  stats = compute_buffer_stats(model, folding)
  assert stats.persistent_elements == 6 * 5
  assert stats.persistent_bytes == 6 * (4 * 4 + 8)


@pytest.mark.parametrize(
  "cls,overrides,groups",
  [
    (tf.Qwen2ForCausalLM, {"num_key_value_heads": 2}, [[0, 1, 2, 3, 4, 5]]),
    (
      tf.Qwen3MoeForCausalLM,
      {
        "num_key_value_heads": 2,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "mlp_only_layers": [0, 2, 5],
      },
      [[0, 2, 5], [1, 3, 4]],
    ),
    (
      tf.Qwen3MoeForCausalLM,
      {
        "num_key_value_heads": 2,
        "num_experts": 1,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 32,
        "decoder_sparse_step": 2,
        "tie_word_embeddings": True,
      },
      [[0, 2, 4], [1, 3, 5]],
    ),
    (
      tf.Qwen3MoeForCausalLM,
      {
        "num_key_value_heads": 2,
        "num_experts": 4,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 32,
        "decoder_sparse_step": 2,
        "mlp_only_layers": [3],
        "mlp_layer_types": ["dense"] * 6,
        "first_k_dense_replace": 4,
        "tie_word_embeddings": True,
      },
      [[0, 2, 3, 4], [1, 5]],
    ),
    (
      tf.Gemma3ForCausalLM,
      {
        "num_key_value_heads": 2,
        "head_dim": 16,
        "layer_types": ["sliding_attention", "full_attention"] * 3,
      },
      [[0, 2, 4], [1, 3, 5]],
    ),
    (
      tf.AlbertForMaskedLM,
      {"num_hidden_groups": 2, "embedding_size": 32},
      [[0], [1], [2], [3], [4], [5]],
    ),
    (tf.EsmForMaskedLM, {"pad_token_id": 1, "mask_token_id": 32}, [[0, 1, 2, 3, 4, 5]]),
  ],
)
def test_folded_inventory_matches_every_upstream_layer(
  cls: type[tf.PreTrainedModel], overrides: dict, groups: list[list[int]]
) -> None:
  from llm_dag_tracer.meta_loader import prepare_meta_model

  assert cls.config_class is not None
  cfg = cls.config_class.from_dict(
    {
      "architectures": [cls.__name__],
      "hidden_size": 64,
      "intermediate_size": 128,
      "vocab_size": 128,
      "num_attention_heads": 4,
      "num_hidden_layers": 6,
      **overrides,
    }
  )
  assert cfg.num_hidden_layers == 6 and cfg.hidden_size == 64
  with torch.device("meta"):
    upstream = cls(cfg)
    upstream.tie_weights()
  expected = {n: (p.shape, p.dtype) for n, p in upstream.named_parameters()}
  for fold in (False, True):
    prepared = prepare_meta_model(cfg, fold_layers=fold)
    mappings = prepared.folding.mappings
    indices = groups if fold else [[i] for i in range(6)]
    assert prepared.folding.folded == (len(indices) < 6)
    assert [m.traced_layer_idx for m in mappings] == list(range(len(indices)))
    assert [m.original_layer_indices for m in mappings] == indices
    assert [m.repeat_count for m in mappings] == list(map(len, indices))
    assert sorted(i for m in mappings for i in m.original_layer_indices) == list(range(6))

    # Expand names using each upstream class's own module path, independent of tracer lookups.
    actual = {}
    for name, param in prepared.wrapper.get_submodule("m").named_parameters():
      parts = name.split(".")
      if parts[:2] == ["model", "layers"] or parts[:3] == ["esm", "encoder", "layer"]:
        pos = 2 if parts[0] == "model" else 3
        for original in indices[int(parts[pos])]:
          parts[pos] = str(original)
          actual[".".join(parts)] = (param.shape, param.dtype)
      else:
        actual[name] = (param.shape, param.dtype)
    assert actual == expected
    assert prepared.full_param_count == sum(p.numel() for p in upstream.parameters())
    assert prepared.full_param_bytes == sum(p.nbytes for p in upstream.parameters())
    if cls is tf.Qwen3MoeForCausalLM:
      model = prepared.wrapper.get_submodule("m")
      embedding = model.get_parameter("model.embed_tokens.weight")
      assert (embedding is model.get_parameter("lm_head.weight")) == cfg.tie_word_embeddings
      state = upstream.state_dict()
      buffers = dict(upstream.named_buffers())
      assert prepared.buffers is not None
      for kind in ("persistent", "non_persistent"):
        selected = [b for k, b in buffers.items() if (k in state) == (kind == "persistent")]
        assert getattr(prepared.buffers, kind + "_elements") == sum(b.numel() for b in selected)
        assert getattr(prepared.buffers, kind + "_bytes") == sum(b.nbytes for b in selected)


@pytest.mark.parametrize(
  "name,cls,unique,shared,output,width",
  [
    ("bart-base", tf.BartModel, 139_420_416, 38_603_520, "last_hidden_state", 768),
    ("t5-small", tf.T5ForConditionalGeneration, 60_506_624, 16_449_536, "logits", 32_128),
    ("mt5-small", tf.MT5ForConditionalGeneration, 172_119_424, 128_057_344, "logits", 250_112),
    (
      "long-t5-local-base",
      tf.LongT5ForConditionalGeneration,
      222_903_552,
      24_674_304,
      "logits",
      32_128,
    ),
    ("umt5-small", tf.UMT5ForConditionalGeneration, 175_333_376, 131_268_608, "logits", 256_384),
  ],
)
def test_shared_seq2seq_inventory(name, cls, unique, shared, output, width) -> None:
  from llm_dag_tracer import to_model_explorer_collection, trace_components

  raw = public_config(name)
  with torch.device("meta"), torch.no_grad():
    # BART's SDPA fast path reads mask values, unavailable on meta.
    cfg = cls.config_class.from_dict(raw.copy())
    cfg._attn_implementation = "eager"
    model = cls(cfg).eval()
    model.tie_weights()
    ids = torch.ones((1, 8), dtype=torch.long)
    result = model(input_ids=ids, decoder_input_ids=ids)
    assert tuple(result[output].shape) == (1, 8, width)
  assert model.get_encoder().embed_tokens.weight is model.get_decoder().embed_tokens.weight
  assert sum(p.numel() for p in model.parameters()) == unique
  enc_count = sum(p.numel() for p in model.get_encoder().parameters())
  dec_count = sum(p.numel() for p in model.get_decoder().parameters())
  names = sorted(
    n
    for n, p in model.named_parameters(remove_duplicate=False)
    if p is model.get_encoder().embed_tokens.weight
  )
  if name == "umt5-small":
    # Exercise the original declaration, including its missing family.
    assert "model_type" not in raw
  if name in T5_VARIANTS:
    assert raw["tie_word_embeddings"] is False
    assert model.lm_head.weight is model.get_encoder().embed_tokens.weight
  for fold in (True, False):
    enc, dec = trace_components(raw, seq_len=8, fold_layers=fold, enrich=False)
    assert enc.model.resolved_class == (
      cls.__name__.replace("ForConditionalGeneration", "EncoderModel")
      if cls is not tf.BartModel
      else type(model.get_encoder()).__name__
    )
    assert [(o.name, o.shape) for o in enc.outputs] == [
      ("last_hidden_state", list(result.encoder_last_hidden_state.shape))
    ]
    assert dec.model.resolved_class == cls.__name__
    assert {o.name: o.shape for o in dec.outputs} == {output: [1, 8, width]}
    assert enc.summary.full_param_count == enc_count
    assert dec.summary.full_param_count == dec_count
    assert enc.summary.seq2seq_params is None
    counts = dec.summary.seq2seq_params
    assert counts is not None
    assert counts.encoder == enc_count
    assert counts.decoder == dec_count
    assert counts.shared == shared
    assert counts.shared_names == names
    assert counts.parent_only == 0
    assert counts.unique == unique == enc_count + dec_count - shared
    attributes = to_model_explorer_collection([enc, dec])["graphs"]
    assert "parent_unique_params" not in attributes[0]["groupNodeAttributes"][""]
    assert attributes[1]["groupNodeAttributes"][""]["parent_unique_params"] == str(unique)


def test_legacy_umt5_requires_one_builtin_generation_class():
  from llm_dag_tracer.meta_loader import load_config, load_config_json

  raw = public_config("umt5-small")
  expected = tf.UMT5Config.from_dict(raw.copy()).to_dict()
  for cfg, _ in (
    load_config(raw),
    load_config_json(json.dumps(raw)),
    load_config(FIXTURES / "umt5-small.json"),
  ):
    actual = cfg.to_dict()
    actual["_name_or_path"] = expected["_name_or_path"]
    assert actual == expected
  assert "model_type" not in raw
  for change in (
    {"model_type": None},
    {"architectures": ["UMT5ForConditionalGeneration", "MT5ForConditionalGeneration"]},
    {"architectures": ["T5ForConditionalGeneration"]},
    {"is_encoder_decoder": False},
    {"auto_map": {"AutoConfig": "custom.Remote"}},
    {"configuration_files": ["other.json"]},
  ):
    with pytest.raises(ValueError, match="model_type"):
      load_config(dict(raw, **change))


@pytest.mark.parametrize("cls", [tf.MT5Model, tf.LongT5Model, tf.UMT5Model])
def test_t5_variant_decoder_requires_the_declared_parent(cls):
  from llm_dag_tracer import trace_model
  from llm_dag_tracer.meta_loader import prepare_meta_model

  cfg = cls.config_class(
    architectures=[cls.__name__],
    d_model=32,
    d_kv=8,
    d_ff=64,
    num_layers=3,
    num_decoder_layers=2,
    num_heads=4,
    vocab_size=96,
  )
  with torch.device("meta"):
    parent = cls(cfg)
  graph = trace_model(cfg, component="decoder", seq_len=8, enrich=False)
  assert graph.model.resolved_class == cls.__name__
  assert [(t.name, t.shape) for t in graph.outputs] == [("last_hidden_state", [1, 8, 32])]
  assert graph.summary.seq2seq_params is not None
  assert graph.summary.seq2seq_params.unique == sum(p.numel() for p in parent.parameters())
  cfg.architectures = ["T5ForConditionalGeneration"]
  with pytest.raises(ValueError, match="T5ForConditionalGeneration"):
    prepare_meta_model(cfg, component="decoder")


def test_untied_seq2seq_parent_keeps_unused_and_equal_shape_weights() -> None:
  from llm_dag_tracer import extract_bundle

  raw = public_config("bart-base")
  raw.update(tie_word_embeddings=False, architectures=["BartForConditionalGeneration"])
  with torch.device("meta"):
    model = tf.BartForConditionalGeneration(tf.BartConfig.from_dict(raw.copy()))
    model.tie_weights()
  shared = model.get_parameter("model.shared.weight")
  weights = [
    shared,
    model.get_encoder().get_parameter("embed_tokens.weight"),
    model.get_decoder().get_parameter("embed_tokens.weight"),
    model.lm_head.weight,
  ]
  assert len({id(w) for w in weights}) == 4
  assert len({w.shape for w in weights}) == 1
  unique = sum(p.numel() for p in model.parameters())
  bundle = extract_bundle(
    raw,
    modes=("prefill", "decode"),
    component="decoder",
    seq_len=8,
    enrich=False,
    include_model_explorer=False,
  )
  summaries = [json.loads(ir)["summary"] for ir in bundle["irs_json"]]
  assert len(summaries) == 2
  for summary in summaries:
    counts = summary["seq2seq_params"]
    assert counts["shared"] == 0 and counts["shared_names"] == []
    assert counts["parent_only"] == shared.numel()
    assert counts["decoder"] == summary["full_param_count"]
    assert counts["unique"] == unique == 255_230_976
    assert summary["param_breakdown"]["output_head"] == model.lm_head.weight.numel()


def test_untied_t5_encoder_excludes_parent_only_embedding() -> None:
  from llm_dag_tracer import trace_components

  cfg = tf.T5Config.from_dict(public_config("t5-small"))
  # T5's config constructor interprets a raw false as a decoder scaling flag.
  cfg.tie_word_embeddings = False
  with torch.device("meta"):
    parent = tf.T5ForConditionalGeneration(cfg)
    parent.tie_weights()
  enc, dec = trace_components(cfg, seq_len=8, enrich=False)
  counts = dec.summary.seq2seq_params
  assert counts is not None
  assert counts.shared == 0
  assert counts.parent_only == parent.shared.weight.numel()
  assert counts.encoder == sum(p.numel() for p in parent.get_encoder().parameters())
  assert enc.summary.full_param_count == counts.encoder
  assert counts.unique == sum(p.numel() for p in parent.parameters())


def test_bart_unsupported_decoder_declaration_fails() -> None:
  from llm_dag_tracer.meta_loader import prepare_meta_model

  raw = public_config("bart-base")
  raw["architectures"] = ["BartForSequenceClassification"]
  with pytest.raises(ValueError, match="BartForSequenceClassification"):
    prepare_meta_model(raw, component="decoder")


GEMMA3_CONTROL = {
  "architectures": ["Gemma3ForConditionalGeneration"],
  "model_type": "gemma3",
  "text_config": {
    "hidden_size": 5376,
    "intermediate_size": 21504,
    "head_dim": 128,
    "num_hidden_layers": 62,
    "num_attention_heads": 32,
    "num_key_value_heads": 16,
  },
  "vision_config": {
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "image_size": 896,
    "num_hidden_layers": 27,
    "num_attention_heads": 16,
    "patch_size": 14,
    "vision_use_head": False,
  },
}


SCOUT_CONTROL = {
  "architectures": ["Llama4ForConditionalGeneration"],
  "model_type": "llama4",
  "text_config": {
    "vocab_size": 202048,
    "hidden_size": 5120,
    "num_hidden_layers": 48,
    "intermediate_size": 8192,
    "intermediate_size_mlp": 16384,
    "num_local_experts": 16,
  },
  "vision_config": {"hidden_size": 1408, "vision_output_dim": 4096, "image_size": 336},
}


# Shape-only reproductions of the Gemma 3 27B and Llama 4 Scout configurations.
# All four references use full-depth parent modules, including unexecuted branches.
@pytest.mark.parametrize(
  "cls,source,paths,excluded,total",
  [
    (
      tf.Gemma3ForConditionalGeneration,
      GEMMA3_CONTROL,
      {"text": ("model.", "model.language_model."), "vision": ("", "model.vision_tower.")},
      {"model.multi_modal_projector": 6_194_304},
      27_432_406_640,
    ),
    (
      tf.Llama4ForConditionalGeneration,
      SCOUT_CONTROL,
      {"text": ("", "language_model."), "vision": ("", "vision_model.")},
      {"multi_modal_projector": 20_971_520},
      108_641_793_536,
    ),
    (
      tf.Qwen2_5_VLForConditionalGeneration,
      "qwen2-5-vl-72b",
      {"text": ("", "model.language_model."), "vision": ("", "model.visual.")},
      {"lm_head": 1_245_708_288},
      73_410_777_344,
    ),
    (
      tf.Qwen2_5OmniForConditionalGeneration,
      "qwen2-5-omni-7b",
      {
        "text": ("", "thinker.model.language_model."),
        "vision": ("", "thinker.model.visual."),
        "audio": ("", "thinker.model.audio_tower."),
      },
      {"thinker.lm_head": 544_997_376, "talker": 1_351_360_256, "token2wav": 449_051_264},
      10_732_225_408,
    ),
  ],
)
def test_multimodal_parent_inventory(cls, source, paths, excluded, total) -> None:
  from llm_dag_tracer import trace_model
  from llm_dag_tracer.meta_loader import prepare_meta_model

  raw = public_config(source) if isinstance(source, str) else source
  with torch.device("meta"):
    parent = cls(cls.config_class.from_dict(raw.copy()))
    parent.tie_weights()
  expected = {name: p.shape for name, p in parent.named_parameters()}
  assert sum(shape.numel() for shape in expected.values()) == total
  for prefix, count in excluded.items():
    untraced = {n: p.shape for n, p in parent.named_parameters() if n.startswith(prefix + ".")}
    assert sum(s.numel() for s in untraced.values()) == count
    for key in untraced:
      del expected[key]
  actual = {}
  for component, (local, root) in paths.items():
    full = prepare_meta_model(raw, component=component, fold_layers=False)
    folded = prepare_meta_model(raw, component=component, fold_layers=True)
    tensors = {}
    for name, p in full.wrapper.get_submodule("m").named_parameters():
      assert name.startswith(local)
      tensors[root + name.removeprefix(local)] = p.shape
    assert actual.keys().isdisjoint(tensors)
    actual.update(tensors)
    assert (
      full.full_param_count == folded.full_param_count == sum(s.numel() for s in tensors.values())
    )
    if isinstance(source, dict):
      # Gemma and Llama export a text head, but the projector stays in the parent.
      for mode in ("prefill", "decode") if component == "text" else ("prefill",):
        ir = trace_model(raw, component=component, mode=mode, seq_len=8, cache_len=16, enrich=False)
        if component == "text":
          shape = [1, 8 if mode == "prefill" else 1, parent.config.text_config.vocab_size]
          assert ir.outputs[0].name == "logits"
        else:
          with torch.device("meta"), torch.no_grad():
            shape = list(full.wrapper(*full.example_inputs).shape)
          assert ir.outputs[0].name == "last_hidden_state"
        assert ir.outputs[0].shape == shape
  assert actual == expected
  assert sum(s.numel() for s in actual.values()) + sum(excluded.values()) == total


def test_gemma3_joint_attention_and_projection():
  from llm_dag_tracer import verify

  assert verify.gemma3_forward(GEMMA3_CONTROL) == {
    "vision_patches": 4096,
    "projected_shape": [1, 256, 5376],
    "sliding_layers": 52,
    "full_layers": 10,
    "prompt_length": 4098,
    "mask_entries": [
      {"sliding_attention": 8427392, "full_attention": 8427393},
      {"sliding_attention": 4096, "full_attention": 4098},
    ],
    "cache_bytes": [8192 * (52 * 4095 + 10 * n) for n in (4098, 4099)],
    "logits": [1, 1, 262208],
  }


@pytest.mark.parametrize(
  "change",
  [
    "clean",
    "declaration",
    "grid",
    "mask",
    "window",
    "rotary",
    "scale",
    "projection",
    "normalization",
    "fusion",
    "cache",
    "swapped cache",
    "stale cache",
  ],
)
def test_gemma3_joint_controls(change, monkeypatch):
  from typing import Any

  from transformers.models.gemma3 import modeling_gemma3 as gemma

  from llm_dag_tracer import verify

  raw = {
    "model_type": "gemma3",
    "architectures": ["Gemma3ForConditionalGeneration"],
    "image_token_index": 64,
    "boi_token_index": 61,
    "eoi_token_index": 62,
    "mm_tokens_per_image": 4,
    "text_config": {
      "hidden_size": 32,
      "intermediate_size": 64,
      "vocab_size": 64,
      "num_hidden_layers": 2,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "head_dim": 8,
      "sliding_window": 8,
      "layer_types": ["full_attention", "sliding_attention"],
      "query_pre_attn_scalar": 16,
    },
    "vision_config": {
      "hidden_size": 16,
      "image_size": 16,
      "patch_size": 4,
      "num_attention_heads": 2,
      "intermediate_size": 32,
      "num_hidden_layers": 1,
      "vision_use_head": False,
    },
  }
  if change == "clean":
    result = verify.gemma3_forward(raw)
    assert result["mask_entries"] == [
      {"full_attention": 51, "sliding_attention": 50},
      {"full_attention": 10, "sliding_attention": 8},
    ]
    assert result["cache_bytes"] == [64 * 17, 64 * 18]
    return
  if change == "declaration":
    raw.pop("vision_config")
  elif change == "grid":
    raw["mm_tokens_per_image"] = 3
  elif change in ("mask", "window"):
    create = gemma.Gemma3ForConditionalGeneration.create_masks_for_generate

    def wrong_masks(*a, **k):
      masks = create(*a, **k)
      if k["cache"] is None:
        if change == "mask":
          masks["full_attention"][0, 0, 2, 5] = False
        else:
          masks["sliding_attention"][0, 0, -1, 1] = True
      return masks

    monkeypatch.setattr(
      gemma.Gemma3ForConditionalGeneration, "create_masks_for_generate", staticmethod(wrong_masks)
    )
  elif change == "rotary":
    forward = gemma.Gemma3DecoderLayer.forward

    def swapped(*a, **k):
      k["position_embeddings"] = k["position_embeddings"][::-1]
      return forward(*a, **k)

    monkeypatch.setattr(gemma.Gemma3DecoderLayer, "forward", swapped)
  elif change == "scale":
    attention = gemma.Gemma3Attention.forward

    def scaled(module, *a, **k):
      module.scaling = module.head_dim**-0.5
      return attention(module, *a, **k)

    monkeypatch.setattr(gemma.Gemma3Attention, "forward", scaled)
  elif change == "normalization":

    def skip_norm(module, x):
      pooled = module.avg_pool(x.transpose(1, 2).reshape(1, 16, 4, 4).contiguous())
      return torch.matmul(pooled.flatten(2).transpose(1, 2), module.mm_input_projection_weight)

    monkeypatch.setattr(gemma.Gemma3MultiModalProjector, "forward", skip_norm)
  elif change == "projection":
    project = gemma.Gemma3MultiModalProjector.forward

    def reversed_rows(*a, **k):
      return project(*a, **k).flip(1)

    monkeypatch.setattr(gemma.Gemma3MultiModalProjector, "forward", reversed_rows)
  elif change == "fusion":
    decode = gemma.Gemma3TextModel.forward

    def bypass(*a, **k):
      k["inputs_embeds"] = k["inputs_embeds"].flip(1)
      return decode(*a, **k)

    monkeypatch.setattr(gemma.Gemma3TextModel, "forward", bypass)
  else:
    parent = gemma.Gemma3ForConditionalGeneration.forward

    def shorten(*a, **k):
      out: Any = parent(*a, **k)
      if k.get("cache") is not None:
        layer = out.cache.layers[1]
        if change == "cache":
          layer.keys = layer.keys[:, :, :-1]
        elif change == "stale cache":
          layer.keys = layer.keys._base[:, :, :-1, :]
        else:
          layer.keys, layer.values = layer.values, layer.keys
      return out

    monkeypatch.setattr(gemma.Gemma3ForConditionalGeneration, "forward", shorten)
  with pytest.raises(ValueError, match="mask" if change == "window" else change):
    verify.gemma3_forward(raw)


def test_scout_two_images_and_routing():
  from llm_dag_tracer import verify

  assert verify.scout_forward(SCOUT_CONTROL) == {
    "image_spans": [[2, 146], [150, 294]],
    "projected_shape": [2, 144, 5120],
    "routed_layers": 48,
    "selected_routes": [48 * 296, 48],
    "expert_rows_per_product": [48 * 296 * 16, 48 * 16],
    "cache_lengths": [296, 297],
    "logits": [1, 1, 202048],
  }


@pytest.mark.parametrize(
  "change",
  [
    "clean",
    "schedule",
    "declaration",
    "tower",
    "patch",
    "adapter",
    "projection",
    "mask",
    "fusion",
    "attention",
    "topk",
    "scores",
    "expert",
    "shared",
    "residual",
    "logits",
  ],
)
def test_scout_routing_controls(change, monkeypatch):
  from copy import deepcopy
  from typing import Any

  from transformers.models.llama4 import modeling_llama4 as llama

  from llm_dag_tracer import verify

  config = deepcopy(SCOUT_CONTROL)
  config["text_config"].update(num_hidden_layers=4)
  config["vision_config"].update(num_hidden_layers=1)
  if change == "clean":
    result = verify.scout_forward(config)
    assert result["selected_routes"] == [1184, 4]
    assert result["expert_rows_per_product"] == [18944, 64]
    return
  if change == "schedule":
    config["text_config"]["moe_layers"] = [0, 1, 2]
  elif change == "declaration":
    config.pop("architectures")
  elif change == "tower":
    image = llama.Llama4ForConditionalGeneration.get_image_features

    def swap_images(module, pixel_values, **kw):
      return image(module, pixel_values=pixel_values.flip(0), **kw)

    monkeypatch.setattr(llama.Llama4ForConditionalGeneration, "get_image_features", swap_images)
  elif change in ("patch", "adapter"):
    vision = llama.Llama4VisionModel.forward

    def wrong_vision(module, pixels, **k):
      out: Any = vision(module, pixels.flip(0) if change == "patch" else pixels, **k)
      if change == "adapter":
        out.last_hidden_state = out.last_hidden_state.flip(0)
      return out

    monkeypatch.setattr(llama.Llama4VisionModel, "forward", wrong_vision)
  elif change == "projection":
    project = llama.Llama4MultiModalProjector.forward

    def wrong_tiles(*a, **k):
      return project(*a, **k).flip(0)

    monkeypatch.setattr(llama.Llama4MultiModalProjector, "forward", wrong_tiles)
  elif change == "mask":
    mask = llama.Llama4ForConditionalGeneration.get_placeholder_mask

    def wrong_mask(*a, **k):
      return mask(*a, **k).roll(1, 1)

    monkeypatch.setattr(llama.Llama4ForConditionalGeneration, "get_placeholder_mask", wrong_mask)
  elif change == "fusion":
    decode = llama.Llama4TextModel.forward

    def swap(*a, **k):
      k["inputs_embeds"] = k["inputs_embeds"].flip(1)
      return decode(*a, **k)

    monkeypatch.setattr(llama.Llama4TextModel, "forward", swap)
  elif change == "attention":
    layer = llama.Llama4TextDecoderLayer.forward

    def replace(module, states, **k):
      return layer(module, states.flip(1), **k)

    monkeypatch.setattr(llama.Llama4TextDecoderLayer, "forward", replace)
  elif change == "topk":
    init = llama.Llama4Router.__init__

    def wrong_k(module, *a, **k):
      init(module, *a, **k)
      module.top_k = 2

    monkeypatch.setattr(llama.Llama4Router, "__init__", wrong_k)
  elif change == "scores":
    router = llama.Llama4Router.forward

    def swapped_scores(*a, **k):
      scores, logits = router(*a, **k)
      return scores.flip(0), logits

    monkeypatch.setattr(llama.Llama4Router, "forward", swapped_scores)
  elif change in ("expert", "shared"):
    cls = llama.Llama4TextExperts if change == "expert" else llama.Llama4TextMLP
    fwd = cls.forward

    def flipped(module, x):
      return fwd(module, x.flip(0))

    monkeypatch.setattr(cls, "forward", flipped)
  elif change == "residual":
    moe = llama.Llama4TextMoe.forward

    def disconnect(*a, **k):
      output, logits = moe(*a, **k)
      return output.flip(0), logits

    monkeypatch.setattr(llama.Llama4TextMoe, "forward", disconnect)
  else:
    parent = llama.Llama4ForConditionalGeneration.forward

    def wrong_owner(*a, **k):
      out: Any = parent(*a, **k)
      if k.get("cache") is not None:
        out.router_logits = out.router_logits[::-1]
      return out

    monkeypatch.setattr(llama.Llama4ForConditionalGeneration, "forward", wrong_owner)
  with pytest.raises(ValueError, match=change):
    verify.scout_forward(config)


def test_scout_equal_frequency_cutoffs_on_the_observed_grid():
  from transformers.models.llama4.modeling_llama4 import Llama4TextRotaryEmbedding

  cfg = tf.Llama4TextConfig.from_dict(
    {
      "head_dim": 128,
      "rope_theta": 500000.0,
      "rope_scaling": {
        "rope_type": "llama3",
        "factor": 16.0,
        "high_freq_factor": 1.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
      },
    }
  )
  inv = Llama4TextRotaryEmbedding(cfg).inv_freq
  grid = 500000.0 ** (-torch.arange(0, 128, 2).float() / 128)
  wavelength = 2 * torch.pi / grid
  # Equal cutoffs leave no interpolation band unless a point hits the boundary.
  assert not (wavelength == 8192).any()
  assert torch.isfinite(inv).all()
  torch.testing.assert_close(inv, torch.where(wavelength > 8192, grid / 16, grid))


@pytest.mark.parametrize("component", ["vision", "audio", "audio_encoder"])
def test_omni_static_towers_reject_decode(component):
  from llm_dag_tracer.meta_loader import prepare_meta_model

  with pytest.raises(ValueError, match="decode"):
    prepare_meta_model(public_config("qwen2-5-omni-7b"), component=component, mode="decode")


@pytest.mark.parametrize(
  "name", ["qwen3.5-2b", "qwen3.5-35b-a3b", "qwen4-35b-a3b", "qwen2-5-omni-7b"]
)
def test_multimodal_qwen_outputs_and_decode_state(name):
  from llm_dag_tracer import trace_model
  from llm_dag_tracer.meta_loader import prepare_meta_model

  cfg = public_config(name)
  omni = name == "qwen2-5-omni-7b"
  for mode in ("prefill", "decode"):
    ir = trace_model(cfg, seq_len=8, cache_len=16, mode=mode, enrich=False)
    assert ir.outputs[0].name == ("last_hidden_state" if omni else "logits")
    assert ir.outputs[0].shape == [1, 8 if mode == "prefill" else 1, 3584 if omni else 248320]
  full = prepare_meta_model(cfg, mode="decode", cache_len=16, fold_layers=False)
  with torch.device("meta"), torch.no_grad():
    ids, _, *state = full.example_inputs
    # Unpadded single-step decode avoids inspecting values on meta.
    outputs = dict(zip(full.output_names, full.wrapper(ids, None, *state), strict=True))
  expected = {}
  for group in ir.layer_folding.mappings:
    for tensor in ir.outputs[1:]:
      # Convolution states can have an extra slot index after the layer number.
      parts = tensor.name.split("_")
      pos = next(i for i, part in enumerate(parts) if part.isdecimal())
      if int(parts[pos]) == group.traced_layer_idx:
        for original in group.original_layer_indices:
          parts[pos] = str(original)
          expected["_".join(parts)] = tensor.shape
  assert expected == {k: list(v.shape) for k, v in outputs.items() if k.startswith("present_")}
  vision = trace_model(cfg, component="vision", enrich=False)
  assert vision.outputs[0].shape == [64, 3584 if omni else 2048]
  assert vision.outputs[0].name == "pooler_output"
  if omni:
    audio = trace_model(cfg, component="audio", enrich=False)
    assert audio.outputs[0].shape == [100, 3584]
    assert audio.outputs[0].name == "last_hidden_state"
    talker = cfg["talker_config"]
    text_vocab = cfg["thinker_config"]["text_config"]["vocab_size"]
    for key, value in talker.items():
      if key.endswith("_token_id"):
        if key.startswith("tts_codec_"):
          assert 0 <= value < talker["vocab_size"]
        else:
          assert talker["vocab_size"] <= value < text_vocab


def test_gpt_neo_attention_representatives_match_the_upstream_blocks() -> None:
  from transformers.models.gpt_neo.modeling_gpt_neo import GPTNeoBlock

  from llm_dag_tracer.meta_loader import prepare_meta_model

  data = public_config("gpt-neo-125m")
  for pattern, repeats in [(["global", "local"], 6), (["global", "global", "local"], 4)]:
    data["attention_types"] = [[pattern, repeats]]
    data["attention_layers"] = pattern * repeats
    with torch.device("meta"):
      model = tf.GPTNeoForCausalLM(tf.GPTNeoConfig.from_dict(data))
    actual = []
    for block in model.transformer.h:
      assert isinstance(block, GPTNeoBlock)
      actual.append(block.attn.attention_type)
    assert actual == data["attention_layers"]
    prepared = prepare_meta_model(data)
    assert prepared.metadata.layer_types == [
      "sliding_attention" if t == "local" else "full_attention" for t in actual
    ]
    assert prepared.folding.traced_num_layers == 2
    for group in prepared.folding.mappings:
      block = prepared.wrapper.get_submodule(f"m.transformer.h.{group.traced_layer_idx}")
      assert isinstance(block, GPTNeoBlock)
      assert all(actual[i] == block.attn.attention_type for i in group.original_layer_indices)
    assert prepared.full_param_count == sum(p.numel() for p in model.parameters())
  data["layer_types"] = ["full_attention"] * 12
  with pytest.raises(ValueError, match="attention_layers"):
    prepare_meta_model(data)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_rwkv_fixed_state_decode_matches_official_step(dtype):
  from llm_dag_tracer import trace_model
  from llm_dag_tracer.meta_loader import prepare_meta_model

  cfg = tf.RwkvConfig(
    num_hidden_layers=4,
    hidden_size=32,
    intermediate_size=64,
    vocab_size=64,
    rescale_every=2,
    dtype=dtype,
  )
  prep = prepare_meta_model(cfg, mode="decode", batch_size=2, cache_len=5)
  assert prep.folding.traced_num_layers == 4
  slots = [f"recurrent_{i}_{j}" for i in range(4) for j in range(5)]
  assert prep.input_names == ["input_ids", *(f"past_{s}" for s in slots)]
  assert prep.output_names == ["logits", *(f"present_{s}" for s in slots)]
  model = tf.RwkvForCausalLM(cfg).eval()
  if dtype == torch.bfloat16:
    model.bfloat16()
  prep.wrapper.m = model
  ids = torch.arange(12).reshape(2, 6)
  state = model(input_ids=ids[:, :-1], use_cache=True).state
  inputs = [s[:, :, i].clone() for i in range(4) for s in state]
  originals = [s.clone() for s in inputs]
  expected = model(input_ids=ids[:, -1:], state=state, use_cache=True)
  logits, *outputs = prep.wrapper(ids[:, -1:], *inputs)
  torch.testing.assert_close(logits, expected.logits)
  assert len(outputs) == len(inputs)
  for index, out in enumerate(outputs):
    i, j = divmod(index, 5)
    torch.testing.assert_close(out, expected.state[j][:, :, i])
    torch.testing.assert_close(inputs[index], originals[index])
  with pytest.raises(ValueError, match="RWKV"):
    prep.wrapper(ids[:, -1:], *inputs[:-1])
  with pytest.raises(ValueError, match="RWKV"):
    prep.wrapper(ids[:, -1:], inputs[0][:, :1], *inputs[1:])

  for length in (1, 5, 13):
    graph = trace_model(cfg, mode="decode", cache_len=length, batch_size=2, enrich=False)
    assert [x.name for x in graph.inputs] == prep.input_names
    assert [x.name for x in graph.outputs] == prep.output_names
    summary = graph.summary.kv_cache
    assert summary is not None and summary.cache_kind == "linear_state"
    assert summary.total_bytes_per_token == summary.total_elems_per_token == 0
    assert summary.per_layer_elems_per_token == [0] * 4
    assert summary.fixed_state_bytes == sum(s.nbytes for s in state) // 2
    for before, after, ref in zip(graph.inputs[1:], graph.outputs[1:], inputs, strict=True):
      assert before.shape == after.shape == list(ref.shape)
      assert before.dtype == after.dtype == str(ref.dtype).split(".")[-1]


@pytest.mark.parametrize("history", [7, 13])
@torch.no_grad()
def test_rwkv_single_token_decode_checks_independent_rows(history):
  from itertools import permutations

  from llm_dag_tracer import trace_model, verify

  cfg = tf.RwkvConfig(
    hidden_size=32, num_hidden_layers=3, intermediate_size=64, vocab_size=128, rescale_every=2
  )
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(19)
    model = tf.RwkvForCausalLM(cfg).eval()

  def step(ids):
    state = model(input_ids=ids[:, :-1], use_cache=True).state
    attention = model.get_submodule("rwkv.blocks.0.attention")
    shapes = []

    def record(module, args):
      shapes.append(tuple(args[0].shape))

    with (
      attention.register_forward_pre_hook(record),
      attention.get_submodule("key").register_forward_pre_hook(record),
    ):
      out = model(input_ids=ids[:, -1:], state=state, use_cache=True)
    assert shapes == [(len(ids), 1, 32), (*out.logits.shape[:2], 32)]
    return out

  for batch in (1, 2, 3):
    ids = torch.arange(batch * (history + 1)).reshape(batch, history + 1)
    expected = model(input_ids=ids, use_cache=True)
    isolated = [step(row[None]) for row in ids]
    reference = torch.cat([row.logits for row in isolated])
    torch.testing.assert_close(reference, expected.logits[:, -1:], atol=2e-5, rtol=1e-5)
    planes = [torch.cat([row.state[i] for row in isolated]) for i in range(5)]
    for plane, target in zip(planes, expected.state, strict=True):
      torch.testing.assert_close(plane, target, atol=2e-5, rtol=1e-5)
    logits = step(ids).logits
    graph = trace_model(cfg, mode="decode", batch_size=batch, cache_len=history, enrich=False)
    assert graph.outputs[0].shape == list(logits.shape)
    for order in permutations(range(batch)):
      rows = list(order)
      out = step(ids[rows])
      assert out.logits.shape == logits.shape
      if logits.shape == reference.shape:
        torch.testing.assert_close(out.logits, reference[rows], atol=2e-5, rtol=1e-5)
        for actual, target in zip(out.state, planes, strict=True):
          torch.testing.assert_close(actual, target[rows], atol=2e-5, rtol=1e-5)
      else:
        for i, row in enumerate(rows):
          assert not torch.allclose(out.logits[i, -1], reference[row, 0])
    if logits.shape == reference.shape:
      assert verify.output_projection(model, graph) is cfg.tie_word_embeddings
      assert verify.recurrent_geometry(model, graph) == "rwkv_state"
      continue

    # A broadcast can mix rows before the head, even if we keep only its last position.
    assert batch > 1 and logits.shape == (batch, batch, cfg.vocab_size)
    changed = ids.clone()
    changed[-1, :-1] += 31
    assert not torch.allclose(step(changed).logits[0, -1], logits[0, -1])
    with pytest.raises(ValueError, match="decode wrong output projection shape or dtype"):
      verify.output_projection(model, graph)
    with pytest.raises(ValueError, match="rwkv_state"):
      verify.recurrent_geometry(model, graph)


@torch.no_grad()
def _window_config(dynamic):
  rope = (
    {"rope_type": "dynamic", "factor": 2.0, "rope_theta": 10000.0}
    if dynamic
    else {"rope_type": "default", "rope_theta": 10000.0}
  )
  return tf.Qwen3Config(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    vocab_size=64,
    max_position_embeddings=8,
    rope_parameters=rope,
    sliding_window=4,
    use_sliding_window=dynamic,
    layer_types=["sliding_attention" if dynamic else "full_attention", "full_attention"],
  )


@pytest.mark.parametrize("dynamic", [True, False])
@torch.no_grad()
def test_window_and_rotary_positions_at_adjacent_lengths(dynamic):
  from llm_dag_tracer import trace_model
  from llm_dag_tracer.semantics import check_paths

  cfg = _window_config(dynamic)
  model = tf.AutoModel.from_config(cfg, attn_implementation="eager").eval()
  observed = []

  def capture(module, args, kwargs):
    observed.append((kwargs["attention_mask"][0, 0] == 0, kwargs["position_embeddings"]))

  for layer in model.layers:
    layer.self_attn.register_forward_pre_hook(capture, with_kwargs=True)

  def compare(total, offset):
    q = torch.arange(offset, total)
    base = 10000 * (max(1, 2 * total / 8 - 1) ** (8 / 6) if dynamic else 1)
    angles = torch.outer(q.float(), base ** (-torch.arange(4) / 4)).repeat(1, 2)[None]
    assert len(observed) == 2
    for i, (mask, rotation) in enumerate(observed):
      window = 4 if dynamic and i == 0 else total
      k = torch.arange(max(0, offset - window + 1), total)
      distance = q[:, None] - k
      assert torch.equal(mask, (0 <= distance) & (distance < window))
      torch.testing.assert_close(rotation, (angles.cos(), angles.sin()))
    observed.clear()

  # Advance across both boundaries and reset below the original context length.
  for total in (3, 4, 5, 7, 8, 9, 3):
    ids = torch.arange(total)[None]
    cache = model(input_ids=ids[:, :-1], use_cache=True).cache
    compare(total - 1, 0)
    model(input_ids=ids[:, -1:], cache=cache, use_cache=True)
    compare(total, total - 1)
    model(input_ids=ids, use_cache=False)
    compare(total, 0)
  for mode in ("prefill", "decode"):
    graph = trace_model(cfg, mode=mode, seq_len=9, cache_len=8, enrich=False)
    assert graph.model.max_position_embeddings == 8
    assert check_paths(graph)["qkv_rope"] == "match"
    assert any("dynamic RoPE" in note for note in graph.trace.warnings) == dynamic


@torch.no_grad()
def test_dynamic_rotary_specialization_is_scoped_to_a_fresh_range():
  from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

  from llm_dag_tracer.meta_loader import _specialize_qwen3_dynamic

  cfg = _window_config(True)
  reused = Qwen3RotaryEmbedding(cfg)
  for total, cached in ((7, 8), (8, 8), (9, 9), (10, 10), (8, 10), (7, 8)):
    for offset in (0, total - 1):
      positions = torch.arange(offset, total)[None]
      hidden = torch.empty(1, total - offset, 32)
      native = Qwen3RotaryEmbedding(cfg)
      expected = native(hidden, positions)
      fixed = Qwen3RotaryEmbedding(cfg)
      _specialize_qwen3_dynamic(fixed, offset, total - offset)
      torch.testing.assert_close(fixed(hidden, positions), expected)
      torch.testing.assert_close(fixed.inv_freq, native.inv_freq)
      with pytest.raises(ValueError, match="position"):
        fixed(hidden, positions + 1)
      with pytest.raises(ValueError, match="position"):
        fixed(hidden, None)
    reused(hidden, positions)
    # After growth, the upstream module resets only *below* the original length.
    assert reused.max_seq_len_cached == cached
    assert torch.equal(reused.inv_freq, native.inv_freq) == (cached == max(8, total))


@pytest.mark.parametrize("kind", ["default", "yarn", "dynamic", "longrope"])
@torch.no_grad()
def test_chunked_prefill_and_retained_decode(kind):
  from copy import deepcopy

  from llm_dag_tracer.meta_loader import DecodeWrapper, PrefillWrapper, _build_decode_cache_plan

  params = {"rope_type": kind, "rope_theta": 10000.0}
  if kind != "default":
    params.update(factor=2.0)
  if kind in ("longrope", "yarn"):
    params.update(original_max_position_embeddings=8)
  if kind == "longrope":
    params.update(short_factor=[1.0] * 8, long_factor=[2.0] * 8)
  if kind == "yarn":
    params.update(beta_fast=1.0, beta_slow=0.1)
  cfg = tf.Qwen3Config(
    hidden_size=64,
    head_dim=16,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=128,
    num_hidden_layers=2,
    vocab_size=64,
    max_position_embeddings=8 if kind == "dynamic" else 16,
    use_sliding_window=True,
    sliding_window=4,
    rope_parameters=params,
    layer_types=["sliding_attention", "full_attention"],
  )
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(518)
    model = tf.AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").eval()
    ids = torch.randint(1, 64, (2, 10))
  replay = deepcopy(model)
  full = deepcopy(model)

  def states(cache):
    return [x for layer in cache.layers for x in (layer.keys, layer.values)]

  cache = None
  chunks = []
  history = []
  for start, end in ((0, 2), (2, 5), (5, 7), (7, 8), (8, 9), (9, 10)):
    prefix, current = ids[:, :end], ids[:, start:end]
    mask = torch.ones_like(prefix)
    reference = full(input_ids=prefix, use_cache=True)
    step = model(input_ids=current, cache=cache, use_cache=True)
    cache = step.cache
    chunks.append(step.logits)
    native = states(cache)
    assert [t.shape[2] for t in native] == [min(end, 3)] * 2 + [end] * 2
    if start < 7:
      torch.testing.assert_close(PrefillWrapper(replay)(prefix, mask), reference.logits)
      history = [t.clone() for t in native]
    else:
      slots, _, _, _ = _build_decode_cache_plan(replay, cfg, 2, 2, start, torch.float32)
      wrapper = DecodeWrapper(replay, cfg, slots, start)
      before = [t.clone() for t in history]
      logits, *updated = wrapper(current, mask, torch.full_like(current, start), *history)
      torch.testing.assert_close(history, before, rtol=0, atol=0)
      torch.testing.assert_close(logits, step.logits)
      torch.testing.assert_close(updated, native)
      for old, new in zip(history, updated, strict=True):
        torch.testing.assert_close(new[:, :, :-1], old[:, :, -(new.shape[2] - 1) :], rtol=0, atol=0)
      history = updated
    # A full replay rotates old keys again when the frequency grid changes.
    accumulated = torch.cat(chunks, dim=1)
    if end > 8 and kind in ("dynamic", "longrope"):
      assert not torch.allclose(native[2], states(reference.cache)[2])
      assert not torch.allclose(accumulated, reference.logits)
    else:
      torch.testing.assert_close(native, states(reference.cache))
      torch.testing.assert_close(accumulated, reference.logits)


@torch.no_grad()
def test_phi3_longrope_generation_rebuild():
  from copy import deepcopy

  from llm_dag_tracer.meta_loader import DecodeWrapper, PrefillWrapper, _build_decode_cache_plan

  cfg = tf.Phi3Config(
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=64,
    num_hidden_layers=2,
    vocab_size=64,
    pad_token_id=0,
    eos_token_id=2,
    max_position_embeddings=16,
    original_max_position_embeddings=8,
    rope_parameters={
      "rope_type": "longrope",
      "partial_rotary_factor": 0.5,
      "original_max_position_embeddings": 8,
      "factor": 2.0,
      "short_factor": [1.0, 1.25],
      "long_factor": [2.0, 3.0],
    },
  )
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(569)
    model = tf.AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").eval()
    ids = torch.randint(1, 64, (2, 10))
  replay, full = deepcopy(model), deepcopy(model)

  def states(cache):
    return [x.clone() for layer in cache.layers for x in (layer.keys, layer.values)]

  cache = model(ids[:, :7], use_cache=True).cache
  previous = states(cache)
  for end in (8, 9, 10):
    prefix = ids[:, :end]
    mask = torch.ones_like(prefix)
    if end == 9:
      # A different generation limit suppresses the rebuild without changing the input IDs.
      model.config.original_max_position_embeddings = 10
      stale = model.prepare_inputs_for_generation(
        prefix,
        cache=cache,
        attention_mask=mask,
        next_sequence_length=1,
      )
      assert stale["cache"] is cache
      torch.testing.assert_close(stale["input_ids"], prefix[:, -1:])
      model.config.original_max_position_embeddings = 8
    prepared = model.prepare_inputs_for_generation(
      prefix,
      cache=cache,
      attention_mask=mask,
      next_sequence_length=1,
    )
    rebuild = end == 9
    submitted = prefix if rebuild else prefix[:, -1:]
    assert prepared.get("cache") is (None if rebuild else cache)
    torch.testing.assert_close(prepared["input_ids"], submitted)
    reference = full(prefix, use_cache=True)
    native = model(**prepared)
    cache = native.cache
    expected = reference.logits[:, -submitted.shape[1] :]
    torch.testing.assert_close(native.logits, expected)
    current = states(cache)
    torch.testing.assert_close(current, states(reference.cache))
    if rebuild:
      # Re-rotating the prefix changes keys even though token IDs have not changed.
      assert not torch.allclose(current[0][:, :, :-1], previous[0])
      torch.testing.assert_close(PrefillWrapper(replay)(prefix, mask), expected)
    else:
      slots, _, _, _ = _build_decode_cache_plan(replay, cfg, 2, 2, end - 1, torch.float32)
      step = DecodeWrapper(replay, cfg, slots, end - 1)
      logits, *updated = step(submitted, mask, torch.full_like(submitted, end - 1), *previous)
      torch.testing.assert_close(logits, expected)
      torch.testing.assert_close(updated, current)
    previous = current


@pytest.mark.parametrize("kv,geometry", [(6, "mha"), (2, "gqa"), (1, "mqa")])
@torch.no_grad()
def test_asymmetric_padded_batch_and_decode(kv, geometry):
  from copy import deepcopy

  from llm_dag_tracer import GraphIR, trace_model, verify
  from llm_dag_tracer.meta_loader import DecodeWrapper, PrefillWrapper, _build_decode_cache_plan

  cfg = tf.Qwen3Config(
    vocab_size=80,
    hidden_size=48,
    intermediate_size=96,
    head_dim=8,
    num_hidden_layers=2,
    num_attention_heads=6,
    num_key_value_heads=kv,
    dtype="float32",
  )
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(551)
    native = tf.AutoModelForCausalLM.from_config(deepcopy(cfg), attn_implementation="eager").eval()
    replay = tf.AutoModelForCausalLM.from_config(deepcopy(cfg), attn_implementation="sdpa").eval()
    replay.load_state_dict(native.state_dict())
  assert native.config._attn_implementation == "eager"
  assert replay.config._attn_implementation == "sdpa"

  # Distinct nonzero pad contents expose accidental reads from another row.
  ids = torch.arange(1, 22).view(3, 7)
  mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]])
  token = torch.tensor([[34], [35], [36]])
  extended = torch.cat((mask, torch.ones_like(token)), 1)
  # Prefill uses physical positions. Continue immediately after the last valid key.
  position = torch.tensor([[7], [4], [7]])
  observed = []

  def record(module, args, kwargs):
    observed.append(kwargs["attention_mask"][:, 0] == 0)

  hooks = [
    block.self_attn.register_forward_pre_hook(record, with_kwargs=True)
    for block in native.model.layers
  ]
  prefix = native(input_ids=ids, attention_mask=mask, use_cache=True)
  actual = PrefillWrapper(replay)(ids, mask)
  torch.testing.assert_close(actual[mask.bool()], prefix.logits[mask.bool()])
  history = [t.clone() for layer in prefix.cache.layers for t in (layer.keys, layer.values)]
  step = native(
    input_ids=token,
    attention_mask=extended,
    position_ids=position,
    cache=prefix.cache,
    use_cache=True,
  )
  for hook in hooks:
    hook.remove()
  allowed = torch.ones(7, 7, dtype=torch.bool).tril() & mask[:, None].bool()
  expected_masks = [allowed] * 2 + [extended[:, None].bool()] * 2
  for measured, expected in zip(observed, expected_masks, strict=True):
    assert torch.equal(measured, expected)
  slots, _, _, _ = _build_decode_cache_plan(replay, cfg, 2, 3, 7, torch.float32)
  wrapper = DecodeWrapper(replay, cfg, slots, 7)
  logits, *updated = wrapper(token, extended, position, *history)
  torch.testing.assert_close(logits, step.logits)
  reference = [t for layer in step.cache.layers for t in (layer.keys, layer.values)]
  torch.testing.assert_close(updated, reference)
  for before, after in zip(history, updated, strict=True):
    assert after.shape == (3, kv, 8, 8)
    assert torch.equal(after[:, :, :-1], before)
  for row in range(3):
    compact = torch.cat((ids[row, mask[row].bool()], token[row]))[None]
    full = native(input_ids=compact, use_cache=False).logits[0]
    torch.testing.assert_close(actual[row, mask[row].bool()], full[:-1])
    torch.testing.assert_close(logits[row, 0], full[-1])
  wrong_mask = wrapper(token, extended.roll(1, 0), position, *history)[0]
  wrong_pos = wrapper(token, extended, torch.full_like(position, 7), *history)[0]
  assert not torch.allclose(wrong_mask[0], logits[0])
  assert not torch.allclose(wrong_pos[1], logits[1])
  torch.testing.assert_close(wrong_pos[[0, 2]], logits[[0, 2]])

  for mode in ("prefill", "decode"):
    graph = trace_model(cfg, mode=mode, seq_len=7, batch_size=3, cache_len=7, enrich=False)
    graph = GraphIR.model_validate_json(graph.model_dump_json())
    assert verify.attention_geometry(native, graph) == geometry
    for port in graph.inputs[: 3 if mode == "decode" else 2]:
      port.shape[0] = 1
      with pytest.raises(ValueError, match="attention input"):
        verify.attention_geometry(native, graph)
      port.shape[0] = 3
      port.dtype = "float32"
      with pytest.raises(ValueError, match="attention input"):
        verify.attention_geometry(native, graph)
      port.dtype = "int64"
    port = graph.inputs.pop(1)
    with pytest.raises(ValueError, match="attention input"):
      verify.attention_geometry(native, graph)
    graph.inputs.insert(1, port)
    graph.inputs[0], graph.inputs[1] = graph.inputs[1], graph.inputs[0]
    with pytest.raises(ValueError, match="attention input"):
      verify.attention_geometry(native, graph)
    graph.inputs[0], graph.inputs[1] = graph.inputs[1], graph.inputs[0]
    lookup = next(n for n in graph.nodes if n.op == "nn.Embedding")
    edge = next(e for e in graph.edges if e.dst_node == lookup.id)
    graph.edges.remove(edge)
    with pytest.raises(ValueError, match="attention input"):
      verify.attention_geometry(native, graph)
    graph.edges.append(edge)
    assert verify.attention_geometry(native, graph) == geometry


def test_decode_sliding_boundary_matches_official_retained_state():
  from llm_dag_tracer import trace_model

  cfg = tf.Qwen3Config(
    num_hidden_layers=2,
    hidden_size=32,
    intermediate_size=64,
    vocab_size=64,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    layer_types=["sliding_attention", "full_attention"],
    sliding_window=4,
    use_sliding_window=True,
    dtype="float32",
  )
  model = tf.Qwen3ForCausalLM(cfg).eval()
  for length in (1, 2, 3, 4, 9):
    ids = torch.arange(length + 1)[None]
    cache = model(input_ids=ids[:, :-1], use_cache=True).cache
    pairs = [(layer.keys, layer.values) for layer in cache.layers]
    step = model(input_ids=ids[:, -1:], cache=cache, use_cache=True).cache
    graph = trace_model(cfg, mode="decode", cache_len=length, enrich=False)
    assert graph.summary.kv_cache is not None
    assert graph.summary.kv_cache.total_bytes_per_token == 256
    past = {x.name: x for x in graph.inputs}
    present = {x.name: x for x in graph.outputs}
    for i, layer in enumerate(step.layers):
      retained = min(length + 1, 3) if i == 0 else length + 1
      for name, source, out in zip(
        ("key", "value"), pairs[i], (layer.keys, layer.values), strict=True
      ):
        assert past[f"past_{name}_{i}"].shape == list(source.shape)
        assert present[f"present_{name}_{i}"].shape == list(out.shape) == [1, 2, retained, 8]
        torch.testing.assert_close(out[:, :, :-1], source[:, :, int(length >= 3 and i == 0) :])
