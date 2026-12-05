# TODOs

- [x] **T1**: Initialize repository scaffold, `pyproject.toml`, and `uv` Python 3.12 environment (`torch`, `transformers`, `pydantic`, `pytest`) — DONE (`torch 2.15.0`, `transformers 5.26.0`, `pydantic 2.14.4`)
- [x] **T2**: Implement versioned `GraphIR` Pydantic schema (`schema.py`) and schema validation tests — DONE (2/2 tests passed, ruff clean)
- [x] **T3**: Implement zero-weight config loader, `init_params_on_meta`, representative layer folding, and Prefill/Decode/Multimodal wrappers (`meta_loader.py`) — DONE (5/5 tests passed, verified exact param counts on Qwen2/Gemma3/DeepSeek-V3/SigLIP)
- [x] **T4**: Implement FX tracer (`torch.export` + `draft_export` fallback) with exact per-op `inputs[]`/`outputs[]` shape extraction and `module`/`aten` granularity (`tracer.py`) — DONE (6/6 multi-architecture tests passed, ruff clean)
- [x] **T5**: Implement `GraphIR` JSON + `Model Explorer` `GraphCollection` JSON exporters, PyO3-friendly public API, and CLI (`exporter.py`, `__init__.py`, `cli.py`) — DONE (16/16 tests passed, ruff clean)
- [x] **T6**: Run comprehensive unit tests (GQA, MoE, Hybrid Sliding/Full, Decode KV Cache, Multimodal) and real Hugging Face config end-to-end verification — DONE (16/16 offline tests + 6 live HF repos verified: Qwen2.5-7B, Qwen3-30B-A3B, Qwen3.5-2B, Qwen2.5-VL-7B, DeepSeek-V3 671B, SigLIP-SO400M)
