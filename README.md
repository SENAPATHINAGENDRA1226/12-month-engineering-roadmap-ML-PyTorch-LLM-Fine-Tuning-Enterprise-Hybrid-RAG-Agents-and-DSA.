# AI/ML 12-Month Journey

A practical, portfolio-focused roadmap from classical machine learning to
production-oriented AI systems. Each phase builds on the skills and artifacts
from the previous one.

## Roadmap

1. **[01-ml-pytorch](01-ml-pytorch/)** — Classical ML pipelines, evaluation,
   PyTorch fundamentals, and model serving.
2. **[02-llm-finetuning](02-llm-finetuning/)** — Transformer internals,
   semantic search, and parameter-efficient QLoRA fine-tuning.
3. **[03-rag-agents](03-rag-agents/)** — An enterprise document and SQL analyst
   agent using retrieval, read-only database access, evaluation, and an API.
4. **[04-dsa-python](04-dsa-python/)** — Interview problem solving organized
   around common data-structure and algorithm patterns.
5. **[05-system-design](05-system-design/)** — ML system design exercises,
   from problem formulation through monitoring.

## Getting started

Install [uv](https://docs.astral.sh/uv/), then create the environment and
install the project dependencies:

```bash
uv sync
```

Copy `.env.example` to `.env` and fill in credentials for services you use.
Never commit `.env` or model weights. Most starter scripts can be run from the
repository root after dependency installation. For example:

```bash
uv run python 01-ml-pytorch/src/classical_pipeline.py
uv run uvicorn --app-dir 01-ml-pytorch src.serve_model:app --reload
uv run uvicorn --app-dir 03-rag-agents src.main:app --reload
```

The API and model integrations are starter templates: configure credentials,
data, and a trained model before exposing them beyond local development.

## Progress checklist

- [ ] Phase 1 — Classical ML and PyTorch
- [ ] Phase 2 — Transformer internals and fine-tuning
- [ ] Phase 3 — RAG, agents, and evaluation
- [ ] Phase 4 — Data structures and algorithms
- [ ] Phase 5 — ML system design

## Repository layout

```text
01-ml-pytorch/       Classical ML, PyTorch, and serving
02-llm-finetuning/   Transformers, semantic search, and LoRA
03-rag-agents/       Enterprise document and SQL analyst agent
04-dsa-python/       Interview practice by problem pattern
05-system-design/    ML system design template
```
