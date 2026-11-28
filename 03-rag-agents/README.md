# Phase 3 — Enterprise RAG and Analyst Agent

The flagship project combines a read-only SQL analyst with document retrieval.
The diagram shows the intended flow; model calls, ingestion configuration, and
evaluation datasets should be wired to the target environment before use.

```text
                         +------------------------+
                         | FastAPI (/chat,/ingest)|
                         +-----------+------------+
                                     |
                         +-----------v------------+
                         | LangGraph Router       |
                         +-----+-------------+----+
                               |             |
                 +-------------v--+   +------v----------------+
                 | Read-Only SQL  |   | Qdrant Hybrid RAG Tool|
                 | Tool           |   | dense + sparse search |
                 +--------+-------+   +----------+------------+
                          |                      |
                          +----------+-----------+
                                     |
                         +-----------v------------+
                         | Synthesizer + DeepEval |
                         +------------------------+
```

## Local services

Copy the root `.env.example` to `.env`, then start Qdrant and PostgreSQL:

```bash
docker compose -f 03-rag-agents/docker-compose.yml up -d
```

Keep database access read-only in production. The starter API does not include
authentication, rate limiting, or a production model provider; add those before
deployment. Place sample PDFs and SQL seed files under `data/`.
