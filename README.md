# Credit Risk Assessment Assistant

Educational prototype for credit-risk estimates and lending-information retrieval. It is not a lending approval system and must not be used to make decisions about real applicants.

## Current status

The LangGraph agent and callable tool interfaces are present. The ML adapter requires a saved scikit-learn pipeline, and the RAG adapter requires an initialized persistent Chroma collection. Those assets are not currently present in this workspace, so the adapters return explicit configuration errors until they are added. The Neo4j tool is a callable placeholder and always reports `NEO4J_NOT_CONFIGURED` until the graph schema, data, and connection are implemented.

## Setup

Use Python 3.10 or newer. From the repository root, install dependencies:

```powershell
python -m pip install -r requirements.txt
```

The agent uses Ollama by default. Install and start Ollama separately, then pull the configured model (default `qwen3.5:9b`). Set `OLLAMA_MODEL` and `OLLAMA_BASE_URL` if your local setup differs.

## Configuration

Environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_MODEL` | `qwen3.5:9b` | Ollama chat model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_NUM_CTX` | `8192` | Model context size |
| `AGENT_LOG` | `logs/agent_log.jsonl` | Agent action log path |
| `CREDIT_RISK_MODEL_PATH` | `ml/artifacts/credit_risk_pipeline.joblib` | Trusted serialized scikit-learn pipeline |
| `CHROMA_PERSIST_DIRECTORY` | `rag/chroma_store` | Persistent Chroma database directory |
| `CHROMA_COLLECTION_NAME` | `lending_documents` | Existing Chroma collection name |

Only load model artifacts you trust. Use synthetic or anonymized profiles; do not put personal identifiers or secrets in prompts or logs.

## Run

From the repository root:

```powershell
python -m agent.graph
```

Enter `exit` or `quit` to stop. The graph makes at most five LLM decision cycles, can stop early, and logs tool actions. Tool adapters return structured errors when required assets or services are unavailable.

## Tool interfaces

- `predict_credit_risk(features)`: loads the configured pipeline and returns a risk label, model version, and used features. It rejects empty inputs and, when the model exposes `feature_names_in_`, missing or unknown feature names.
- `search_lending_docs(query, top_k=4)`: searches an existing Chroma collection and returns passages with source metadata and distances. It returns `no_result` for an empty result set.
- `query_lending_graph(intent, parameters=None)`: callable placeholder until Neo4j is implemented; currently returns `NEO4J_NOT_CONFIGURED`.

All tools use the result envelope `tool`, `status`, `data`, and `warnings`. The adapters do not fabricate predictions, documents, or graph facts.

## Test

Run the local contract and mocked-agent tests:

```powershell
python -m unittest discover -s tests -v
```

The tests do not require a live Ollama, ChromaDB, or Neo4j service. End-to-end tool success tests still require a trained model artifact and populated Chroma collection. Add Neo4j integration tests when its schema and implementation are ready.