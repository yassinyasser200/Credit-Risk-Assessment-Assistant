# ChromaDB tool: lending-document search

The retrieval part of the Credit Risk Assessment Assistant. Eight public lending articles are split into
chunks, embedded and stored in ChromaDB. The tool `search_lending_docs` finds the passages most similar in
meaning to a question, and the LangGraph agent uses them to ground its answers.

## Files

| File | What it does |
|---|---|
| `rag/corpus/` | The 8 source PDFs |
| `rag/source_register.csv` | One row per PDF: id, title, type, URL, date, public/fictional flag, file name |
| `rag/config.py` | Paths, collection name, embedding model, chunk size, default `top_k` |
| `rag/ingest.py` | Loads PDFs, chunks, embeds and stores them in Chroma |
| `rag/chroma_store/` | The persisted vector store (already built) |
| `tools/rag_tool.py` | `search_lending_docs(query, top_k)`: the tool the agent calls |
| `ask.py` | Small RAG-only demo: retrieve, then answer with the LLM from the passages only |

## Pipeline

```
PDF -> PyPDFLoader (one document per page) -> RecursiveCharacterTextSplitter -> Ollama embeddings -> Chroma
```

| Setting | Value |
|---|---|
| Embedding model | `nomic-embed-text` via Ollama (`OLLAMA_EMBED_MODEL`), 768-dimensional vectors |
| Chunk size / overlap | 800 / 100 characters |
| Collection | `lending_docs` in `rag/chroma_store/` |
| Default results | `top_k = 4` |
| Stored chunks | **140** |

Pages with no text are skipped. Each chunk keeps its metadata: `source` (file), `page`, `title` and others.

### Sources

All are public educational articles (see `source_register.csv` for URLs and dates).

| ID | Document | Chunks |
|---|---|---|
| SRC001 | Credit discrimination is illegal (CFPB) | 9 |
| SRC002 | How to Improve Your Credit Score Fast | 30 |
| SRC003 | Personal Loan Requirements to Know Before You Apply | 30 |
| SRC004 | What Are the Different Types of Loans (Wells Fargo) | 18 |
| SRC005 | What Credit Score Is Needed for a Personal Loan | 20 |
| SRC006 | Consolidating credit card debt (CFPB) | 12 |
| SRC007 | What is a debt-to-income ratio (CFPB) | 4 |
| SRC008 | What is creditworthiness (U.S. Bank) | 17 |

## Setup

1. Install Ollama and pull the embedding model:

   ```powershell
   ollama pull nomic-embed-text
   ```

2. Set `OLLAMA_EMBED_MODEL=nomic-embed-text` and `OLLAMA_BASE_URL=http://localhost:11434` in `.env`.
3. The vector store is already built, so nothing else is needed. To **rebuild it from the PDFs**:

   ```powershell
   python -c "from rag.ingest import main; main(rebuild=True)"
   # Stored 140 chunks in Chroma.
   ```

   `python -m rag.ingest` on its own only fills an **empty** store; if chunks already exist it just reports
   the count and changes nothing.

The embedding model used to build the store must be the same one used at search time, otherwise the
vectors are not comparable.

## The tool

```python
from tools.rag_tool import search_lending_docs

search_lending_docs("What is a debt-to-income ratio?", top_k=4)
```

### Output

```python
{
  "status": "ok",
  "data": {
    "query": "What is a debt-to-income ratio?",
    "matches": [
      {"text": "<passage>", "source": "<pdf file>", "page": 0},   # up to top_k, most similar first
      ...
    ]
  },
  "warnings": []
}
```

| `status` | Meaning |
|---|---|
| `ok` | at least one passage found |
| `no_match` | the search ran but found nothing relevant |
| `error` | empty query, empty vector store, or the search failed (Ollama not running, ...). `warnings` says why |

The tool never raises. The agent wrapper (`tools/registry.py`) maps `no_match` to the common `no_result`
status. `page` is zero-based (page 0 is the first page of the PDF).

> Note: `source` is the path stored when the index was built, so it may be an absolute path from the machine
> that built it. Rebuild the store (command above) if you want paths from your own machine.

## Try it

```powershell
python ask.py "What credit score do I need for a personal loan?"
```

Retrieves the top passages, then asks the LLM (`OLLAMA_MODEL`) to answer **only** from them, or say it
doesn't know.

## Use it for

Explanations and general guidance: credit scores, debt-to-income ratio, loan types, creditworthiness,
debt consolidation, credit discrimination, improving a score. Questions about the demo products' conditions,
required documents or policies go to the Neo4j tool instead.

## Tests

`required_tests/test_rag_tool.py` tests the tool on its own:
- the persisted store holds documents, metadata and embeddings (reads Chroma directly, no Ollama needed);
- an empty query is a controlled error;
- result shape (`text`, `source`, `page`), no-match, empty-store and search-failure handling;
- a live semantic search, skipped when Ollama is not running.

```powershell
pytest required_tests/test_rag_tool.py -v
```
