"""ChromaDB lending-document retrieval adapter."""

import os
from pathlib import Path


TOOL_NAME = "search_lending_docs"
DEFAULT_STORE_PATH = Path(__file__).resolve().parents[1] / "rag" / "chroma_store"
DEFAULT_COLLECTION = "lending_documents"


def _result(status, data, warnings=None):
    return {"tool": TOOL_NAME, "status": status, "data": data, "warnings": warnings or []}


def search_lending_docs(query, top_k=4):
    """Retrieve source-tagged passages from the configured persistent Chroma collection."""
    if not isinstance(query, str) or not query.strip():
        return _result("error", {"code": "INVALID_INPUT", "message": "query must be a non-empty string."})
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 20:
        return _result("error", {"code": "INVALID_INPUT", "message": "top_k must be an integer from 1 to 20."})

    store_path = Path(os.getenv("CHROMA_PERSIST_DIRECTORY", str(DEFAULT_STORE_PATH)))
    collection_name = os.getenv("CHROMA_COLLECTION_NAME", DEFAULT_COLLECTION)
    if not store_path.is_dir() or not (store_path / "chroma.sqlite3").is_file():
        return _result("error", {
            "code": "VECTOR_STORE_NOT_FOUND",
            "message": "No persistent Chroma database is configured.",
            "expected_path": str(store_path),
        })

    try:
        import chromadb
    except ImportError:
        return _result("error", {
            "code": "DEPENDENCY_MISSING",
            "message": "Install chromadb to search the vector store.",
        })

    try:
        client = chromadb.PersistentClient(path=str(store_path))
        collection = client.get_collection(name=collection_name)
        response = collection.query(
            query_texts=[query.strip()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
    except Exception:
        return _result("error", {
            "code": "CHROMA_QUERY_FAILED",
            "message": "The Chroma collection is unavailable or the query failed.",
            "collection": collection_name,
        })

    documents = (response.get("documents") or [[]])[0] or []
    metadatas = (response.get("metadatas") or [[]])[0] or []
    distances = (response.get("distances") or [[]])[0] or []
    ids = (response.get("ids") or [[]])[0] or []
    matches = []
    for index, text in enumerate(documents):
        metadata = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
        matches.append({
            "text": text,
            "source_id": metadata.get("source_id", ids[index] if index < len(ids) else None),
            "title": metadata.get("title"),
            "section": metadata.get("section"),
            "metadata": metadata,
            "distance": distances[index] if index < len(distances) else None,
        })

    status = "ok" if matches else "no_result"
    return _result(status, {"query": query.strip(), "matches": matches})