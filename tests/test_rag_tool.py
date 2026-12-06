import chromadb
import pytest

from rag import config
from tools import rag_tool
from tools.rag_tool import search_lending_docs


def test_documents_and_embeddings_are_stored_in_chroma():
    """Reads the persisted store directly: no Ollama needed."""
    col = chromadb.PersistentClient(path=config.DB_DIR).get_collection(config.COLLECTION_NAME)
    assert col.count() > 0
    got = col.get(limit=1, include=["documents", "metadatas", "embeddings"])
    assert got["documents"][0].strip()
    assert got["metadatas"][0].get("source")
    assert len(got["embeddings"][0]) > 0


def test_empty_query_is_a_controlled_error():
    for q in ["", "   ", None]:
        assert search_lending_docs(q)["status"] == "error"


class _Doc:
    def __init__(self, text, source, page):
        self.page_content, self.metadata = text, {"source": source, "page": page}


class _Store:
    def __init__(self, docs=(), count=1, boom=False):
        self.docs, self.boom = list(docs), boom
        self._collection = type("C", (), {"count": lambda _s: count})()

    def as_retriever(self, search_kwargs):
        store = self
        return type("R", (), {"invoke": lambda _s, q: (_ for _ in ()).throw(RuntimeError("down"))
                              if store.boom else store.docs[: search_kwargs["k"]]})()


def test_results_have_text_source_and_page(monkeypatch):
    monkeypatch.setattr(rag_tool, "get_store", lambda: _Store([_Doc("DTI explained", "dti.pdf", 2)]))
    r = search_lending_docs("what is dti")
    assert r["status"] == "ok"
    assert r["data"]["matches"] == [{"text": "DTI explained", "source": "dti.pdf", "page": 2}]


def test_no_match_empty_store_and_backend_failure_are_controlled(monkeypatch):
    monkeypatch.setattr(rag_tool, "get_store", lambda: _Store([]))
    assert search_lending_docs("x")["status"] == "no_match"
    monkeypatch.setattr(rag_tool, "get_store", lambda: _Store(count=0))
    assert search_lending_docs("x")["status"] == "error"
    monkeypatch.setattr(rag_tool, "get_store", lambda: _Store(boom=True))
    assert search_lending_docs("x")["status"] == "error"


def test_live_semantic_search():
    """Real embeddings + real store. Skipped when Ollama is not running."""
    try:
        r = search_lending_docs("What is a debt-to-income ratio?")
    except Exception as exc:
        pytest.skip(f"Ollama unavailable: {exc}")
    if r["status"] == "error":
        pytest.skip(f"Ollama unavailable: {r['warnings']}")
    assert r["status"] == "ok" and r["data"]["matches"]
    assert all(m["source"] for m in r["data"]["matches"])
