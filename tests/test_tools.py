import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from agent.tools_registry import load_tools
from tools.graph_tool import query_lending_graph
from tools.ml_tool import predict_credit_risk
from tools.rag_tool import search_lending_docs


class ToolContractTests(unittest.TestCase):
    def test_registry_loads_three_callable_tools(self):
        tools = load_tools()
        self.assertEqual(set(tools), {
            "predict_credit_risk", "search_lending_docs", "query_lending_graph"
        })
        self.assertTrue(all(callable(tool) for tool in tools.values()))

    def test_ml_rejects_empty_features(self):
        result = predict_credit_risk({})
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["data"]["code"], "INVALID_INPUT")

    def test_ml_reports_missing_model_without_fabricating_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = os.path.join(directory, "missing.joblib")
            with patch.dict(os.environ, {"CREDIT_RISK_MODEL_PATH": model_path}):
                result = predict_credit_risk({"income": 50000})
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["data"]["code"], "MODEL_NOT_FOUND")

    def test_ml_returns_prediction_from_loaded_pipeline(self):
        model = types.SimpleNamespace(
            feature_names_in_=["income"],
            model_version="test-model",
            predict=lambda frame: ["low"],
        )
        joblib_module = types.ModuleType("joblib")
        joblib_module.load = lambda path: model
        pandas_module = types.ModuleType("pandas")
        pandas_module.DataFrame = lambda rows: rows
        with tempfile.TemporaryDirectory() as directory:
            model_path = os.path.join(directory, "model.joblib")
            with open(model_path, "wb") as model_file:
                model_file.write(b"test artifact")
            with patch.dict(os.environ, {"CREDIT_RISK_MODEL_PATH": model_path}), \
                 patch.dict(sys.modules, {"joblib": joblib_module, "pandas": pandas_module}):
                result = predict_credit_risk({"income": 50000})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["data"]["risk_label"], "low")
        self.assertEqual(result["data"]["model_version"], "test-model")

    def test_ml_rejects_features_outside_model_schema(self):
        model = types.SimpleNamespace(feature_names_in_=["income"])
        joblib_module = types.ModuleType("joblib")
        joblib_module.load = lambda path: model
        pandas_module = types.ModuleType("pandas")
        pandas_module.DataFrame = lambda rows: rows
        with tempfile.TemporaryDirectory() as directory:
            model_path = os.path.join(directory, "model.joblib")
            with open(model_path, "wb") as model_file:
                model_file.write(b"test artifact")
            with patch.dict(os.environ, {"CREDIT_RISK_MODEL_PATH": model_path}), \
                 patch.dict(sys.modules, {"joblib": joblib_module, "pandas": pandas_module}):
                result = predict_credit_risk({"monthly_debt": 1000})
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["data"]["code"], "INVALID_FEATURES")
        self.assertEqual(result["data"]["missing"], ["income"])
        self.assertEqual(result["data"]["unknown"], ["monthly_debt"])

    def test_rag_validates_query_and_top_k(self):
        self.assertEqual(search_lending_docs(" ")["data"]["code"], "INVALID_INPUT")
        self.assertEqual(search_lending_docs("loan", True)["data"]["code"], "INVALID_INPUT")

    def test_rag_reports_unconfigured_store(self):
        with tempfile.TemporaryDirectory() as directory:
            store_path = os.path.join(directory, "missing")
            with patch.dict(os.environ, {"CHROMA_PERSIST_DIRECTORY": store_path}):
                result = search_lending_docs("loan eligibility")
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["data"]["code"], "VECTOR_STORE_NOT_FOUND")

    def test_rag_returns_passages_and_source_metadata(self):
        collection = types.SimpleNamespace(query=lambda **kwargs: {
            "documents": [["Income verification is required."]],
            "metadatas": [[{"source_id": "policy-1", "title": "Sample Policy", "section": "2.1"}]],
            "distances": [[0.12]],
            "ids": [["chunk-1"]],
        })
        chromadb_module = types.ModuleType("chromadb")
        chromadb_module.PersistentClient = lambda path: types.SimpleNamespace(
            get_collection=lambda name: collection
        )
        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, "chroma.sqlite3"), "wb") as database:
                database.write(b"mock")
            with patch.dict(os.environ, {
                "CHROMA_PERSIST_DIRECTORY": directory,
                "CHROMA_COLLECTION_NAME": "lending_documents",
            }), patch.dict(sys.modules, {"chromadb": chromadb_module}):
                result = search_lending_docs("income verification")
        self.assertEqual(result["status"], "ok")
        match = result["data"]["matches"][0]
        self.assertEqual(match["text"], "Income verification is required.")
        self.assertEqual(match["source_id"], "policy-1")
        self.assertEqual(match["title"], "Sample Policy")
        self.assertEqual(match["section"], "2.1")

    def test_rag_returns_no_result_status_for_empty_query_response(self):
        collection = types.SimpleNamespace(query=lambda **kwargs: {
            "documents": [[]], "metadatas": [[]], "distances": [[]], "ids": [[]],
        })
        chromadb_module = types.ModuleType("chromadb")
        chromadb_module.PersistentClient = lambda path: types.SimpleNamespace(
            get_collection=lambda name: collection
        )
        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, "chroma.sqlite3"), "wb") as database:
                database.write(b"mock")
            with patch.dict(os.environ, {"CHROMA_PERSIST_DIRECTORY": directory}), \
                 patch.dict(sys.modules, {"chromadb": chromadb_module}):
                result = search_lending_docs("unknown topic")
        self.assertEqual(result["status"], "no_result")
        self.assertEqual(result["data"]["matches"], [])

    def test_graph_placeholder_is_callable_and_explicit(self):
        result = query_lending_graph("required documents", {})
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["data"]["code"], "NEO4J_NOT_CONFIGURED")


if __name__ == "__main__":
    unittest.main()