import os
import re

import pytest

from knowledge_graph.queries import INTENTS
from knowledge_graph.seed_graph import EDGES, NODES
from tools import graph_tool
from tools.graph_tool import query_lending_graph


class FakeNode(dict):
    def __init__(self, label, **props):
        super().__init__(props)
        self.labels = frozenset([label])


class FakeDriver:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def execute_query(self, cypher, params, **kwargs):
        self.calls.append((cypher, params))
        return self.rows, None, None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


PRODUCT = FakeNode("LoanProduct", id="PROD_PERSONAL", name="Demo Personal Loan (fictional)")
COND = FakeNode("EligibilityCondition", id="COND_DTI_40", name="Installment at most 40% of income")


@pytest.fixture
def fake(monkeypatch):
    def install(rows):
        driver = FakeDriver(rows)
        monkeypatch.setattr(graph_tool, "get_driver", lambda: driver)
        return driver
    return install


def test_known_result(fake):
    driver = fake([{"a": PRODUCT, "rel": "HAS_CONDITION", "b": COND}])
    r = query_lending_graph("product_conditions", {"product_id": "PROD_PERSONAL"})
    assert r["status"] == "ok"
    assert r["data"]["relationships"] == [{"source": "PROD_PERSONAL", "type": "HAS_CONDITION", "target": "COND_DTI_40"}]
    assert r["data"]["facts"] == ["Demo Personal Loan (fictional) has condition Installment at most 40% of income"]
    assert {e["label"] for e in r["data"]["entities"]} == {"LoanProduct", "EligibilityCondition"}
    assert driver.calls[0][1] == {"product_id": "PROD_PERSONAL"}


def test_empty_result_is_not_an_error(fake):
    fake([])
    r = query_lending_graph("product_conditions", {"product_id": "PROD_DOES_NOT_EXIST"})
    assert r["status"] == "no_result" and r["data"]["entities"] == [] and r["error"] is None


def test_invalid_intent_never_reaches_neo4j(fake):
    driver = fake([])
    r = query_lending_graph("MATCH (n) DETACH DELETE n")
    assert r["status"] == "error" and r["error"]["code"] == "invalid_intent"
    assert driver.calls == []


def test_missing_parameter(fake):
    driver = fake([])
    for params in (None, {}, {"product_id": ""}, {"product_id": 5}):
        assert query_lending_graph("product_conditions", params)["error"]["code"] == "missing_parameters"
    assert query_lending_graph("product_conditions", "PROD_PERSONAL")["error"]["code"] == "invalid_parameters"
    assert driver.calls == []


def test_user_text_is_a_parameter_not_cypher(fake):
    driver = fake([])
    evil = "x'}) DETACH DELETE n //"
    query_lending_graph("product_conditions", {"product_id": evil, "extra": "ignored"})
    cypher, params = driver.calls[0]
    assert cypher == INTENTS["product_conditions"][1]   # Cypher text unchanged
    assert params == {"product_id": evil.upper()}       # value travels separately; extra key dropped


def test_ids_are_case_insensitive(fake):
    driver = fake([])
    query_lending_graph("product_conditions", {"product_id": " prod_personal "})
    assert driver.calls[0][1] == {"product_id": "PROD_PERSONAL"}


def test_missing_config(monkeypatch):
    for key in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    assert query_lending_graph("list_products")["error"]["code"] == "config_missing"


def test_database_unavailable(monkeypatch):
    monkeypatch.setenv("NEO4J_URI", "bolt://127.0.0.1:1")  # nothing listens on port 1
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "x")
    assert query_lending_graph("list_products")["error"]["code"] == "database_unavailable"


def test_every_query_uses_only_its_declared_parameters():
    assert len(INTENTS) >= 4
    for name, (required, cypher) in INTENTS.items():
        assert set(re.findall(r"\$(\w+)", cypher)) == set(required), name


def test_seed_data_is_connected():
    ids = {row[0] for rows in NODES.values() for row in rows}
    assert all(a in ids and b in ids for a, _, b in EDGES)
    for pid, *_ in NODES["LoanProduct"]:
        rels = {rel for a, rel, _ in EDGES if a == pid}
        assert {"HAS_CONDITION", "REQUIRES_DOCUMENT"} <= rels, pid
    for cid, *_ in NODES["EligibilityCondition"]:
        assert any(a == cid and rel == "GOVERNED_BY" for a, rel, _ in EDGES), cid


def test_langchain_tool(fake):
    pytest.importorskip("langchain_core")
    fake([{"a": PRODUCT, "rel": None, "b": None}])
    tool = graph_tool.build_langchain_tool()
    assert tool.name == "query_lending_graph" and "product_requirements" in tool.description
    assert tool.invoke({"intent": "list_products"})["status"] == "ok"


@pytest.mark.skipif(not os.getenv("NEO4J_URI"), reason="set NEO4J_URI to run against a real Neo4j")
def test_live_neo4j():
    from knowledge_graph.seed_graph import seed

    seed()
    seed()  # second run must not duplicate anything
    products = query_lending_graph("list_products")
    assert [e["id"] for e in products["data"]["entities"]] == ["PROD_BUSINESS", "PROD_PERSONAL"]
    docs = query_lending_graph("documents_for_product", {"product_id": "PROD_PERSONAL"})
    assert len(docs["data"]["relationships"]) == 3
    assert query_lending_graph("policy_for_condition", {"condition_id": "COND_DTI_40"})["data"]["facts"] == [
        "Installment at most 40% of income governed by Affordability policy (fictional)"]
    assert query_lending_graph("explain_condition", {"condition_id": "COND_DTI_40"})["status"] == "ok"
    assert query_lending_graph("product_requirements", {"product_id": "PROD_BUSINESS"})["status"] == "ok"
    path = query_lending_graph("product_policy_path", {"product_id": "PROD_PERSONAL"})
    assert {r["type"] for r in path["data"]["relationships"]} == {"HAS_CONDITION", "REQUIRES_DOCUMENT", "GOVERNED_BY"}
    assert query_lending_graph("product_conditions", {"product_id": "NOPE"})["status"] == "no_result"



@pytest.mark.skipif(not os.getenv("NEO4J_URI"), reason="set NEO4J_URI to run against a real Neo4j")
def test_extended_graph_intents_live():
    assert query_lending_graph("list_policies")["status"] == "ok"
    concepts = query_lending_graph("concept_relationships")
    assert concepts["status"] == "ok"
    assert any(r["type"] == "RELATED_TO" for r in concepts["data"]["relationships"])
    overview = query_lending_graph("graph_overview")
    assert overview["status"] == "ok" and len(overview["data"]["relationships"]) == 24
