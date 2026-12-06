import pytest
from neo4j.exceptions import ServiceUnavailable

from knowledge_graph.queries import INTENTS
from knowledge_graph.seed_graph import EDGES, NODES
from tools import graph_tool
from tools.graph_tool import query_lending_graph


class _Node(dict):
    def __init__(self, label, **p):
        super().__init__(p)
        self.labels = frozenset([label])


class _Driver:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def execute_query(self, cypher, params, **kw):
        self.calls.append((cypher, params))
        return self.rows, None, None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def test_setup_script_defines_entities_and_relationships():
    ids = {row[0] for rows in NODES.values() for row in rows}
    assert len(NODES) >= 3 and len(ids) >= 10
    assert len({rel for _, rel, _ in EDGES}) >= 3
    assert all(a in ids and b in ids for a, _, b in EDGES), "every edge must join two seeded nodes"


def test_query_returns_entities_relationships_and_facts(monkeypatch):
    p = _Node("LoanProduct", id="PROD_PERSONAL", name="Demo Personal Loan")
    c = _Node("EligibilityCondition", id="COND_DTI_40", name="DTI at most 40%")
    drv = _Driver([{"a": p, "rel": "HAS_CONDITION", "b": c}])
    monkeypatch.setattr(graph_tool, "get_driver", lambda: drv)
    r = query_lending_graph("product_conditions", {"product_id": "PROD_PERSONAL"})
    assert r["status"] == "ok"
    assert r["data"]["relationships"] == [{"source": "PROD_PERSONAL", "type": "HAS_CONDITION", "target": "COND_DTI_40"}]
    assert r["data"]["facts"] == ["Demo Personal Loan has condition DTI at most 40%"]
    assert len(r["data"]["entities"]) == 2


def test_unknown_entity_is_no_result_not_an_error(monkeypatch):
    monkeypatch.setattr(graph_tool, "get_driver", lambda: _Driver([]))
    assert query_lending_graph("product_conditions", {"product_id": "NOPE"})["status"] == "no_result"


def test_invalid_intent_and_bad_parameters_never_reach_the_database(monkeypatch):
    def boom():
        raise AssertionError("database must not be called")
    monkeypatch.setattr(graph_tool, "get_driver", boom)
    assert query_lending_graph("DROP everything")["error"]["code"] == "invalid_intent"
    assert query_lending_graph("product_conditions", {})["error"]["code"] == "missing_parameters"
    assert query_lending_graph("product_conditions", "PROD_PERSONAL")["error"]["code"] == "invalid_parameters"


def test_user_text_is_a_parameter_never_cypher(monkeypatch):
    drv = _Driver([])
    monkeypatch.setattr(graph_tool, "get_driver", lambda: drv)
    evil = "x'}) DETACH DELETE n //"
    query_lending_graph("product_conditions", {"product_id": evil})
    cypher, params = drv.calls[0]
    assert evil.upper() not in cypher and params == {"product_id": evil.upper()}


def test_database_down_is_a_controlled_error(monkeypatch):
    def down():
        raise ServiceUnavailable("no server")
    monkeypatch.setattr(graph_tool, "get_driver", down)
    r = query_lending_graph("list_products")
    assert r["status"] == "error" and r["error"]["code"] == "database_unavailable"


def test_every_intent_has_its_required_parameters_declared():
    assert all(isinstance(req, list) and cypher.strip() for req, cypher in INTENTS.values())


def test_live_neo4j():
    """Real database. Skipped when Neo4j is not running / not seeded."""
    r = query_lending_graph("list_products")
    if r["status"] == "error" and r["error"]["code"] in {"database_unavailable", "config_missing"}:
        pytest.skip("Neo4j not running")
    assert r["status"] == "ok" and r["data"]["entities"]
