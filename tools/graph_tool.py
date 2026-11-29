from neo4j.exceptions import AuthError, ConfigurationError, Neo4jError, ServiceUnavailable

from knowledge_graph.connection import ConfigError, database, get_driver
from knowledge_graph.queries import INTENTS

TOOL = "query_lending_graph"
NOTE = "Demonstration graph: all products, conditions and policies are fictional, not real lender rules."


def _result(status, data=None, code=None, message=None):
    error = {"code": code, "message": message} if code else None
    return {"tool": TOOL, "status": status, "data": data, "error": error, "warnings": [NOTE] if data else []}


def query_lending_graph(intent: str, parameters: dict | None = None) -> dict:
    if intent not in INTENTS:
        return _result("error", code="invalid_intent", message=f"Unknown intent. Allowed: {sorted(INTENTS)}")
    required, cypher = INTENTS[intent]
    parameters = parameters or {}
    if not isinstance(parameters, dict):
        return _result("error", code="invalid_parameters", message="parameters must be an object")
    missing = [p for p in required if not isinstance(parameters.get(p), str) or not parameters[p].strip()]
    if missing:
        return _result("error", code="missing_parameters", message=f"Missing parameters: {missing}")
    params = {p: parameters[p].strip().upper() for p in required}  # only allowlisted keys are kept

    try:
        with get_driver() as driver:
            records, _, _ = driver.execute_query(cypher, params, database_=database(), routing_="r")
    except (ConfigError, ConfigurationError, ValueError) as exc:
        return _result("error", code="config_missing", message=str(exc))
    except (ServiceUnavailable, AuthError, OSError):
        return _result("error", code="database_unavailable", message="Cannot reach Neo4j. Is it running, and are the credentials right?")
    except Neo4jError:
        return _result("error", code="query_failed", message="Neo4j could not run the query.")

    entities, relationships, facts = {}, [], []
    for row in records:
        a, rel, b = row["a"], row["rel"], row["b"]
        for node in (a, b):
            if node is not None:
                entities[node["id"]] = {"label": next(iter(node.labels)), **dict(node)}
        if rel:
            relationships.append({"source": a["id"], "type": rel, "target": b["id"]})
            facts.append(f"{a['name']} {rel.replace('_', ' ').lower()} {b['name']}")

    data = {"intent": intent, "parameters": params, "entities": list(entities.values()),
            "relationships": relationships, "facts": facts}
    return _result("ok" if entities else "no_result", data)


DESCRIPTION = (
    "Look up FICTIONAL demo loan products, their eligibility conditions, required documents and governing policies "
    "in the Neo4j graph. Choose one intent: "
    + "; ".join(f"{name}({', '.join(req) or 'no parameters'})" for name, (req, _) in INTENTS.items())
    + ". Product ids: PROD_PERSONAL, PROD_BUSINESS. Condition ids come from product_conditions results."
)


def build_langchain_tool():
    """For M4: register with llm.bind_tools([...]) or ToolNode([...])."""
    from langchain_core.tools import StructuredTool

    return StructuredTool.from_function(query_lending_graph, name=TOOL, description=DESCRIPTION)
