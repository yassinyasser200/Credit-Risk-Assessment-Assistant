"""Neo4j graph-tool interface; database integration is intentionally pending."""


def query_lending_graph(intent, parameters=None):
    """Callable placeholder until the team's Neo4j schema and connection are ready."""
    if not isinstance(intent, str) or not intent.strip():
        return {
            "tool": "query_lending_graph",
            "status": "error",
            "data": {"code": "INVALID_INPUT", "message": "intent must be a non-empty string."},
            "warnings": [],
        }
    if parameters is not None and not isinstance(parameters, dict):
        return {
            "tool": "query_lending_graph",
            "status": "error",
            "data": {"code": "INVALID_INPUT", "message": "parameters must be an object."},
            "warnings": [],
        }
    return {
        "tool": "query_lending_graph",
        "status": "error",
        "data": {
            "code": "NEO4J_NOT_CONFIGURED",
            "message": "The Neo4j schema, seed data, and connection are not implemented yet.",
        },
        "warnings": [],
    }