
TRIPLE = " RETURN a, type(r) AS rel, b ORDER BY b.id"

INTENTS = {
    "list_products": (
        [], "MATCH (a:LoanProduct) RETURN a, null AS rel, null AS b ORDER BY a.id"),
    "list_policies": (
        [], "MATCH (a:Policy) RETURN a, null AS rel, null AS b ORDER BY a.id"),
    "concept_relationships": (
        [], "MATCH (a:FinancialConcept)-[r]->(b) RETURN a, type(r) AS rel, b ORDER BY a.id, b.id"),
    "graph_overview": (
        [], "MATCH (a)-[r]->(b) RETURN a, type(r) AS rel, b ORDER BY a.id, type(r), b.id"),
    "product_conditions": (
        ["product_id"], "MATCH (a:LoanProduct {id: $product_id})-[r:HAS_CONDITION]->(b:EligibilityCondition)" + TRIPLE),
    "documents_for_product": (
        ["product_id"], "MATCH (a:LoanProduct {id: $product_id})-[r:REQUIRES_DOCUMENT]->(b:RequiredDocument)" + TRIPLE),
    "product_requirements": (
        ["product_id"], "MATCH (a:LoanProduct {id: $product_id})-[r:HAS_CONDITION|REQUIRES_DOCUMENT]->(b)" + TRIPLE),
    "policy_for_condition": (
        ["condition_id"], "MATCH (a:EligibilityCondition {id: $condition_id})-[r:GOVERNED_BY]->(b:Policy)" + TRIPLE),
    "explain_condition": (
        ["condition_id"], "MATCH (a:FinancialConcept)-[r:EXPLAINS]->(b:EligibilityCondition {id: $condition_id})" + TRIPLE),
    # Path explanation (stretch goal): product -> condition/document -> policy
    "product_policy_path": (
        ["product_id"],
        "MATCH path = (:LoanProduct {id: $product_id})-[:HAS_CONDITION|REQUIRES_DOCUMENT]->()-[:GOVERNED_BY]->(:Policy) "
        "UNWIND relationships(path) AS r WITH DISTINCT r "
        "RETURN startNode(r) AS a, type(r) AS rel, endNode(r) AS b ORDER BY a.id, b.id"),
}
