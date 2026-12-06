# Neo4j tool: lending-policy knowledge graph

The graph part of the Credit Risk Assessment Assistant. It stores a small **fictional** lending-policy
graph (loan products, eligibility conditions, required documents, policies, financial concepts) and
exposes one tool, `query_lending_graph`, that the LangGraph agent calls to look up entities and
relationships.

> All products, conditions and policies are invented for the demo. They are not real lender rules.

## Files

| File | What it does |
|---|---|
| `knowledge_graph/seed_graph.py` | **Setup script.** Creates constraints, nodes and relationships |
| `knowledge_graph/queries.py` | The allowed query intents (`INTENTS`): name, required parameters, Cypher |
| `knowledge_graph/connection.py` | Reads `NEO4J_*` settings from the environment / `.env`, opens the driver |
| `tools/graph_tool.py` | `query_lending_graph(intent, parameters)`: the tool the agent calls |
| `docs/neo4j-output/` | Screenshots of the graph in Neo4j Browser |

## Graph model

**18 nodes, 24 relationships.**

| Label | Count | Examples (id) |
|---|---|---|
| `LoanProduct` | 2 | `PROD_PERSONAL`, `PROD_BUSINESS` |
| `EligibilityCondition` | 5 | `COND_REGULAR_INCOME`, `COND_EMPLOYMENT_12M`, `COND_DTI_40`, `COND_NO_RECENT_DELAYS`, `COND_BUSINESS_2Y` |
| `RequiredDocument` | 5 | `DOC_NATIONAL_ID`, `DOC_PAYSLIPS`, `DOC_BANK_STATEMENTS`, `DOC_COMMERCIAL_REG`, `DOC_TAX_RETURNS` |
| `Policy` | 4 | `POL_AFFORDABILITY`, `POL_KYC`, `POL_CREDIT_HISTORY`, `POL_BUSINESS_LENDING` |
| `FinancialConcept` | 2 | `FC_DTI`, `FC_CREDIT_HISTORY` |

| Relationship | Pattern |
|---|---|
| `HAS_CONDITION` | `(LoanProduct)-[:HAS_CONDITION]->(EligibilityCondition)` |
| `REQUIRES_DOCUMENT` | `(LoanProduct)-[:REQUIRES_DOCUMENT]->(RequiredDocument)` |
| `GOVERNED_BY` | `(EligibilityCondition or RequiredDocument)-[:GOVERNED_BY]->(Policy)` |
| `EXPLAINS` | `(FinancialConcept)-[:EXPLAINS]->(EligibilityCondition)` |
| `RELATED_TO` | `(FinancialConcept)-[:RELATED_TO]->(FinancialConcept)` |

Every node has `id` (unique per label), `name`, `description`, `fictional = true` and `seed = "demo_v1"`.
Main path the agent can follow: **product → condition / document → policy**.

Screenshots in `docs/neo4j-output/`: `Whole-Graph.png`, `List-products.png`, `product-conditions.png`,
`Documents-for-products.png`, `product-policy-path.png`.

## Setup

1. Install Neo4j Desktop (or Neo4j Community), create a local instance, set a password and **start** it.
2. Copy `.env.example` to `.env` and fill in:

   ```env
   NEO4J_URI=bolt://localhost:7687
   NEO4J_USER=neo4j
   NEO4J_PASSWORD=<your password>
   NEO4J_DATABASE=neo4j
   ```

3. From the project root, run the setup script:

   ```powershell
   python -m knowledge_graph.seed_graph
   # Seeded 18 nodes and 24 relationships.
   ```

The script is **safe to re-run**: it first deletes only the nodes tagged `seed = "demo_v1"`, then recreates
the uniqueness constraints (`CREATE CONSTRAINT IF NOT EXISTS ... REQUIRE n.id IS UNIQUE`), nodes and
relationships with `MERGE`. Nothing else in the database is touched.

## The tool

```python
from tools.graph_tool import query_lending_graph

query_lending_graph("documents_for_product", {"product_id": "PROD_PERSONAL"})
```

The agent never writes Cypher. It picks one **intent** from this allow-list and supplies parameters:

| Intent | Parameters | Returns |
|---|---|---|
| `list_products` | none | all loan products |
| `list_policies` | none | all policies |
| `concept_relationships` | none | financial concepts and what they link to |
| `graph_overview` | none | every relationship in the graph |
| `product_conditions` | `product_id` | the product's eligibility conditions |
| `documents_for_product` | `product_id` | the product's required documents |
| `product_requirements` | `product_id` | conditions and documents together |
| `policy_for_condition` | `condition_id` | policies governing a condition |
| `explain_condition` | `condition_id` | concepts that explain a condition |
| `product_policy_path` | `product_id` | full path product → condition/document → policy |

### Output

Every call returns the same structure:

```python
{
  "tool": "query_lending_graph",
  "status": "ok",                # "ok" | "no_result" | "error"
  "data": {
    "intent": "documents_for_product",
    "parameters": {"product_id": "PROD_PERSONAL"},
    "entities": [{"label": "LoanProduct", "id": "...", "name": "...", ...}, ...],
    "relationships": [{"source": "PROD_PERSONAL", "type": "REQUIRES_DOCUMENT", "target": "DOC_NATIONAL_ID"}, ...],
    "facts": ["Demo Personal Loan (fictional) requires document National ID copy", ...]
  },
  "error": None,                 # {"code": ..., "message": ...} when status is "error"
  "warnings": ["Demonstration graph: all products, conditions and policies are fictional, ..."]
}
```

`no_result` means the query ran but matched nothing (for example an unknown product id). It is not an error.

### Errors (the tool never raises)

| `error.code` | Cause |
|---|---|
| `invalid_intent` | intent is not in the allow-list |
| `invalid_parameters` | `parameters` is not an object |
| `missing_parameters` | a required parameter is absent or empty |
| `config_missing` | `NEO4J_URI`, `NEO4J_USER` or `NEO4J_PASSWORD` not set |
| `database_unavailable` | Neo4j is not running, or wrong credentials |
| `query_failed` | Neo4j rejected the query |

### Safety

- The Cypher text comes only from `knowledge_graph/queries.py`. User or LLM text is passed as a **query
  parameter** (`$product_id`), never concatenated into Cypher, and only the allow-listed parameter names are kept.
- Parameter values are stripped and upper-cased, so `prod_personal` and `PROD_PERSONAL` are the same.
- Queries run with read routing (`routing_="r"`).

## Try it in Neo4j Browser

```cypher
MATCH (n) RETURN n LIMIT 50;                                   // whole graph

MATCH (p:LoanProduct {id: "PROD_PERSONAL"})-[r:HAS_CONDITION|REQUIRES_DOCUMENT]->(x)
RETURN p, r, x;                                                // what a product needs

MATCH path = (:LoanProduct {id: "PROD_PERSONAL"})-[:HAS_CONDITION|REQUIRES_DOCUMENT]->()-[:GOVERNED_BY]->(:Policy)
RETURN path;                                                   // product -> condition/document -> policy
```

## Tests

`required_tests/test_graph_tool.py` tests the tool on its own: the seed data is consistent, results map to
entities / relationships / facts, bad intents and parameters never reach the database, user text is never
Cypher, a stopped database gives a controlled error. The last test runs against the real database and is
skipped when Neo4j is not running.

```powershell
pytest required_tests/test_graph_tool.py -v
```
