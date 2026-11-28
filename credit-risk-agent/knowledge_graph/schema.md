# Neo4j lending graph (Member 3)

Everything in this graph is **fictional demonstration data**. It is not real lender policy or law.

## Setup (once)

1. Start Neo4j 5 using **one** of these:
   - **Neo4j Desktop** (easiest on Windows): create a local DBMS, set a password, then press Start.
   - **Docker**: `docker run -d -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/your_password neo4j:5`
   - **Neo4j AuraDB Free** (cloud): copy its `neo4j+s://...` URI and password.
2. Copy `.env.example` to `.env` and fill in your values.
3. Run these from the repo root:

```bash
python -m pip install -r requirements-graph.txt
python -m knowledge_graph.seed_graph     # -> "Seeded 18 nodes and 24 relationships."
python -m pytest tests/test_graph_tool.py -v
```

The seed script is **repeatable**. Each run deletes the nodes tagged `seed: "demo_v1"` and recreates them, so running it twice gives the same graph. Run it again whenever you want to reset the graph.

## Node labels

Every node has these properties: `id` (stable and unique per label), `name`, `description`, `fictional: true`, `seed: "demo_v1"`.

| Label | IDs |
|---|---|
| `LoanProduct` | `PROD_PERSONAL`, `PROD_BUSINESS` |
| `EligibilityCondition` | `COND_REGULAR_INCOME`, `COND_EMPLOYMENT_12M`, `COND_DTI_40`, `COND_NO_RECENT_DELAYS`, `COND_BUSINESS_2Y` |
| `RequiredDocument` | `DOC_NATIONAL_ID`, `DOC_PAYSLIPS`, `DOC_BANK_STATEMENTS`, `DOC_COMMERCIAL_REG`, `DOC_TAX_RETURNS` |
| `Policy` | `POL_AFFORDABILITY`, `POL_KYC`, `POL_CREDIT_HISTORY`, `POL_BUSINESS_LENDING` |
| `FinancialConcept` | `FC_DTI`, `FC_CREDIT_HISTORY` |

**For M2:** use these same IDs in the ChromaDB document metadata, so a policy passage and its graph node refer to the same thing.

## Relationships (direction matters)

```
(LoanProduct)-[:HAS_CONDITION]->(EligibilityCondition)
(LoanProduct)-[:REQUIRES_DOCUMENT]->(RequiredDocument)
(EligibilityCondition)-[:GOVERNED_BY]->(Policy)
(RequiredDocument)-[:GOVERNED_BY]->(Policy)
(FinancialConcept)-[:EXPLAINS]->(EligibilityCondition)
(FinancialConcept)-[:RELATED_TO]->(FinancialConcept)
```

For example, `PROD_PERSONAL -REQUIRES_DOCUMENT-> DOC_PAYSLIPS -GOVERNED_BY-> POL_AFFORDABILITY`.

## Tool contract (for M4)

`query_lending_graph(intent: str, parameters: dict | None = None) -> dict`

| Intent | Parameters | Returns |
|---|---|---|
| `list_products` | none | all loan products |
| `product_conditions` | `product_id` | the product's eligibility conditions |
| `documents_for_product` | `product_id` | the documents the product requires |
| `product_requirements` | `product_id` | conditions and documents together |
| `policy_for_condition` | `condition_id` | the policy that governs a condition |
| `explain_condition` | `condition_id` | the financial concept that explains a condition |
| `product_policy_path` | `product_id` | product → condition/document → policy paths (for explaining how they connect) |

IDs are case-insensitive. Any other intent, and any extra parameter, is rejected or dropped before Neo4j is called.

**Example call:** `query_lending_graph("documents_for_product", {"product_id": "PROD_PERSONAL"})`

```json
{
  "tool": "query_lending_graph",
  "status": "ok",
  "data": {
    "intent": "documents_for_product",
    "parameters": {"product_id": "PROD_PERSONAL"},
    "entities": [
      {"label": "LoanProduct", "id": "PROD_PERSONAL", "name": "Demo Personal Loan (fictional)", "...": "..."},
      {"label": "RequiredDocument", "id": "DOC_BANK_STATEMENTS", "name": "6 months of bank statements", "...": "..."}
    ],
    "relationships": [
      {"source": "PROD_PERSONAL", "type": "REQUIRES_DOCUMENT", "target": "DOC_BANK_STATEMENTS"},
      {"source": "PROD_PERSONAL", "type": "REQUIRES_DOCUMENT", "target": "DOC_NATIONAL_ID"},
      {"source": "PROD_PERSONAL", "type": "REQUIRES_DOCUMENT", "target": "DOC_PAYSLIPS"}
    ],
    "facts": [
      "Demo Personal Loan (fictional) requires document 6 months of bank statements",
      "Demo Personal Loan (fictional) requires document National ID copy",
      "Demo Personal Loan (fictional) requires document Last 3 payslips"
    ]
  },
  "error": null,
  "warnings": ["Demonstration graph: all products, conditions and policies are fictional, not real lender rules."]
}
```

**For M5:** show `facts` as bullet points. `entities` and `relationships` can also be drawn as a small graph.

| `status` / `error.code` | Meaning |
|---|---|
| `ok` | results found |
| `no_result` | valid query but nothing matched (for example an unknown product ID). Not an error. |
| `invalid_intent` | intent not in the allowlist |
| `missing_parameters` / `invalid_parameters` | a required ID is missing, or parameters isn't an object |
| `config_missing` | `NEO4J_*` environment variables are not set |
| `database_unavailable` | Neo4j is not running, or the password is wrong |
| `query_failed` | Neo4j returned an error |

**Registering it with LangGraph:** `from tools.graph_tool import build_langchain_tool`. Then pass `build_langchain_tool()` to `llm.bind_tools([...])` or `ToolNode([...])`.

## Viva answers

- **Why use a graph?** The questions are about relationships: which documents a product needs, and which policy governs a condition. A graph stores those links directly and answers them with one path match, instead of the LLM guessing from text.
- **Why allowlisted intents and parameters?** The LLM never writes Cypher. It can only pick one of 7 fixed queries, and user text only enters as a `$parameter` value, so it can't change the query (no Cypher injection). Labels and relationship types in the seed script come from constants, never from input.
- **Why is the seed repeatable?** It deletes everything tagged `seed: demo_v1`, then uses `MERGE` by `id`, with a unique constraint on `id`. Running it twice gives the same graph.
