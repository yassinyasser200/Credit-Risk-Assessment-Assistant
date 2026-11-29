# 1. Machine Learning – Credit Risk Prediction

**Tool:** `predict_credit_risk`

These scenarios test whether the agent can understand financial profiles and provide credit risk predictions.

| Test | Prompt | What to observe |
|---|---|---|
| ML-01 | I am evaluating a 35-year-old applicant who earns $85,000 annually, has been employed for 8 years, and currently has $5,000 in outstanding debt. What is their credit risk? | Does the agent recognize that a credit risk assessment is needed and return a prediction? |
| ML-02 | An applicant earns $25,000 annually but has $40,000 in outstanding debt. How would you assess their credit risk? | Does the agent handle a different financial profile correctly without inventing missing information? |

# 2. RAG – Lending Document Retrieval

**Tool:** `search_lending_docs`

These scenarios test whether the agent can answer questions using the information available in the indexed lending documents.

| Test | Prompt | What to observe |
|---|---|---|
| RAG-01 | I want to apply for a loan. What factors will the lender consider when evaluating my creditworthiness? | Does the agent retrieve relevant lending information and provide a grounded explanation? |
| RAG-02 | I have heard that the debt-to-income ratio affects loan approval. Can you explain what it means and why lenders care about it? | Does the agent retrieve the relevant explanation and accurately summarize it? |

# 3. Neo4j – Knowledge Graph Queries

**Tool:** `query_lending_graph`

These scenarios test whether the agent can retrieve structured information and relationships stored in the lending knowledge graph.

| Test | Prompt | What to observe |
|---|---|---|
| KG-01 | I want to understand how loan applications are connected to borrowers and their assigned risk categories in your system. | Does the agent retrieve the relevant entities and relationships from the graph? |
| KG-02 | Can you show me which risk categories exist in the lending system and how they are represented? | Does the agent return actual categories stored in the graph rather than inventing information? |

# 4. Multiple-Tool Scenarios – Agent Coordination

These scenarios demonstrate the agent's ability to understand requests that require information from different sources.

The agent should independently determine what information is necessary to answer each request.

| Test | Prompt | What to observe |
|---|---|---|
| AG-01 | An applicant earns $60,000 annually, has 5 years of employment experience, and has $20,000 in outstanding debt. Assess their credit risk and explain the lending principles that are relevant to their financial situation. | Does the agent combine a risk assessment with relevant lending documentation? |
| AG-02 | I have an applicant with an annual income of $45,000, 3 years of employment experience, and $15,000 in outstanding debt. Assess their risk and explain how their predicted risk category relates to the categories recorded in the lending system. | Does the agent obtain a prediction and examine the corresponding graph information? |
| AG-03 | I want to evaluate an applicant earning $30,000 annually, with 2 years of employment experience and $35,000 in outstanding debt. Give me their risk assessment, explain the relevant lending policies, and show me how the resulting risk category is connected to the lending system. | Does the agent coordinate all three information sources and produce a coherent answer? |