# Credit Risk Assessment Assistant

An educational **Agentic AI** project that estimates credit-risk categories and helps users explore lending requirements. The application uses **LangGraph** to coordinate three tools: a machine-learning classifier, ChromaDB, and Neo4j.

> **Note:** This project is for academic demonstration only. It does not approve or reject loans and must not be used as real financial advice.

## Features

- **ML classification:** Predicts a credit-risk category from applicant financial features.
- **ChromaDB:** Searches lending documents and policies using semantic search.
- **Neo4j:** Explores relationships between loan products, eligibility conditions, and required documents.
- **LangGraph agent:** Selects tools based on the user's question and previous results. It can stop early and is limited to a maximum of five decision cycles.

## Architecture

```mermaid
flowchart TD
    A[User] --> B[LangGraph Agent]
    B --> C[ML Classifier]
    B --> D[ChromaDB Search]
    B --> E[Neo4j Query]
    C --> B
    D --> B
    E --> B
    B --> F[Final Response]
```

The three tools should work independently as well as through the agent. LangGraph manages the workflow; it is not a database.

## Tech Stack

- Python
- LangGraph
- ChromaDB
- Neo4j
- scikit-learn
- LLM provider: **add the provider/model selected by the team**

## Getting Started

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-folder>
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root and add the settings required by your implementation. For example:

```env
LLM_API_KEY=your_api_key
NEO4J_URI=your_neo4j_uri
NEO4J_USERNAME=your_username
NEO4J_PASSWORD=your_password
```

Use the variable names expected by the code. **Never commit `.env`, API keys, passwords, or private applicant data to GitHub.**

### 5. Prepare the project data

Follow the project's scripts or instructions to train/load the ML model, index the lending documents in ChromaDB, and create the Neo4j graph. Add the exact commands here once the implementation is finalized.

### 6. Run the application

Run the project's application entry point. Replace the example below with the actual command used in this repository:

```bash
python app.py
```

## Example Questions

- "Estimate the credit-risk category for this applicant."
- "What documents are required for this loan product?"
- "Find the policy information about proof of income."
- "Estimate the risk and explain the related lending requirements."

The assistant should ask for missing information when it is needed and should base its final response on tool results rather than inventing facts.

## Testing

Run the test suite with:

```bash
pytest -v
```

Test the ML, ChromaDB, and Neo4j tools independently, then test the complete LangGraph workflow, including invalid inputs, tool errors, and the five-cycle limit.

## Team

The project is divided among seven members, covering:

1. ML model and dataset
2. ChromaDB and document retrieval
3. Neo4j knowledge graph
4. LangGraph agent
5. User interface and input validation
6. Testing and responsible-use checks
7. Integration and documentation

## Limitations

Predictions depend on the selected dataset and model. Retrieved documents and graph data may be sample or educational material. Results are estimates, not lending decisions. Do not enter real personal or financial information.
