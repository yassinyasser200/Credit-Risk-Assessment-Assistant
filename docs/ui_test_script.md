# UI manual test script and demo (Member 5)

Automated part: `pytest tests/test_ui_smoke.py -v` (16 tests, fake agent, no services needed).

The manual part below runs against the real agent. Start the UI with `python app.py` (or
`.\scripts\start_ui.ps1`) and open http://127.0.0.1:8501. Tick a box when the expected result is
seen.

## A. Landing and responsible use

| # | Step | Expected |
|---|---|---|
| A1 | Open the page. | The 3D scene loads and the landing screen says **"Educational demo — not a lender"**. The *Enter* button is disabled. |
| A2 | Tick the acknowledgement, click *Enter the assistant*. | The camera moves in and the Assistant view opens. The first chat message is the educational-demo notice. |
| A3 | Look at the header and footer. | An *Educational demo* badge is shown, and the footer repeats that this is not a lending decision. |

## B. Happy path (one tool each)

| # | Question | Expected |
|---|---|---|
| B1 | `What documents does the personal loan require?` | Reply marked *Answer*, chip *Neo4j*. The inspector's **Graph facts** section lists 3 documents and the "fictional demo" warning. Model and passages sections are empty. The iteration summary shows `tool_call query_lending_graph ok`, then `final_answer`. |
| B2 | `Why does debt-to-income ratio matter to lenders?` | Chip *ChromaDB*. **Retrieved policy passages** shows file titles, page numbers and the source path from the metadata. *Show full passage* expands the text. |
| B3 | Example chip *Risk estimate* | Chip *ML model*. **Model estimate** shows the gauge, "Lower/Higher estimated risk", "Model estimate · not a decision", the 8 inputs used and the note. |

## C. Clarification (state retained)

| # | Step | Expected |
|---|---|---|
| C1 | Send `Estimate my risk: income 45000, loan 12000, I rent.` | Reply marked *Needs information* with a form listing exactly the missing fields (for example years employed, interest rate, credit history, loan purpose, previous default). The state pill shows *waiting for N fields*. |
| C2 | Click *Send to agent* with one field empty. | A red message under each empty field. Nothing is sent. |
| C3 | Type `abc` in a number field. | "*… must be a number.*" Nothing is sent. |
| C4 | Fill in valid values (3, 13.5, 4, Education, No previous default) and send. | The user bubble shows the values. *Exact message sent to the agent* shows the composed sentence. The answer contains a model estimate that uses income 45000, loan 12000 and RENT from the **first** turn, so the state was retained. The state pill no longer shows pending fields. |

## D. Multi-tool and scenario comparison

| # | Step | Expected |
|---|---|---|
| D1 | Example chip *Multi-tool* | Model estimate and policy passages both appear, each in its own section. The iteration summary shows 2 tool calls. |
| D2 | Scenario Lab → *Fill example* → *Compare through the agent* | Two columns (Baseline, Scenario marked *Hypothetical*). The delta in percentage points, the changed-fields table (`loan_amnt 12000 → 8000`), *Model inputs match the requested values* and the exact messages sent are all shown. |
| D3 | Scenario Lab with no field ticked | "Tick at least one field to change…" Nothing is sent. |

## E. Policy graph (3D)

| # | Step | Expected |
|---|---|---|
| E1 | Policy Graph → *Ask the agent to map the graph* | The agent runs (a reply appears in the chat). The 3D graph fills with nodes coloured and shaped by label, plus a legend. With the full overview: 18 nodes · 24 links. |
| E2 | Drag to orbit, scroll to zoom, click a node. | The node and its neighbours stay lit and the details panel lists the outgoing and incoming relationships. |

## F. Failure paths (recoverable, never a blank page)

| # | Step | Expected |
|---|---|---|
| F1 | Stop Neo4j and ask B1 again. | The Neo4j header light turns red. The inspector shows the *Neo4j graph unavailable · DATABASE_UNAVAILABLE* alert and a *Tool errors* entry. The answer says the documents could not be retrieved. |
| F2 | Quit Ollama (tray icon → Quit) and ask anything. | The reply is marked as an error, or contains the fallback text, with the alert *Language model unavailable · LLM_UNAVAILABLE*. Restart Ollama and resend: it works without reloading. |
| F3 | Stop `python app.py` and send a message. | A *Recoverable error* bubble ("UI server is unreachable") with **Retry**. Restart the server and click Retry. |
| F4 | Send an empty message. | "Please type a question before sending." |

## G. Export

| # | Step | Expected |
|---|---|---|
| G1 | Session ▾ → *Export report (.md)* | A Markdown file downloads with the disclaimer, every turn, the evidence sections, iteration tables and any scenario comparisons. |
| G2 | Session ▾ → *New conversation* | The chat clears and the state pill resets to *new conversation*. |

## Two-minute demo script

1. Landing: point out the disclaimer and the acknowledgement gate (not a lender).
2. B1 (graph), then B2 (documents): the evidence sections are kept apart and the sources come from tool metadata.
3. C1 → C4: the agent asks for exact fields, and the answer keeps the first-turn values (state retained).
4. Scenario Lab: an auditable baseline vs hypothetical comparison, labelled as not guaranteed.
5. Policy Graph: map the fictional graph in 3D through the agent.
6. System view: service lights, then stop Neo4j and show F1's recoverable message.
