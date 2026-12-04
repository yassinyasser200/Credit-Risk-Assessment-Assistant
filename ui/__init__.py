"""Member 5 - User interface and input validation for the Credit Risk Assessment Assistant.

The UI talks to the LangGraph agent only through ``run_agent(user_text, conversation_state)``
(see ``ui/agent_client.py``). It never calls the ML, ChromaDB or Neo4j tools directly.
"""
