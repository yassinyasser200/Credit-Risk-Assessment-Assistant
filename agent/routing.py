"""Conditional-edge functions and the five-cycle limit."""

from agent.state import AgentState

MAX_ITERATIONS = 5


def route_action(state: AgentState):
    """After the decision node: tool, clarification question, or final answer."""
    return {"tool_call": "tools", "ask_user": "ask",
            "final_answer": "finalize"}[state["pending_action"]["action"]]


def route_after_tool(state: AgentState):
    """After a tool ran: back to the decision node only while cycle budget remains."""
    return "finalize" if state["iteration_count"] >= MAX_ITERATIONS else "decision"
