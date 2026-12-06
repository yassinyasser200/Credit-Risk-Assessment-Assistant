from typing import Optional, TypedDict


class AgentState(TypedDict):
    run_id: str
    messages: list
    iteration_count: int
    pending_action: Optional[dict]
    plan: Optional[list]
    tool_results: list
    action_log: list
    missing_fields: list
    final_response: Optional[str]
