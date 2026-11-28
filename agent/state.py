from typing import Optional, TypedDict


class AgentState(TypedDict):
    run_id: str
    messages: list
    iteration_count: int
    pending_action: Optional[dict]
    tool_results: list
    tool_call_signatures: list[str]
    action_log: list
    missing_fields: list
    final_response: Optional[str]
    awaiting_user: bool
