from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.agent import (
        AgentResult,
        FITAIAPIError,
        HelpdeskAgent,
        ToolCallTrace,
        create_fitai_client,
        make_offline_demo_client,
        run_helpdesk_agent,
    )
    from src.classifier import classify_intent, make_offline_classifier_client
    from src.loop_guard import (
        LoopCheckResult,
        LoopDetector,
        StepBudget,
        StopReason,
        canonicalize_observation,
        canonicalize_tool_call,
        extract_progress_keys,
    )
    from src.run_buoi1 import SAMPLE_QUESTIONS, run_buoi1_samples
    from src.schemas import IntentClassification, IntentType
    from src.tools import TOOLS_SCHEMA, check_inventory, execute_tool, lookup_order

_EXPORT_MAP = {
    "AgentResult": "src.agent",
    "FITAIAPIError": "src.agent",
    "HelpdeskAgent": "src.agent",
    "ToolCallTrace": "src.agent",
    "create_fitai_client": "src.agent",
    "make_offline_demo_client": "src.agent",
    "run_helpdesk_agent": "src.agent",
    "classify_intent": "src.classifier",
    "make_offline_classifier_client": "src.classifier",
    "LoopCheckResult": "src.loop_guard",
    "LoopDetector": "src.loop_guard",
    "StepBudget": "src.loop_guard",
    "StopReason": "src.loop_guard",
    "canonicalize_observation": "src.loop_guard",
    "canonicalize_tool_call": "src.loop_guard",
    "extract_progress_keys": "src.loop_guard",
    "SAMPLE_QUESTIONS": "src.run_buoi1",
    "run_buoi1_samples": "src.run_buoi1",
    "IntentClassification": "src.schemas",
    "IntentType": "src.schemas",
    "TOOLS_SCHEMA": "src.tools",
    "check_inventory": "src.tools",
    "execute_tool": "src.tools",
    "lookup_order": "src.tools",
}

__all__ = [
    "AgentResult",
    "FITAIAPIError",
    "HelpdeskAgent",
    "IntentClassification",
    "IntentType",
    "LoopCheckResult",
    "LoopDetector",
    "SAMPLE_QUESTIONS",
    "StepBudget",
    "StopReason",
    "TOOLS_SCHEMA",
    "ToolCallTrace",
    "canonicalize_observation",
    "canonicalize_tool_call",
    "check_inventory",
    "classify_intent",
    "create_fitai_client",
    "execute_tool",
    "extract_progress_keys",
    "lookup_order",
    "make_offline_classifier_client",
    "make_offline_demo_client",
    "run_buoi1_samples",
    "run_helpdesk_agent",
]


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MAP.get(name)
    if module_name is None:
        raise AttributeError(f"module 'src' has no attribute {name!r}")
    module = import_module(module_name)
    return getattr(module, name)
