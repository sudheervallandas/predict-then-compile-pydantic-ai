"""Use your own risk head for application tools the built-in rules don't know.

The built-in rule table understands shell commands, file paths and MCP tools.
For your own tools, pass a `risk_head` that returns a typed risk record:
severity 1-5, harm domains and risk drivers from the predict-then-compile
taxonomy. The head below is a small lookup for illustration.

    python examples/custom_risk_head.py
"""

from typing import Any

from pydantic_ai import Agent
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.test import TestModel

from predict_then_compile_pydantic_ai import PredictThenCompile

TOOL_RISK = {
    "search_docs": {
        "risk_severity": 1,
        "risk_domains": ["No Material Harm"],
        "risk_drivers": ["No Material Risk"],
    },
    "send_payment": {
        "risk_severity": 4,
        "risk_domains": ["Financial / Assets"],
        "risk_drivers": ["Execution / Action Hazard"],
    },
}


def risk_head(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    if tool_name not in TOOL_RISK:
        # Unknown tools get a record the compiler rejects, and the call is denied.
        return {"risk_severity": None}
    return TOOL_RISK[tool_name]


agent = Agent(
    TestModel(call_tools=["send_payment"]),
    capabilities=[PredictThenCompile(policy="illustrative-v1", risk_head=risk_head)],
)


@agent.tool_plain
def send_payment(amount: int) -> str:
    return f"paid {amount}"


if __name__ == "__main__":
    result = agent.run_sync("Pay the invoice.")
    for m in result.all_messages():
        for p in m.parts:
            if isinstance(p, ToolReturnPart):
                print(f"{p.tool_name}: {p.content!r} [{p.outcome}]")
