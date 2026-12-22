"""Check Pydantic AI tool calls against a predict-then-compile YAML policy.

Add `PredictThenCompile` to an agent's capabilities and every tool call is
turned into a typed risk record, compiled under the policy, and only runs when
the policy says Proceed. Anything else, including errors while checking, stops
the call before the tool runs.
"""

from ._capability import Decision, PredictThenCompile, RiskHead
from ._risk import default_risk_head

__version__ = "0.1.0"

__all__ = [
    "Decision",
    "PredictThenCompile",
    "RiskHead",
    "__version__",
    "default_risk_head",
]
