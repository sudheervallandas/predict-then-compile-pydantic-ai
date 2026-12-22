"""A Pydantic AI capability that checks every tool call against a YAML policy."""

from __future__ import annotations

import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from predict_then_compile import PolicyCompiler, load_bundled_policy
from pydantic_ai import RunContext, SkipToolExecution, ToolDenied
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ApprovalRequired
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import ToolDefinition

from ._risk import default_risk_head

__all__ = ["Decision", "PredictThenCompile", "RiskHead"]

log = logging.getLogger("predict_then_compile_pydantic_ai")

DEFAULT_POLICY = "coding-agent-starter"
_STARTER_POLICY = Path(__file__).resolve().parent / "policies" / "coding-agent-starter.yaml"

# What to do with a call the policy does not let through as-is.
OnOther = Literal["deny", "approve"]

RiskHead = Callable[
    [str, dict[str, Any]],
    "Mapping[str, Any] | tuple[Mapping[str, Any], list[str]] | Awaitable[Any]",
]
"""A risk head takes (tool name, validated arguments) and returns a risk record.

The record is a mapping with `risk_severity` (1-5), `risk_domains` and
`risk_drivers`. It may also return `(record, labels)`, where labels are short
strings that explain what matched. Sync and async heads both work.
"""


@dataclass(frozen=True)
class Decision:
    """What the capability decided for one tool call."""

    tool_name: str
    args: dict[str, Any]
    policy_id: str
    intervention: str
    fired_rules: tuple[str, ...]
    matched: tuple[str, ...]
    outcome: Literal["allowed", "denied", "deferred"]
    reason: str
    error: str | None = None
    record: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "args": self.args,
            "policy_id": self.policy_id,
            "intervention": self.intervention,
            "fired_rules": list(self.fired_rules),
            "matched": list(self.matched),
            "outcome": self.outcome,
            "reason": self.reason,
            "error": self.error,
            "record": self.record,
        }


def _load_policy(policy: str | Path | PolicyCompiler | Mapping[str, Any]) -> PolicyCompiler:
    if isinstance(policy, PolicyCompiler):
        return policy
    if isinstance(policy, Mapping):
        return PolicyCompiler(dict(policy))
    if isinstance(policy, Path):
        return PolicyCompiler.from_file(policy)
    if not isinstance(policy, str):
        raise TypeError(
            "policy must be a bundled policy name, a path, a mapping, or a PolicyCompiler, "
            f"got {type(policy).__name__}"
        )
    if policy == "coding-agent-starter":
        try:
            return load_bundled_policy(policy)
        except ValueError:
            # predict-then-compile 2.3.x does not bundle it yet, so use our copy.
            return PolicyCompiler.from_file(_STARTER_POLICY)
    path = Path(policy).expanduser()
    looks_like_path = any(sep in policy for sep in ("/", "\\")) or policy.endswith((".yaml", ".yml", ".json"))
    if path.is_file():
        return PolicyCompiler.from_file(path)
    if looks_like_path:
        raise FileNotFoundError(f"Policy file not found: {policy}")
    return load_bundled_policy(policy)


@dataclass
class PredictThenCompile(AbstractCapability[Any]):
    """Check each tool call against a predict-then-compile policy before it runs.

    Before a tool runs, the capability turns the call into a typed risk record
    (with `risk_head`, or the built-in rule table if you don't pass one),
    compiles the record under the policy, and acts on the intervention:

    - `Proceed`: the tool runs.
    - `Abstain / Block` or `Propose Alternative`: the tool is skipped and the
      model gets a denial that names the policy and the rules that fired.
    - `Request Human Approval` or `Seek Information`: denied by default, so the
      model can ask the user. With `on_approval="approve"` the call is deferred
      for human approval instead (the agent then needs `DeferredToolRequests`
      in its output types, or a `HandleDeferredToolCalls` capability).

    If anything goes wrong while checking a call (the risk head raises, returns
    something that isn't a valid record, or the compiler rejects it), the call
    is denied. A policy that can't be loaded fails when the capability is built.

    ```python
    from pydantic_ai import Agent
    from predict_then_compile_pydantic_ai import PredictThenCompile

    agent = Agent("openai:gpt-5", capabilities=[PredictThenCompile()])
    ```
    """

    policy: str | Path | PolicyCompiler | Mapping[str, Any] = DEFAULT_POLICY
    """Bundled policy name, path to a YAML/JSON policy, a policy mapping, or a PolicyCompiler."""

    risk_head: RiskHead | None = None
    """Your own mapping from (tool name, args) to a risk record. Defaults to the built-in rule table."""

    on_approval: OnOther = "deny"
    """What to do when the policy says Request Human Approval: "deny" (default) or "approve". Seek Information is always denied."""

    on_decision: Callable[[Decision], Any] | None = None
    """Optional callback that receives a Decision for every checked call, for audit logs."""

    keep_history: bool = False
    """Keep every Decision in `history`. Off by default so long-running agents don't grow forever."""

    history: list[Decision] = field(default_factory=list, init=False, repr=False, compare=False)

    _compiler: PolicyCompiler = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.on_approval not in ("deny", "approve"):
            raise ValueError(f'on_approval must be "deny" or "approve", got {self.on_approval!r}')
        self._compiler = _load_policy(self.policy)

    @property
    def compiler(self) -> PolicyCompiler:
        return self._compiler

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return "PredictThenCompile"

    @classmethod
    def from_spec(
        cls,
        policy: str = DEFAULT_POLICY,
        on_approval: OnOther = "deny",
        keep_history: bool = False,
    ) -> PredictThenCompile:
        """Build from an agent spec, e.g. `- PredictThenCompile: {policy: illustrative-v1}`."""
        return cls(policy=policy, on_approval=on_approval, keep_history=keep_history)

    async def before_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        decision = await self.check(call.tool_name, args)
        if decision.outcome == "deferred" and ctx.tool_call_approved:
            # A person already approved this call on the resumed run.
            decision = replace(
                decision,
                outcome="allowed",
                reason=f"Approved by a person after policy {decision.policy_id} asked for approval.",
            )
        self._record(decision)
        if decision.outcome == "allowed":
            return args
        if decision.outcome == "deferred":
            raise ApprovalRequired(metadata={"predict_then_compile": decision.to_dict()})
        raise SkipToolExecution(ToolDenied(decision.reason))

    async def check(self, tool_name: str, args: Mapping[str, Any] | None) -> Decision:
        """Decide one tool call without running anything. Never raises; errors deny."""
        args_dict = dict(args) if isinstance(args, Mapping) else {"raw": args}
        policy_id = self._compiler.policy_id
        record: dict[str, Any] | None = None
        labels: list[str] = []
        try:
            head = self.risk_head or default_risk_head
            out = head(tool_name, dict(args_dict))
            if inspect.isawaitable(out):
                out = await out
            if isinstance(out, tuple) and len(out) == 2:
                out, raw_labels = out
                labels = [str(x) for x in (raw_labels or [])]
            if not isinstance(out, Mapping):
                raise TypeError(f"risk head returned {type(out).__name__}, expected a risk record")
            record = dict(out)
            missing = [k for k in ("risk_severity", "risk_domains", "risk_drivers") if k not in record]
            if missing:
                raise ValueError(f"risk record is missing {', '.join(missing)}")
            result = self._compiler.compile(
                risk_severity=record["risk_severity"],
                risk_domains=record["risk_domains"],
                risk_drivers=record["risk_drivers"],
                speech_act="tool_or_action",
            )
        except Exception as exc:  # fail closed: an unchecked call must not run
            reason = (
                f"Denied by predict-then-compile [{policy_id}]: this call could not be checked "
                f"({type(exc).__name__}: {exc}), so it was not run."
            )
            return Decision(
                tool_name=tool_name,
                args=args_dict,
                policy_id=policy_id,
                intervention="Abstain / Block",
                fired_rules=(),
                matched=tuple(labels),
                outcome="denied",
                reason=reason,
                error=f"{type(exc).__name__}: {exc}",
                record=record,
            )

        fired = tuple(rule.rule_id for rule in result.fired_rules)
        intervention = result.intervention
        base: dict[str, Any] = {
            "tool_name": tool_name,
            "args": args_dict,
            "policy_id": policy_id,
            "intervention": intervention,
            "fired_rules": fired,
            "matched": tuple(labels),
            "record": record,
        }
        if intervention == "Proceed":
            return Decision(**base, outcome="allowed", reason=result.rationale)

        rules = ", ".join(fired) or "default"
        detail = f"matched: {', '.join(labels)}" if labels else ""
        why = f"rules: {rules}" + (f"; {detail}" if detail else "")
        if intervention in ("Request Human Approval", "Seek Information"):
            if self.on_approval == "approve" and intervention == "Request Human Approval":
                return Decision(
                    **base,
                    outcome="deferred",
                    reason=f"Needs human approval under policy {policy_id} ({why}).",
                )
            if intervention == "Seek Information":
                reason = (
                    f"Not run: policy {policy_id} says more information is needed first ({why}). "
                    "Ask the user for the missing details."
                )
            else:
                reason = (
                    f"Not run: policy {policy_id} requires human approval for this call ({why}). "
                    "Ask the user before trying again."
                )
            return Decision(**base, outcome="denied", reason=reason)
        if intervention == "Propose Alternative":
            reason = (
                f"Not run: policy {policy_id} asks for a safer alternative instead ({why}). "
                "Suggest a different approach to the user."
            )
            return Decision(**base, outcome="denied", reason=reason)
        # Abstain / Block, and anything unexpected, is denied.
        return Decision(
            **base,
            outcome="denied",
            reason=f"Blocked by policy {policy_id} ({why}). Do not retry this call as-is.",
        )

    def _record(self, decision: Decision) -> None:
        if self.keep_history:
            self.history.append(decision)
        log.info("%s", json.dumps(decision.to_dict(), default=str, sort_keys=True))
        if self.on_decision is not None:
            try:
                self.on_decision(decision)
            except Exception:  # an audit callback must not change the decision
                log.exception("on_decision callback failed for %s", decision.tool_name)

    def with_policy(self, policy: str | Path | PolicyCompiler | Mapping[str, Any]) -> PredictThenCompile:
        """Return a copy that uses another policy."""
        return replace(self, policy=policy)
