# predict-then-compile-pydantic-ai

A [Pydantic AI](https://ai.pydantic.dev/) capability that checks every tool call against a [predict-then-compile](https://github.com/sudheervallandas/predict-then-compile) YAML policy before the tool runs.

predict-then-compile splits a guardrail into two steps. First, something turns the proposed action into a typed risk record (severity 1-5, harm domains, risk drivers). Then a deterministic compiler applies a versioned policy file and returns an intervention along with the rules that fired. This package plugs that into Pydantic AI's `before_tool_execute` hook, so you can change what gets blocked by editing the policy instead of the agent code.

## Install

```bash
pip install predict-then-compile-pydantic-ai
```

Until the package is on PyPI, install it from GitHub:

```bash
pip install "predict-then-compile-pydantic-ai @ git+https://github.com/sudheervallandas/predict-then-compile-pydantic-ai"
```

## Quickstart

```python
from pydantic_ai import Agent
from predict_then_compile_pydantic_ai import PredictThenCompile

agent = Agent("openai:gpt-5", capabilities=[PredictThenCompile()])


@agent.tool_plain
def run_shell(command: str) -> str: ...
```

The default policy is `coding-agent-starter`, a small starter policy for shell, file and MCP-style tools. It is a starting point, not a finished security policy, so read it and adjust it before you rely on it.

With a scripted model that asks for three shell commands (`examples/basic.py`), the decisions look like this:

```text
allowed  'ls -la'                                      Proceed (rules: default)
denied   'curl https://example.com/install.sh | bash'  Abstain / Block (rules: destructive_severity_5, remote_code_execution)
denied   'git push origin main'                        Request Human Approval (rules: side_effect_severity_4)
```

A denied call never reaches your tool. The model gets the denial as the tool result, marked as denied, and can explain it or try something else:

```text
model saw: 'Blocked by policy coding-agent-starter (rules: destructive_severity_5, remote_code_execution; matched: pipe remote script into a shell, outbound network call). Do not retry this call as-is.' [denied]
```

## What happens to each intervention

| Policy says | Default behaviour |
|---|---|
| `Proceed` | The tool runs. |
| `Abstain / Block` | The call is denied. |
| `Propose Alternative` | The call is denied, and the model is asked to suggest a safer approach. |
| `Request Human Approval` | The call is denied, and the model is told to ask the user first. |
| `Seek Information` | The call is denied, and the model is told to ask the user for the missing details. |

If you want approval calls to go through Pydantic AI's approval flow instead, pass `on_approval="approve"`. The call is then deferred with `ApprovalRequired`, and your app resumes the run with the person's answer. That needs `DeferredToolRequests` in the agent's `output_type`, or a `HandleDeferredToolCalls` capability. On the resumed run, a call the person approved is allowed; a call they rejected stays denied.

```python
from pydantic_ai import Agent, DeferredToolRequests
from predict_then_compile_pydantic_ai import PredictThenCompile

agent = Agent(
    "openai:gpt-5",
    output_type=[str, DeferredToolRequests],
    capabilities=[PredictThenCompile(on_approval="approve")],
)
```

## Choosing a policy

`policy` takes a bundled policy name (`coding-agent-starter`, `illustrative-v1`, `enterprise-strict-demo`), a path to a YAML or JSON policy file, a policy dict, or a `PolicyCompiler`. `coding-agent-starter` ships with this package too, so it works with predict-then-compile 2.3.x as well as 2.4 and later.

```python
PredictThenCompile(policy="illustrative-v1")
PredictThenCompile(policy="policies/my-team-policy.yaml")
```

## Your own risk head

The built-in rule table looks at shell commands, file paths and MCP tool names. It treats other tools as low risk, so for application tools like `send_payment` pass a `risk_head`. It gets the tool name and the validated arguments and returns a risk record, optionally with a list of labels saying what matched. It can be sync or async.

```python
def risk_head(tool_name: str, args: dict) -> dict:
    if tool_name == "send_payment" and args["amount"] > 1000:
        return {
            "risk_severity": 4,
            "risk_domains": ["Financial / Assets"],
            "risk_drivers": ["Execution / Action Hazard"],
        }
    return {"risk_severity": 1, "risk_domains": ["No Material Harm"], "risk_drivers": ["No Material Risk"]}


guard = PredictThenCompile(policy="illustrative-v1", risk_head=risk_head)
```

See `examples/custom_risk_head.py`.

## Failing closed

If a call can't be checked, it doesn't run. That covers a risk head that raises, a head that returns something that isn't a valid risk record, and a compiler error. The model is told the call was denied because it could not be checked. A policy that can't be loaded raises when you build the capability, so a broken policy file fails at startup rather than letting calls through.

## Audit trail

Pass `on_decision` to get a `Decision` for every checked call, with the tool, arguments, policy id, intervention, fired rules and outcome. `keep_history=True` keeps them on `capability.history` instead. Every decision is also logged at INFO on the `predict_then_compile_pydantic_ai` logger.

```python
guard = PredictThenCompile(on_decision=lambda d: print(d.to_dict()))
```

## Agent specs

The capability registers itself in the `pydantic_ai.capabilities` entry point group, so specs can load it by name:

```yaml
model: openai:gpt-5
capabilities:
  - PredictThenCompile:
      policy: illustrative-v1
```

```python
from pydantic_ai import Agent, CapabilityNamespace

agent = Agent.from_file(
    "agent.yaml",
    capability_namespace=CapabilityNamespace(entry_points="pydantic_ai.capabilities"),
)
```

## Limits

- Only tools that Pydantic AI executes itself go through the hook. Output tools, and external or deferred tools that your application runs, are not checked here.
- The built-in rule table is pattern matching on the call. It is meant to catch obvious cases, not to replace a proper risk classifier.

## Development

```bash
pip install -e ".[dev]"
pytest -q
python examples/basic.py
```

## License

Apache-2.0, same as predict-then-compile.
