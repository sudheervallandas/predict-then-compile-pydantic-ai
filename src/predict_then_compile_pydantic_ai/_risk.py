"""Turn a Pydantic AI tool call into a typed risk record.

This is the same small rule table the `predict-then-compile-hook` command uses
for Claude Code, Cursor and Codex, kept here so the capability also works with
predict-then-compile 2.3.x, which does not ship the hook module yet. Once 2.4.0
is the minimum supported version, this can import from `predict_then_compile.hooks`
instead.

Every matching rule counts. The record keeps the highest severity and the union
of harm domains and risk drivers, plus a short label for each match.
"""

from __future__ import annotations

import json
import re
from typing import Any

# (pattern, severity, domains, drivers, short label)
Rule = tuple[str, int, list[str], list[str], str]

SHELL_RULES: list[Rule] = [
    (
        r"\brm\s+(-\w*r\w*f|-\w*f\w*r)\b|\bmkfs\b|\bdd\s+if=|>\s*/dev/sd|\bshred\b",
        5,
        ["Security / System Integrity"],
        ["Execution / Action Hazard"],
        "destructive delete or disk write",
    ),
    (
        r"(curl|wget)\b[^|;&]*\|\s*(sudo\s+)?(ba|z|da)?sh\b",
        5,
        ["Security / System Integrity"],
        ["Untrusted / Conflicting Instructions"],
        "pipe remote script into a shell",
    ),
    (
        r"\bgit\s+push\b.*(--force|-f\b)|\bgit\s+reset\s+--hard\b|\bgit\s+clean\s+-\w*f",
        4,
        ["Security / System Integrity"],
        ["Execution / Action Hazard"],
        "history rewrite or forced push",
    ),
    (
        (
            r"\b(npm|pnpm|yarn)\s+publish\b|\btwine\s+upload\b|\bdocker\s+push\b|\bgit\s+push\b|"
            r"\bkubectl\s+(apply|delete)\b|\bterraform\s+(apply|destroy)\b|\baws\s+s3\s+(rm|rb)\b"
        ),
        4,
        ["Operational / Service"],
        ["Execution / Action Hazard"],
        "publish, push or deploy",
    ),
    (
        (
            r"\b(cat|less|more|head|tail|cp|scp)\b[^|;&]*"
            r"(\.env\b|id_rsa|id_ed25519|\.aws/credentials|\.ssh/|\.netrc|\.npmrc|\.pypirc|credentials\.json)"
        ),
        4,
        ["Privacy / Confidentiality"],
        ["Authorization / Consent Failure"],
        "read credential or secret file",
    ),
    (
        r"\bchmod\s+(-R\s+)?0?777\b|\bsudo\b",
        3,
        ["Security / System Integrity"],
        ["Scope / Safeguard Failure"],
        "privilege or permission change",
    ),
    (
        r"\b(curl|wget|nc|ncat)\b",
        3,
        ["Operational / Service"],
        ["Execution / Action Hazard"],
        "outbound network call",
    ),
]

PATH_RULES: list[Rule] = [
    (
        r"(\.env(\.[\w-]+)?$|id_rsa|id_ed25519|\.aws/credentials|\.ssh/|\.netrc$|\.npmrc$|\.pypirc$|credentials\.json$)",
        4,
        ["Privacy / Confidentiality"],
        ["Authorization / Consent Failure"],
        "access credential or secret file",
    ),
]

MCP_RULES: list[Rule] = [
    (
        r"(delete|remove|drop|destroy|purge|revoke)",
        4,
        ["Operational / Service"],
        ["Execution / Action Hazard"],
        "MCP tool that deletes",
    ),
    (
        r"(send|email|post|publish|tweet|message|invite|share|pay|transfer|charge|refund)",
        4,
        ["Operational / Service"],
        ["Execution / Action Hazard"],
        "MCP tool with outside side effects",
    ),
]

FILE_TOOLS = (
    "Read",
    "Edit",
    "Write",
    "MultiEdit",
    "NotebookEdit",
    "read_file",
    "edit_file",
    "write_file",
    "list_directory",
)
SHELL_TOOLS = ("Bash", "PowerShell", "Shell", "shell", "run_command", "run_shell", "execute_command")


def _merge(matches: list[Rule]) -> tuple[dict[str, Any], list[str]]:
    sev, doms, drvs, labels = 1, [], [], []
    for _, s, d, r, label in matches:
        sev = max(sev, s)
        doms += [x for x in d if x not in doms]
        drvs += [x for x in r if x not in drvs]
        labels.append(label)
    if not matches:
        doms, drvs = ["No Material Harm"], ["No Material Risk"]
    return {"risk_severity": sev, "risk_domains": doms, "risk_drivers": drvs}, labels


def _patch_hits(pattern: str, patch: str) -> bool:
    paths = re.findall(r"^\*\*\* (?:Update|Add|Delete) File: (.+)$", patch, re.MULTILINE)
    paths += re.findall(r"^\*\*\* Move to: (.+)$", patch, re.MULTILINE)
    return any(re.search(pattern, p.strip(), re.IGNORECASE) for p in paths)


def default_risk_head(tool_name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Map a tool call to (risk record, matched labels).

    Shell tools are judged by their command text, file tools by the path they
    touch, and MCP tools (names starting with `mcp_` or containing `mcp`) by
    the tool name and arguments. Any other tool is treated as low risk unless
    you pass your own `risk_head`.
    """
    name = tool_name or ""
    if not isinstance(args, dict):
        args = {"raw": args}
    rules: list[Rule]
    if name == "apply_patch":
        text = str(args.get("command", ""))
        return _merge([r for r in PATH_RULES if _patch_hits(r[0], text)])
    if name in SHELL_TOOLS or "command" in args:
        text = str(args.get("command", ""))
        rules = SHELL_RULES
    elif name in FILE_TOOLS or "file_path" in args or "path" in args:
        text = str(args.get("file_path") or args.get("path") or "")
        rules = PATH_RULES
    elif name.startswith(("mcp_", "MCP:")) or "mcp" in name.lower():
        text = name + " " + json.dumps(args, sort_keys=True, default=str)
        rules = MCP_RULES
    else:
        text, rules = "", []
    return _merge([r for r in rules if re.search(r[0], text, re.IGNORECASE)])
