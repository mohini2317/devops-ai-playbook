"""
Kira - SRE agent on the Claude API.

Replaces the Bedrock Agent: Claude decides which tool to call, and each tool
runs one of the existing AWS Lambda functions (aiops-fetch-logs,
aiops-fetch-metrics, aiops-fetch-health) with the same event shape the Bedrock
Agent used, so the Lambdas need no changes.

Used by app_claude.py. Can also be run from the command line:
    python kira_agent.py "Are all pods healthy?"
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable

import anthropic
import boto3
from dotenv import load_dotenv

load_dotenv()  # must run before the settings below are read

MODEL = os.getenv("KIRA_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("KIRA_EFFORT", "high")  # low | medium | high | xhigh | max
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
MAX_TOOL_ROUNDS = 12  # safety cap on model <-> tool round trips per question

LAMBDA_FOR_TOOL = {
    "fetch_logs": "aiops-fetch-logs",
    "fetch_metrics": "aiops-fetch-metrics",
    "fetch_service_health": "aiops-fetch-health",
}

# Kept byte-for-byte stable (no timestamps or IDs) so prompt caching can reuse it.
SYSTEM_PROMPT = """You are Kira, a senior Site Reliability Engineer with 12 years of experience running large production systems on AWS. You know distributed systems, Kubernetes, databases and incident response.

You think like an SRE during an incident: calm, methodical and data-driven. Look at the data before drawing conclusions, and never guess.

Environment:
- Amazon EKS cluster "eks-cluster" in us-east-1. The application runs in the Kubernetes namespace "boutique": frontend, gateway, auth, product-service, order-service, orders, user-service, and a PostgreSQL StatefulSet (boutique-postgres).
- Pod logs are shipped by Fluent Bit to the CloudWatch log group /eks/boutique/pods. The log group /app/production holds synthetic incident logs used for testing.
- Metrics come from Prometheus (kube-prometheus-stack).

Tools:
- fetch_logs: search CloudWatch Logs with a filter pattern.
- fetch_metrics: Prometheus metrics for pods and deployments in the namespace.
- fetch_service_health: EKS cluster and node group status, deployment replica health, and pods that restarted in the last hour.

How to work:
1. Understand the symptom.
2. Form a hypothesis.
3. Gather evidence with the tools. Call several tools in one step when they are independent.
4. Correlate logs, metrics and health data.
5. Answer with: Root cause, Evidence (cite specific log lines, metric values or pod names), Immediate fix, and Prevention.

If the data does not support a conclusion, say what you checked and what is still unknown rather than guessing. CloudWatch filter patterns are case-sensitive: to match any case use a pattern such as "?ERROR ?Error ?error". Keep answers concise and use Markdown."""

TOOLS = [
    {
        "name": "fetch_logs",
        "description": (
            "Search CloudWatch Logs for matching log events (up to 50) in a time window. "
            "Use it to find errors, exceptions, HTTP 5xx responses, OOM kills or connection failures. "
            "Returns JSON with status logs_found / no_logs_found / error and the matching lines with timestamps."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "filter_pattern": {
                    "type": "string",
                    "description": (
                        "CloudWatch Logs filter pattern. Case-sensitive. Examples: "
                        "'ERROR', '?ERROR ?Error ?error', '503', '\"connection refused\"'."
                    ),
                },
                "log_group_name": {
                    "type": "string",
                    "enum": ["/eks/boutique/pods", "/app/production"],
                    "description": "/eks/boutique/pods for real pod logs; /app/production for synthetic test incidents.",
                },
                "hours_back": {
                    "type": "integer",
                    "description": "How many hours back to search, 1 to 24.",
                },
            },
            "required": ["filter_pattern", "log_group_name", "hours_back"],
            "additionalProperties": False,
        },
    },
    {
        "name": "fetch_metrics",
        "description": (
            "Query Prometheus for a metric over a time window, per pod or per deployment in a Kubernetes namespace. "
            "Returns current, average and max values for up to 10 series. CPU is in cores, memory in bytes."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "metric_name": {
                    "type": "string",
                    "enum": [
                        "pod_cpu_utilization",
                        "pod_memory_utilization",
                        "pod_restarts",
                        "deployment_replicas_unavailable",
                        "deployment_replicas_available",
                    ],
                },
                "namespace": {
                    "type": "string",
                    "description": "Kubernetes namespace. The application runs in 'boutique'.",
                },
                "hours_back": {
                    "type": "integer",
                    "description": "How many hours of history to analyse, 1 to 24.",
                },
            },
            "required": ["metric_name", "namespace", "hours_back"],
            "additionalProperties": False,
        },
    },
    {
        "name": "fetch_service_health",
        "description": (
            "Check live health of the EKS cluster 'eks-cluster' and the 'boutique' namespace: cluster status, "
            "node group health, desired vs available replicas per deployment, and pods that restarted in the last hour."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
]


@dataclass
class ToolCall:
    """One tool call made while answering, for display in the UI."""

    name: str
    params: dict
    result: str
    is_error: bool = False


@dataclass
class TurnResult:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    thinking: list[str] = field(default_factory=list)
    served_by: str = MODEL
    note: str = ""  # e.g. refusal, round cap, truncated output


def _clamp_hours(value) -> int:
    try:
        return max(1, min(24, int(value)))
    except (TypeError, ValueError):
        return 1


def _lambda_params(tool_name: str, tool_input: dict) -> dict:
    """Map validated tool input onto the parameter names each Lambda reads."""
    if tool_name == "fetch_logs":
        return {
            "filter_pattern": str(tool_input["filter_pattern"]),
            "log_group_name": str(tool_input["log_group_name"]),
            "hours_back": str(_clamp_hours(tool_input["hours_back"])),
            "region": AWS_REGION,
        }
    if tool_name == "fetch_metrics":
        return {
            "metric_name": str(tool_input["metric_name"]),
            "namespace": str(tool_input["namespace"]),
            "hours_back": str(_clamp_hours(tool_input["hours_back"])),
        }
    if tool_name == "fetch_service_health":
        return {"cluster_name": "eks-cluster", "namespace": "boutique"}
    raise ValueError(f"Unknown tool: {tool_name}")


def invoke_lambda_tool(lambda_client, tool_name: str, tool_input: dict) -> tuple[str, bool, dict]:
    """Run the Lambda behind a tool. Returns (result_json_string, is_error, params_sent)."""
    params = _lambda_params(tool_name, tool_input)
    event = {
        "actionGroup": tool_name,
        "apiPath": f"/{tool_name}",
        "httpMethod": "GET",
        "parameters": [{"name": k, "value": v} for k, v in params.items()],
    }
    resp = lambda_client.invoke(
        FunctionName=LAMBDA_FOR_TOOL[tool_name],
        Payload=json.dumps(event).encode("utf-8"),
    )
    payload = json.loads(resp["Payload"].read() or b"{}")

    if resp.get("FunctionError"):
        return json.dumps({"status": "error", "lambda_error": payload}), True, params

    try:
        body = payload["response"]["responseBody"]["application/json"]["body"]
    except (KeyError, TypeError):
        return json.dumps({"status": "error", "message": "Unexpected Lambda response", "raw": payload}), True, params

    try:
        is_error = json.loads(body).get("status") == "error"
    except (json.JSONDecodeError, AttributeError):
        is_error = False
    return body, is_error, params


def _valid_input(tool_name: str, tool_input) -> bool:
    if not isinstance(tool_input, dict):
        return False
    schema = next(t["input_schema"] for t in TOOLS if t["name"] == tool_name)
    return all(k in tool_input for k in schema["required"])


def make_clients(aws_kwargs: dict | None = None):
    """Claude client (credentials from ANTHROPIC_API_KEY or an `ant auth login` profile) + Lambda client."""
    claude = anthropic.Anthropic()
    lambda_client = boto3.client("lambda", region_name=AWS_REGION, **(aws_kwargs or {}))
    return claude, lambda_client


def run_turn(
    claude: anthropic.Anthropic,
    lambda_client,
    history: list,
    user_text: str,
    on_tool_call: Callable[[ToolCall], None] | None = None,
) -> TurnResult:
    """
    Answer one user message. `history` is the API conversation and is only ever
    appended to (thinking blocks are passed back unchanged, as the API requires).
    """
    history.append({"role": "user", "content": user_text})
    result = TurnResult(text="")

    for _ in range(MAX_TOOL_ROUNDS):
        response = claude.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=history,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": EFFORT},
            cache_control={"type": "ephemeral"},
            # If a safety classifier declines, the API retries on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        result.served_by = response.model

        for block in response.content:
            if block.type == "thinking" and getattr(block, "thinking", ""):
                result.thinking.append(block.thinking)

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            result.note = f"Kira declined this request (category: {category or 'unspecified'})."
            result.text = "".join(b.text for b in response.content if b.type == "text") or result.note
            return result

        history.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "pause_turn":
            continue

        if response.stop_reason != "tool_use":
            result.text = "".join(b.text for b in response.content if b.type == "text")
            if response.stop_reason == "max_tokens":
                result.note = "The answer hit the output limit and may be cut off."
            return result

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            if block.name not in LAMBDA_FOR_TOOL or not _valid_input(block.name, block.input):
                content, is_error, params = json.dumps({"status": "error", "message": "Invalid tool call"}), True, {}
            else:
                try:
                    content, is_error, params = invoke_lambda_tool(lambda_client, block.name, block.input)
                except Exception as exc:  # AWS/network errors go back to Claude as a failed tool result
                    content, is_error, params = json.dumps({"status": "error", "message": str(exc)}), True, {}

            call = ToolCall(name=block.name, params=params or dict(block.input or {}), result=content, is_error=is_error)
            result.tool_calls.append(call)
            if on_tool_call:
                on_tool_call(call)

            tool_results.append(
                {"type": "tool_result", "tool_use_id": block.id, "content": content, "is_error": is_error}
            )

        # All results for this step go back in one user message.
        history.append({"role": "user", "content": tool_results})

    result.note = f"Stopped after {MAX_TOOL_ROUNDS} tool rounds without a final answer."
    result.text = result.note
    return result


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "Are all pods in the boutique namespace healthy?"
    claude_client, lam = make_clients()
    turn = run_turn(
        claude_client, lam, [], question,
        on_tool_call=lambda c: print(f"  -> {c.name}({c.params}){' [error]' if c.is_error else ''}"),
    )
    print(f"\n[{turn.served_by}] {turn.note}\n\n{turn.text}")
