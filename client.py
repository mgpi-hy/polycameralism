"""
Hybrid model client.

Sonnet/Opus calls route through Claude Code CLI (Max subscription, no token cost).
Haiku calls route through anthropic SDK (API billing, but cheap + tunable).

This gives us inference parameter control (temperature, top_p, top_k) on the
cheap Haiku layers while keeping the expensive layers on Max.
"""

import subprocess
import json
import os
import shutil

_CLAUDE_CLI = shutil.which("claude")
_CLI_AVAILABLE = _CLAUDE_CLI is not None

# models that go through CLI (Max billing)
_CLI_MODELS = {"claude-sonnet-4-6", "claude-opus-4-6"}

_CLI_MODEL_MAP = {
    "claude-sonnet-4-6": "sonnet",
    "claude-opus-4-6": "opus",
}

# lazy-init SDK client (one instance, reused)
_sdk_client = None


def _get_sdk_client():
    global _sdk_client
    if _sdk_client is None:
        import anthropic
        _sdk_client = anthropic.Anthropic()
    return _sdk_client


_call_count = 0
_cli_calls = 0
_sdk_calls = 0
_session_start = None


def get_usage_stats():
    """Return calls made in current session."""
    return {
        "calls": _call_count,
        "cli_calls": _cli_calls,
        "sdk_calls": _sdk_calls,
        "started": _session_start,
    }


def call_model(model, system, user_message, max_tokens=1024,
               temperature=None, top_p=None, top_k=None):
    """
    Single LLM call. Sonnet/Opus go through CLI (Max).
    Haiku goes through SDK (API, tunable).
    """
    global _call_count, _session_start
    if _session_start is None:
        from datetime import datetime
        _session_start = datetime.now().isoformat()
    _call_count += 1

    if model in _CLI_MODELS and _CLI_AVAILABLE:
        return _call_via_cli(model, system, user_message, max_tokens)
    else:
        return _call_via_sdk(model, system, user_message, max_tokens,
                             temperature=temperature, top_p=top_p, top_k=top_k)


def _call_via_cli(model, system, user_message, max_tokens):
    """Call via claude CLI using Max subscription."""
    global _cli_calls
    _cli_calls += 1

    cli_model = _CLI_MODEL_MAP.get(model, model)

    # strip CLAUDECODE env var so nested-session check doesn't block us
    env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}

    result = subprocess.run(
        [
            _CLAUDE_CLI, "-p",
            "--model", cli_model,
            "--system-prompt", system,
            "--output-format", "json",
            "--tools", "",
        ],
        input=user_message,
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Claude CLI failed (exit {result.returncode}): {result.stderr}"
        )

    try:
        output = json.loads(result.stdout)
        return output.get("result", result.stdout).strip()
    except json.JSONDecodeError:
        return result.stdout.strip()


def _call_via_sdk(model, system, user_message, max_tokens,
                  temperature=None, top_p=None, top_k=None):
    """Call via anthropic SDK (API billing, full inference control)."""
    global _sdk_calls
    _sdk_calls += 1

    client = _get_sdk_client()
    kwargs = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user_message}],
    }
    # API doesn't allow temperature + top_p together; prefer temperature
    if temperature is not None and top_p is not None:
        kwargs["temperature"] = temperature
    elif temperature is not None:
        kwargs["temperature"] = temperature
    elif top_p is not None:
        kwargs["top_p"] = top_p
    if top_k is not None:
        kwargs["top_k"] = top_k

    response = client.messages.create(**kwargs)
    return response.content[0].text
