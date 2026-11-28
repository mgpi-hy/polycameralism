"""
Model client. Every layer of Poly talks to models through call_model().

Default backend is the Claude Code CLI (`claude -p`), billed against Max,
for every tier. No API key and no Python packages needed.

Optional backend: POLY_BACKEND=sdk routes calls through the anthropic
Python package instead (needs `pip install anthropic` and credentials).

Sampling parameters (temperature, top_p, top_k):
  The CLI has never exposed them, and current models reject non-default
  values over the API. So the neuromodulation layer (inference.py) is
  expressed as a short state cue appended to the system prompt instead.
  POLY_RAW_SAMPLING=1 with the SDK backend sends the raw values as well,
  for anyone pinned to an older model and API version that still takes them.

Each CLI call is isolated from the user's own Claude Code setup: it runs
from an empty scratch directory with no tools, no user settings, no MCP
servers, no skills, and no saved session. Without this, every sub-call
inherits the user's CLAUDE.md, connector instructions and account context,
which leaks into Poly's "mind" and clutters the session history.
"""

import atexit
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import datetime

from models import CLI_ALIASES, SDK_MODEL_IDS, tier_of

_CLAUDE_CLI = shutil.which("claude")
_CLI_AVAILABLE = _CLAUDE_CLI is not None

BACKEND = os.environ.get("POLY_BACKEND", "cli" if _CLI_AVAILABLE else "sdk").lower()
RAW_SAMPLING = os.environ.get("POLY_RAW_SAMPLING", "") == "1"

# seconds per CLI call; long metaself turns on Opus can take a while
CLI_TIMEOUT = float(os.environ.get("POLY_CLI_TIMEOUT", "300"))
CLI_RETRIES = int(os.environ.get("POLY_CLI_RETRIES", "1"))

# neutral working directory so the CLI never discovers a CLAUDE.md
_SANDBOX_DIR = tempfile.mkdtemp(prefix="poly-cli-")
atexit.register(shutil.rmtree, _SANDBOX_DIR, ignore_errors=True)

_lock = threading.Lock()
_stats = {
    "calls": 0,
    "cli_calls": 0,
    "sdk_calls": 0,
    "failures": 0,
    "by_tier": {},
    "cost_usd": 0.0,
    "started": None,
}

_sdk_client = None


class ModelCallError(RuntimeError):
    """A model call failed after retries."""


class ModelRefusal(ModelCallError):
    """The model's safeguards declined the request. Retrying the same prompt
    on the same model won't help; callers may try another tier."""


def get_usage_stats():
    """Return a snapshot of calls made in the current session."""
    with _lock:
        snapshot = dict(_stats)
        snapshot["by_tier"] = dict(_stats["by_tier"])
    return snapshot


def backend_description():
    if BACKEND == "cli":
        return "all tiers via Claude Code CLI (Max subscription)"
    return "all tiers via Anthropic API (SDK, per-token billing)"


def _record(kind, tier, cost=0.0, failed=False):
    with _lock:
        if _stats["started"] is None:
            _stats["started"] = datetime.now().isoformat()
        _stats["calls"] += 1
        _stats[f"{kind}_calls"] += 1
        _stats["by_tier"][tier] = _stats["by_tier"].get(tier, 0) + 1
        _stats["cost_usd"] += cost or 0.0
        if failed:
            _stats["failures"] += 1


def call_model(model, system, user_message, max_tokens=1024,
               temperature=None, top_p=None, top_k=None, effort=None,
               state_cue=None):
    """
    Single model call. `model` is a tier name ("haiku", "sonnet", "opus").

    state_cue: optional sentence describing the current cognitive state
      (from inference.describe_sampling). Appended to the system prompt so
      neuromodulation still has an effect when raw sampling can't be sent.
    """
    if state_cue:
        system = f"{system}\n\n{state_cue}"

    if BACKEND == "cli":
        if not _CLI_AVAILABLE:
            raise ModelCallError("claude CLI not found on PATH (install Claude Code, "
                                 "or set POLY_BACKEND=sdk)")
        return _call_via_cli(model, system, user_message, effort)
    return _call_via_sdk(model, system, user_message, max_tokens, effort,
                         temperature=temperature, top_p=top_p, top_k=top_k)


def build_cli_args(model, system, effort=None):
    """Argument list for one isolated, tool-less CLI completion."""
    tier = tier_of(model)
    cli_model = CLI_ALIASES.get(tier, model)
    args = [
        _CLAUDE_CLI or "claude", "-p",
        "--model", cli_model,
        "--system-prompt", system,
        "--output-format", "json",
        "--tools", "",
        "--no-session-persistence",
        "--setting-sources", "project",
        "--strict-mcp-config",
        "--disable-slash-commands",
    ]
    if effort:
        args += ["--effort", effort]
    return args


def _call_via_cli(model, system, user_message, effort):
    tier = tier_of(model)
    args = build_cli_args(model, system, effort)

    # strip CLAUDECODE so the nested-session check doesn't block us
    env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}

    last_error = None
    for attempt in range(CLI_RETRIES + 1):
        try:
            result = subprocess.run(
                args,
                input=user_message,
                capture_output=True,
                text=True,
                timeout=CLI_TIMEOUT,
                env=env,
                cwd=_SANDBOX_DIR,
            )
        except subprocess.TimeoutExpired:
            last_error = f"timed out after {CLI_TIMEOUT:.0f}s"
            continue

        text, cost, error = parse_cli_output(result.returncode, result.stdout, result.stderr)
        if error is None:
            _record("cli", tier, cost=cost)
            return text
        if is_refusal(result.stdout):
            _record("cli", tier, failed=True)
            raise ModelRefusal(f"{tier} declined (safeguards)")
        last_error = error
        if attempt < CLI_RETRIES:
            time.sleep(1.5 * (attempt + 1))

    _record("cli", tier, failed=True)
    raise ModelCallError(f"Claude CLI call ({tier}) failed: {last_error}")


def is_refusal(stdout):
    try:
        return json.loads(stdout).get("stop_reason") == "refusal"
    except (json.JSONDecodeError, AttributeError):
        return False


def parse_cli_output(returncode, stdout, stderr):
    """Return (text, cost_usd, error_or_None) from one CLI run."""
    if returncode != 0:
        detail = (stderr or stdout or "").strip()[:500]
        return "", 0.0, f"exit {returncode}: {detail}"
    try:
        output = json.loads(stdout)
    except json.JSONDecodeError:
        text = (stdout or "").strip()
        return text, 0.0, None if text else "empty output"
    if output.get("is_error"):
        return "", 0.0, f"CLI reported error: {str(output.get('result', ''))[:500]}"
    text = str(output.get("result", "")).strip()
    if not text:
        return "", 0.0, "empty result"
    return text, float(output.get("total_cost_usd") or 0.0), None


def _get_sdk_client():
    global _sdk_client
    if _sdk_client is None:
        try:
            import anthropic
        except ImportError as e:
            raise ModelCallError("POLY_BACKEND=sdk needs `pip install anthropic`") from e
        _sdk_client = anthropic.Anthropic()
    return _sdk_client


def build_sdk_kwargs(model, system, user_message, max_tokens, effort=None,
                     temperature=None, top_p=None, top_k=None):
    tier = tier_of(model)
    kwargs = {
        "model": SDK_MODEL_IDS.get(tier, model),
        "max_tokens": max(max_tokens, 1024),  # leave room for adaptive thinking
        "system": system,
        "messages": [{"role": "user", "content": user_message}],
    }
    if effort:
        kwargs["output_config"] = {"effort": effort}
    if RAW_SAMPLING:
        # only for older models/API versions that still accept these.
        # the API refuses temperature and top_p together; prefer temperature.
        if temperature is not None:
            kwargs["temperature"] = temperature
        elif top_p is not None:
            kwargs["top_p"] = top_p
        if top_k is not None:
            kwargs["top_k"] = top_k
    return kwargs


def _call_via_sdk(model, system, user_message, max_tokens, effort,
                  temperature=None, top_p=None, top_k=None):
    tier = tier_of(model)
    client = _get_sdk_client()
    kwargs = build_sdk_kwargs(model, system, user_message, max_tokens, effort,
                              temperature=temperature, top_p=top_p, top_k=top_k)
    try:
        response = client.messages.create(**kwargs)
    except Exception as e:
        _record("sdk", tier, failed=True)
        raise ModelCallError(f"API call ({tier}) failed: {e}") from e
    _record("sdk", tier)
    text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
    if response.stop_reason == "refusal":
        raise ModelRefusal(f"{tier} declined (safeguards)")
    return text.strip()
