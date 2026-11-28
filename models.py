"""
Model tiers. One place to change which model does what.

Code everywhere else names a tier ("haiku", "sonnet", "opus"), never a
dated model ID. The client maps tiers to a backend:

  CLI (default): `claude -p --model <alias>`. Aliases always resolve to the
    newest model in that tier, billed against the Max subscription.
  SDK (opt-in, POLY_BACKEND=sdk): the anthropic Python package, billed per
    token, using the IDs in SDK_MODEL_IDS below.

Override any tier with an env var, e.g. POLY_MODEL_SONNET=opus to run the
hemispheres on Opus, or POLY_MODEL_HAIKU=claude-haiku-5-5 to pin an ID.
"""

import os

HAIKU = "haiku"
SONNET = "sonnet"
OPUS = "opus"

TIERS = (HAIKU, SONNET, OPUS)

# what the CLI is told for each tier (aliases track the newest model)
CLI_ALIASES = {
    HAIKU: os.environ.get("POLY_MODEL_HAIKU", "haiku"),
    SONNET: os.environ.get("POLY_MODEL_SONNET", "sonnet"),
    OPUS: os.environ.get("POLY_MODEL_OPUS", "opus"),
}

# what the SDK is told for each tier (exact IDs, no date suffixes)
SDK_MODEL_IDS = {
    HAIKU: os.environ.get("POLY_MODEL_HAIKU", "claude-haiku-5-5"),
    SONNET: os.environ.get("POLY_MODEL_SONNET", "claude-sonnet-5-5"),
    OPUS: os.environ.get("POLY_MODEL_OPUS", "claude-opus-5-5"),
}

# reasoning effort per role. Perception and fragments want speed;
# the voice that actually speaks gets more room.
EFFORT = {
    "faculty": os.environ.get("POLY_EFFORT_FACULTY", "low"),
    "classifier": os.environ.get("POLY_EFFORT_CLASSIFIER", "low"),
    "midbrain": os.environ.get("POLY_EFFORT_MIDBRAIN", "low"),
    "hemisphere": os.environ.get("POLY_EFFORT_HEMISPHERE", "medium"),
    "metaself": os.environ.get("POLY_EFFORT_METASELF", "medium"),
    "metaself_escalated": os.environ.get("POLY_EFFORT_ESCALATED", "high"),
    "consolidation": os.environ.get("POLY_EFFORT_CONSOLIDATION", "low"),
}


def tier_of(model):
    """Best-effort tier for a model name (tier, alias, or full ID)."""
    name = (model or "").lower()
    for tier in TIERS:
        if tier in name:
            return tier
    return name
