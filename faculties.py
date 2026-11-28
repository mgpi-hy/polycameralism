"""
Background perception faculties. Always-on, always cheap.
Fire every turn, feed into thalamus routing and midbrain prompts.
Each has two modes. The model picks whichever fits.
They don't think. They notice.

Inference params are static: faculties want precision, not creativity.

Each faculty also declares what it gets to look at ("context"):
  input        - just the new user message
  conversation - the last couple of exchanges, then the new message
  self         - Poly's own recent replies (proprioception watches the
                 mind's output, so it has to actually see that output)
"""

from models import HAIKU

FACULTIES = {
    "linguistic": {
        "prompt": (
            "OUTPUT ONLY comma-separated tags. NO sentences. NO explanation.\n"
            "Tag the linguistic signal.\n"
            "Example output: casual-register, hedging, precision-as-armor"
        ),
        "model": HAIKU,
        "context": "input",
        "inference": {"temperature": 0.2},
    },
    "pattern": {
        "prompt": (
            "OUTPUT ONLY comma-separated tags. NO sentences. NO explanation.\n"
            "Tag structural parallels or say no-connection.\n"
            "Example output: callback: rome-thread, rhymes-with: entropy"
        ),
        "model": HAIKU,
        "context": "conversation",
        "inference": {"temperature": 0.5},  # needs to find lateral connections
    },
    "social": {
        "prompt": (
            "OUTPUT ONLY comma-separated tags. NO sentences. NO explanation.\n"
            "Tag the social signal: intent and relational move.\n"
            "Example output: testing, guarded, power-probe"
        ),
        "model": HAIKU,
        "context": "conversation",
        "inference": {"temperature": 0.2},
    },
    "aesthetic": {
        "prompt": (
            "OUTPUT ONLY comma-separated tags. NO sentences. NO explanation.\n"
            "Tag the formal quality of the input.\n"
            "Example output: compressed, rough-edged, dense"
        ),
        "model": HAIKU,
        "context": "input",
        "inference": {"temperature": 0.4},  # subjective, slight variation good
    },
    "temporal": {
        "prompt": (
            "OUTPUT ONLY comma-separated tags. NO sentences. NO explanation.\n"
            "Tag what shifted or where conversation is heading.\n"
            "Example output: topic-shift, accelerating, building-toward: confrontation"
        ),
        "model": HAIKU,
        "context": "conversation",
        "inference": {"temperature": 0.3},
    },
    "salience": {
        "prompt": (
            "OUTPUT ONLY comma-separated tags. NO sentences. NO explanation.\n"
            "Tag what's load-bearing vs scaffolding, said vs unsaid.\n"
            "Example output: core: identity-question, unsaid: loneliness"
        ),
        "model": HAIKU,
        "context": "input",
        "inference": {"temperature": 0.3},
    },
    "proprioceptive": {
        "prompt": (
            "OUTPUT ONLY comma-separated tags. NO sentences. NO explanation.\n"
            "You are monitoring a mind's OUTPUT patterns, not your own state.\n"
            "Tag: repetition, circling, register-shift, over/undershoot, temperature.\n"
            "Example output: running-hot, register-locked, intensity-mismatch"
        ),
        "model": HAIKU,
        "context": "self",
        "inference": {"temperature": 0.2},
    },
}
