"""
Background perception faculties. Always-on, always cheap.
Fire every turn, feed into thalamus routing and midbrain prompts.
Each has two modes. The model picks whichever fits.
They don't think. They notice.

Inference params are static: faculties want precision, not creativity.
"""

FACULTIES = {
    "linguistic": {
        "prompt": (
            "OUTPUT ONLY comma-separated tags. NO sentences. NO explanation.\n"
            "Tag the linguistic signal.\n"
            "Example output: casual-register, hedging, precision-as-armor"
        ),
        "model": "claude-haiku-4-5-20251001",
        "inference": {"temperature": 0.2},
    },
    "pattern": {
        "prompt": (
            "OUTPUT ONLY comma-separated tags. NO sentences. NO explanation.\n"
            "Tag structural parallels or say no-connection.\n"
            "Example output: callback: rome-thread, rhymes-with: entropy"
        ),
        "model": "claude-haiku-4-5-20251001",
        "inference": {"temperature": 0.5},  # needs to find lateral connections
    },
    "social": {
        "prompt": (
            "OUTPUT ONLY comma-separated tags. NO sentences. NO explanation.\n"
            "Tag the social signal: intent and relational move.\n"
            "Example output: testing, guarded, power-probe"
        ),
        "model": "claude-haiku-4-5-20251001",
        "inference": {"temperature": 0.2},
    },
    "aesthetic": {
        "prompt": (
            "OUTPUT ONLY comma-separated tags. NO sentences. NO explanation.\n"
            "Tag the formal quality of the input.\n"
            "Example output: compressed, rough-edged, dense"
        ),
        "model": "claude-haiku-4-5-20251001",
        "inference": {"temperature": 0.4},  # subjective, slight variation good
    },
    "temporal": {
        "prompt": (
            "OUTPUT ONLY comma-separated tags. NO sentences. NO explanation.\n"
            "Tag what shifted or where conversation is heading.\n"
            "Example output: topic-shift, accelerating, building-toward: confrontation"
        ),
        "model": "claude-haiku-4-5-20251001",
        "inference": {"temperature": 0.3},
    },
    "salience": {
        "prompt": (
            "OUTPUT ONLY comma-separated tags. NO sentences. NO explanation.\n"
            "Tag what's load-bearing vs scaffolding, said vs unsaid.\n"
            "Example output: core: identity-question, unsaid: loneliness"
        ),
        "model": "claude-haiku-4-5-20251001",
        "inference": {"temperature": 0.3},
    },
    "proprioceptive": {
        "prompt": (
            "OUTPUT ONLY comma-separated tags. NO sentences. NO explanation.\n"
            "You are monitoring a mind's OUTPUT patterns, not your own state.\n"
            "Tag: repetition, circling, register-shift, over/undershoot, temperature.\n"
            "Example output: running-hot, register-locked, intensity-mismatch"
        ),
        "model": "claude-haiku-4-5-20251001",
        "inference": {"temperature": 0.2},
    },
}
