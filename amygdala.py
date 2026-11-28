"""
Amygdala. Emotional tagging and trajectory tracking.
Uses a Haiku call to score valence/arousal (replaces keyword lexicon).
Tracks mood over time. Feeds into thalamus routing and hemispheric processing.

The "mood" of the system is an emergent property of
input history, not a conscious choice. Just like yours.
"""

import re

from client import call_model
from models import HAIKU, EFFORT

AMYGDALA_PROMPT = (
    "Score the emotional valence and arousal of this input. "
    "Valence: -1.0 (negative) to 1.0 (positive). "
    "Arousal: 0.0 (calm) to 1.0 (intense). "
    "Output ONLY two numbers separated by a comma. Nothing else. "
    "Example: 0.3,0.7"
)

AMYGDALA_MODEL = HAIKU


def tokenize(text):
    return re.findall(r'[a-z]+', text.lower())


def parse_scores(raw):
    """Pull (valence, arousal) out of a reply like '0.3,0.7' or 'Valence: -0.2, arousal 0.8'."""
    nums = re.findall(r'-?\d+(?:\.\d+)?', raw or "")
    if len(nums) < 2:
        raise ValueError(f"expected two numbers, got {raw!r}")
    valence = max(-1.0, min(1.0, float(nums[0])))
    arousal = max(0.0, min(1.0, float(nums[1])))
    return round(valence, 2), round(arousal, 2)


def score_input(user_input):
    """
    Score the emotional valence and arousal of an input via Haiku.
    Returns (valence, arousal).
    Falls back to (0.0, 0.3) if the call fails.
    """
    try:
        raw = call_model(AMYGDALA_MODEL, AMYGDALA_PROMPT, user_input, max_tokens=20,
                         temperature=0.2, effort=EFFORT["classifier"])
        return parse_scores(raw)
    except Exception:
        return 0.0, 0.3


def get_mood_label(valence, arousal):
    """Map valence/arousal to a human-readable mood label."""
    if arousal < 0.3:
        if valence > 0.2:
            return "calm-positive"
        elif valence < -0.2:
            return "low-negative"
        else:
            return "flat"
    elif arousal < 0.6:
        if valence > 0.2:
            return "engaged-positive"
        elif valence < -0.2:
            return "uneasy"
        else:
            return "alert"
    else:
        if valence > 0.2:
            return "excited"
        elif valence < -0.2:
            return "agitated"
        else:
            return "activated"


def update_mood_trace(memory, valence, arousal):
    """Append to the mood trajectory. Keeps last 50 entries."""
    mood = get_mood_label(valence, arousal)
    entry = {"valence": valence, "arousal": arousal, "label": mood}
    memory.setdefault("mood_trace", []).append(entry)
    if len(memory["mood_trace"]) > 50:
        memory["mood_trace"] = memory["mood_trace"][-50:]
    return memory, mood


def process_midbrain_feedback(memory, midbrain_results):
    """
    Let midbrain emotional content feed back into mood trace.
    The midbrains detect intensity the amygdala might miss.
    """
    intensity_markers = {
        "vertigo": 0.7, "flinch": 0.6, "sharp": 0.5, "weight": 0.4,
        "uneasy": 0.6, "unease": 0.6, "exposure": 0.5, "vulnerable": 0.6,
        "excited": 0.7, "pleasure": 0.6, "click": 0.4, "snap": 0.4,
        "relief": 0.5, "loss": 0.5, "grief": 0.7, "tender": 0.5,
        "gut": 0.5, "hit": 0.5, "spike": 0.6, "pull": 0.4,
        "disorienting": 0.6, "grounding": 0.4, "surprise": 0.5,
    }

    combined = " ".join(midbrain_results.values()).lower()
    tokens = tokenize(combined)

    feedback_arousal = 0.0
    matches = 0

    for token in tokens:
        if token in intensity_markers:
            feedback_arousal += intensity_markers[token]
            matches += 1

    if matches > 0:
        feedback_arousal = min(1.0, feedback_arousal / matches)
        memory["_midbrain_feedback_arousal"] = round(feedback_arousal, 3)
    else:
        # nothing intense this turn: let last turn's spike fade instead of
        # persisting forever (it used to stay at its last value indefinitely)
        prior = memory.get("_midbrain_feedback_arousal", 0.0)
        memory["_midbrain_feedback_arousal"] = round(prior * 0.5, 3)

    return memory


def get_emotional_context(memory):
    """
    Summarize recent emotional trajectory for injection into prompts.
    """
    trace = memory.get("mood_trace", [])
    if not trace:
        return "No emotional history yet."

    recent = trace[-5:]
    labels = [e["label"] for e in recent]

    if len(recent) >= 3:
        recent_valences = [e["valence"] for e in recent[-3:]]
        if all(v > recent_valences[0] for v in recent_valences[1:]):
            trajectory = "mood trending upward"
        elif all(v < recent_valences[0] for v in recent_valences[1:]):
            trajectory = "mood trending downward"
        else:
            trajectory = "mood fluctuating"
    else:
        trajectory = "too early to tell"

    current = labels[-1]
    context = f"Current mood: {current}. Recent: {', '.join(labels)}. {trajectory}."

    feedback_arousal = memory.get("_midbrain_feedback_arousal", 0.0)
    if feedback_arousal > 0.5:
        context += " Internal processing intensity was elevated last turn."

    return context
