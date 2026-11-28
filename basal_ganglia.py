"""
Basal ganglia. Habit formation and procedural memory.
No API calls. Tracks which mid-brain modules were active
for which types of input and biases future routing accordingly.

If reactive + associative consistently fire together on questions,
the system learns to activate both faster next time a question arrives.

This is procedural learning. Slow, statistical, unconscious.
"""

import re

from client import call_model
from models import HAIKU, EFFORT
from state import state_path, read_json, write_json_atomic

HABITS_FILE = state_path("habits.json")

# how many observations of a feature before its habits count at full strength
HABIT_CONFIDENCE_TURNS = 10
# ceiling on the total habit bonus any one module can get in a turn
MAX_HABIT_BIAS = 0.5


def _empty_habits():
    return {"co_activations": {}, "input_patterns": {}}


def load_habits():
    habits = read_json(HABITS_FILE, _empty_habits)
    habits.setdefault("co_activations", {})
    habits.setdefault("input_patterns", {})
    return habits


def save_habits(habits):
    write_json_atomic(HABITS_FILE, habits)


def record_activation(habits, active_modules, input_features):
    """
    Record which modules fired together and what input features
    triggered them. Builds up co-activation statistics over time.

    input_features: list of strings like ["has_question", "long_input", "emotional"]
    """
    # track co-activations: which modules fire together
    key = "|".join(sorted(active_modules))
    habits["co_activations"][key] = habits["co_activations"].get(key, 0) + 1

    # track input_pattern -> module associations
    for feature in input_features:
        if feature not in habits["input_patterns"]:
            habits["input_patterns"][feature] = {}
        for module in active_modules:
            habits["input_patterns"][feature][module] = (
                habits["input_patterns"][feature].get(module, 0) + 1
            )

    save_habits(habits)
    return habits


def get_habit_bias(habits, input_features):
    """
    Given current input features, return a dict of module -> bonus score
    based on learned associations. Modules that historically fired for
    similar inputs get a boost.

    The bonus is averaged across features (not summed, which let one module
    collect +0.5 per feature and lock itself in permanently), scaled by how
    much evidence each feature has, and capped at MAX_HABIT_BIAS.
    """
    totals = {}
    weight = 0
    for feature in input_features:
        patterns = habits.get("input_patterns", {}).get(feature, {})
        if not patterns:
            continue
        weight += 1
        max_count = max(patterns.values())
        observations = sum(patterns.values())
        confidence = min(1.0, observations / HABIT_CONFIDENCE_TURNS)
        for module, count in patterns.items():
            bonus = MAX_HABIT_BIAS * (count / max_count) * confidence
            totals[module] = totals.get(module, 0.0) + bonus

    if not weight:
        return {}
    return {m: round(min(MAX_HABIT_BIAS, v / weight), 3) for m, v in totals.items()}


FEATURE_PROMPT = (
    "Classify this input. Pick 1-3 tags from ONLY this list: "
    "emotion, abstract, creative, technical, social, history. "
    "Output ONLY the tags, comma-separated. Nothing else."
)

FEATURE_MODEL = HAIKU

VALID_FEATURES = {
    "emotion": "topic_emotion",
    "abstract": "topic_abstract",
    "creative": "topic_creative",
    "technical": "topic_technical",
    "social": "topic_social",
    "history": "topic_history",
}


def extract_input_features(user_input):
    """
    Classify input via Haiku call. Returns list of feature strings.
    Falls back to structural features only if the call fails.
    """
    features = []

    if "?" in user_input:
        features.append("has_question")
    if "!" in user_input:
        features.append("has_exclamation")
    if len(user_input) > 200:
        features.append("long_input")
    elif len(user_input) < 30:
        features.append("short_input")

    try:
        raw = call_model(FEATURE_MODEL, FEATURE_PROMPT, user_input, max_tokens=10,
                         temperature=0.2, effort=EFFORT["classifier"]).lower()
        tags = re.findall(r"[a-z]+", raw)
        for tag in tags:
            if tag in VALID_FEATURES:
                features.append(VALID_FEATURES[tag])
    except Exception:
        pass

    if not features:
        features.append("generic")

    return features
