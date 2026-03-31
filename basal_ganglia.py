"""
Basal ganglia. Habit formation and procedural memory.
No API calls. Tracks which mid-brain modules were active
for which types of input and biases future routing accordingly.

If reactive + associative consistently fire together on questions,
the system learns to activate both faster next time a question arrives.

This is procedural learning. Slow, statistical, unconscious.
"""

import json
import os

from client import call_model

HABITS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "habits.json")


def load_habits():
    if not os.path.exists(HABITS_FILE):
        return {"co_activations": {}, "input_patterns": {}}
    with open(HABITS_FILE, "r") as f:
        return json.load(f)


def save_habits(habits):
    with open(HABITS_FILE, "w") as f:
        json.dump(habits, f, indent=2)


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
    """
    bias = {}
    for feature in input_features:
        patterns = habits.get("input_patterns", {}).get(feature, {})
        if not patterns:
            continue
        # normalize: the most-activated module for this feature gets +0.5
        max_count = max(patterns.values()) if patterns else 1
        for module, count in patterns.items():
            bonus = 0.5 * (count / max_count)
            bias[module] = bias.get(module, 0) + bonus

    return bias


FEATURE_PROMPT = (
    "Classify this input. Pick 1-3 tags from ONLY this list: "
    "emotion, abstract, creative, technical, social, history. "
    "Output ONLY the tags, comma-separated. Nothing else."
)

FEATURE_MODEL = "claude-haiku-4-5-20251001"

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
                         temperature=0.2).lower()
        tags = [t.strip() for t in raw.split(",")]
        for tag in tags:
            if tag in VALID_FEATURES:
                features.append(VALID_FEATURES[tag])
    except Exception:
        pass

    if not features:
        features.append("generic")

    return features
