"""
The thalamus. Central router. Integrates signals from:
- Amygdala (emotional valence/arousal)
- RAS (arousal -> module count)
- Basal ganglia (habit biases)
- Hippocampus (relevant memories)

No API calls. This is the brain's switchboard.
"""

import re
from concurrent.futures import ThreadPoolExecutor

from midbrains import MIDBRAINS
from amygdala import score_input, update_mood_trace, get_emotional_context
from ras import get_arousal_level
from basal_ganglia import (
    load_habits, record_activation, get_habit_bias, extract_input_features
)
from hippocampus import retrieve, format_retrievals


def tokenize_words(text):
    """Extract actual words with boundaries. No substring matching."""
    return set(re.findall(r'\b[a-z]+\b', text.lower()))


def score_module(name, module, user_input, input_words, habit_bias):
    """Score activation strength for a mid-brain module."""
    score = 0.0

    # word-boundary trigger matching
    trigger_set = set(module["triggers"])
    matches = input_words & trigger_set
    score += len(matches) * 1.0

    # punctuation triggers (these ARE substring matches, intentionally)
    for punct in module.get("trigger_punctuation", []):
        if punct in user_input:
            score += 0.5

    # input length: longer inputs are more complex
    if len(user_input) > 200:
        score += 0.3

    # habit bias from basal ganglia
    score += habit_bias.get(name, 0)

    return score


def apply_inhibition(scores):
    """Strong modules suppress their inhibition targets."""
    for name, score in list(scores.items()):
        if score >= 1.0:
            module = MIDBRAINS[name]
            for inhibited in module["inhibits"]:
                if inhibited in scores:
                    scores[inhibited] *= 0.3
    return scores


def route(user_input, memory):
    """
    Full routing pipeline. Returns dict with:
    - active_modules, valence, arousal, mood, retrieved_memories,
      emotional_context, memory
    """
    # the two classifier calls (amygdala scoring, feature tagging) are
    # independent, so they run side by side
    with ThreadPoolExecutor(max_workers=2) as pool:
        amygdala_future = pool.submit(score_input, user_input)
        features_future = pool.submit(extract_input_features, user_input)
        valence, input_arousal = amygdala_future.result()
        input_features = features_future.result()

    # === AMYGDALA ===
    memory, mood = update_mood_trace(memory, valence, input_arousal)

    # === RAS ===
    arousal, min_modules, max_modules = get_arousal_level(memory, input_arousal)

    # === MIDBRAIN FEEDBACK INTO AROUSAL ===
    feedback_arousal = memory.get("_midbrain_feedback_arousal", 0)
    if feedback_arousal > 0.4:
        arousal = max(arousal, feedback_arousal * 0.6)

    # === BASAL GANGLIA ===
    habits = load_habits()
    habit_bias = get_habit_bias(habits, input_features)

    # === HIPPOCAMPUS ===
    retrieved = retrieve(user_input, memory)
    retrieved_text = format_retrievals(retrieved)

    # === EMOTIONAL CONTEXT ===
    emotional_context = get_emotional_context(memory)

    # === SCORE AND SELECT ===
    input_words = tokenize_words(user_input)
    scores = {}
    for name, module in MIDBRAINS.items():
        scores[name] = score_module(name, module, user_input, input_words, habit_bias)

    # high arousal inflates scores
    if arousal > 0.6:
        scores = {k: v + 0.3 for k, v in scores.items()}

    scores = apply_inhibition(scores)

    # === HABITUATION ===
    recent = memory.get("_recent_activations", [])
    if len(recent) >= 3:
        # modules active in all of the last 3 turns get dampened
        persistent = set(recent[0]) & set(recent[1]) & set(recent[2])
        for name in persistent:
            if name in scores:
                scores[name] = max(0.0, scores[name] - 0.3)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    selected = []
    for name, score in ranked:
        if len(selected) < min_modules:
            selected.append(name)
        elif score > 0.5 and len(selected) < max_modules:
            selected.append(name)

    # always fire at least one
    if not selected:
        selected.append(ranked[0][0])

    # === RECORD HABITS ===
    record_activation(habits, selected, input_features)

    # === STORE RECENT ACTIVATIONS FOR HABITUATION ===
    recent = memory.get("_recent_activations", [])
    recent.append(selected)
    memory["_recent_activations"] = recent[-3:]  # keep last 3 turns only

    return {
        "active_modules": selected,
        "valence": valence,
        "arousal": arousal,
        "mood": mood,
        "retrieved_memories": retrieved_text,
        "emotional_context": emotional_context,
        "memory": memory,
        "input_features": input_features,
    }


def determine_gating(input_features):
    """
    Dynamic hemispheric gating based on input character.
    Returns (left_modules, right_modules) as sets of module names.
    Modules can appear in both sets (sent to both hemispheres).
    """
    # defaults
    left = {"analytical", "adversarial", "predictive", "inhibitory"}
    right = {"reactive", "associative", "appetitive", "narrative"}

    # philosophical/abstract: associative helps logic, send to both
    if "topic_abstract" in input_features:
        left.add("associative")

    # emotional: structure helps process feeling, narrative contextualizes it
    if "topic_emotion" in input_features:
        right.add("analytical")
        right.add("inhibitory")

    # creative: adversarial perspective helps the intuitive side
    if "topic_creative" in input_features:
        right.add("adversarial")

    # technical: reactive gut-checks help catch assumptions
    if "topic_technical" in input_features:
        left.add("reactive")
        left.add("narrative")

    # history: narrative is primary, both hemispheres get it
    if "topic_history" in input_features:
        left.add("narrative")
        right.add("predictive")

    # long/complex input: both hemispheres get everything
    if "long_input" in input_features:
        all_modules = {"analytical", "adversarial", "reactive", "associative",
                       "appetitive", "predictive", "inhibitory", "narrative"}
        left = all_modules.copy()
        right = all_modules.copy()

    # questions: send appetitive to left (motivation clarifies reasoning)
    if "has_question" in input_features:
        left.add("appetitive")
        left.add("predictive")

    return left, right


def measure_hemispheric_tension(left_thought, right_thought):
    """
    Score how much the hemispheres disagree after cross-talk.
    High tension = the model that integrates them needs to be smarter.
    Returns a float 0.0 to 1.0.
    """
    left_words = set(re.findall(r'[a-z]+', left_thought.lower()))
    right_words = set(re.findall(r'[a-z]+', right_thought.lower()))

    # check for contradictory framing
    negation = {"but", "however", "wrong", "disagree", "not", "no", "doubt",
                "problem", "issue", "fail", "incorrect", "false"}
    affirmation = {"agree", "yes", "right", "correct", "true", "exactly",
                   "confirms", "supports", "aligns"}
    caution = {"risk", "danger", "threat", "careful", "warning", "trap",
               "concern", "suspicious"}
    appetite = {"opportunity", "exciting", "potential", "promising", "want",
                "could", "build", "explore", "open"}

    tension = 0.0

    # negation vs affirmation split
    left_neg = len(left_words & negation)
    left_aff = len(left_words & affirmation)
    right_neg = len(right_words & negation)
    right_aff = len(right_words & affirmation)
    if left_neg > left_aff and right_aff > right_neg:
        tension += 0.5
    elif right_neg > right_aff and left_aff > left_neg:
        tension += 0.5

    # caution vs appetite split
    left_caut = len(left_words & caution)
    left_app = len(left_words & appetite)
    right_caut = len(right_words & caution)
    right_app = len(right_words & appetite)
    if left_caut > left_app and right_app > right_caut:
        tension += 0.4
    elif right_caut > right_app and left_app > left_caut:
        tension += 0.4

    # low word overlap between hemispheres = divergent thinking
    if left_words and right_words:
        overlap = len(left_words & right_words) / max(len(left_words | right_words), 1)
        if overlap < 0.15:
            tension += 0.3

    return min(1.0, tension)


ESCALATION_THRESHOLD = 2.5


def escalation_score(user_input, narrative, midbrain_outputs, arousal,
                     left_thought="", right_thought=""):
    """How strongly this turn calls for the bigger model."""
    score = 0

    if len(user_input) > 300:
        score += 1

    depth_words = {"explain", "deeply", "really", "actually", "fundamentally",
                   "meaning", "conscious", "understand", "truth",
                   "exist", "paradox", "contradict", "reconcile"}
    input_words = tokenize_words(user_input)
    score += len(input_words & depth_words) * 0.5

    # mid-brain disagreement
    combined = " ".join(midbrain_outputs).lower()
    tension_pairs = [("risk", "opportunity"), ("dangerous", "exciting"),
                     ("wrong", "right"), ("fear", "desire"), ("threat", "chance")]
    for a, b in tension_pairs:
        if a in combined and b in combined:
            score += 0.5

    # long shared history: a little more weight, not a full point. the old
    # 3000-char threshold was crossed by the third turn and stayed crossed,
    # so it acted as a constant +1 rather than a signal.
    if len(narrative) > 8000:
        score += 0.5

    if arousal > 0.7:
        score += 0.5

    # hemispheric tension
    if left_thought and right_thought:
        tension = measure_hemispheric_tension(left_thought, right_thought)
        score += tension * 2.0  # high tension is a strong escalation signal

    return round(score, 2)


def should_escalate_to_opus(user_input, narrative, midbrain_outputs, arousal,
                            left_thought="", right_thought=""):
    """Decide if this turn warrants Opus."""
    return escalation_score(user_input, narrative, midbrain_outputs, arousal,
                            left_thought, right_thought) >= ESCALATION_THRESHOLD
