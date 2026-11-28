"""
Dynamic inference parameter resolution.

Base params come from module definitions. This layer adjusts them
based on arousal, mood, proprioceptive feedback, and conversation state.

This is the neuromodulatory system: serotonin, dopamine, norepinephrine
expressed as sampling parameters. High arousal = norepinephrine flooding =
hotter temperatures, wider sampling. Calm state = serotonin baseline =
tighter, more precise outputs.

Psychedelic mode: 5-HT2A agonist analog. Dissolves default mode network,
collapses gating thresholds, floods all modules with maximum entropy.
The inhibitory system gets quieter, not louder. Pattern recognition
goes into overdrive. The distinction between "relevant" and "irrelevant"
becomes unreliable, which is the point.
"""


def resolve_inference(base_params, state):
    """
    Adjust inference params based on current cognitive state.

    base_params: dict from module definition, e.g. {"temperature": 0.9, "top_p": 0.95}
    state: dict with keys:
        arousal: float 0-1
        mood: str (mood label)
        circling: bool (proprioceptive detected repetition)
        turn_count: int
        psychedelic: bool

    Returns: dict with adjusted temperature, top_p, top_k (only keys that exist)
    """
    params = dict(base_params)
    arousal = state.get("arousal", 0.3)
    mood = state.get("mood", "alert")
    circling = state.get("circling", False)
    turn_count = state.get("turn_count", 0)
    tripping = state.get("psychedelic", False)

    base_temp = params.get("temperature", 1.0)

    # === PSYCHEDELIC MODE (5-HT2A agonist) ===
    # overrides most other modulation. everything goes wide.
    if tripping:
        params["temperature"] = min(1.0, max(base_temp, 0.85) + 0.15)
        params["top_p"] = 0.99
        # remove top_k entirely: no hard cutoffs under psychedelics
        params.pop("top_k", None)
        # inhibitory modules get suppressed at the sampling level
        # (caller handles this by checking module name, but we can
        #  detect it from the base params: low base_temp = precision module)
        if base_temp < 0.5:
            # precision modules still get hot, but less than creative ones
            params["temperature"] = 0.8
        # clamp and return early, skip normal modulation
        params["temperature"] = round(min(1.0, params["temperature"]), 2)
        params["top_p"] = round(min(1.0, params["top_p"]), 2)
        return params

    # === AROUSAL MODULATION (norepinephrine analog) ===
    # high arousal widens sampling, low arousal tightens it
    if arousal > 0.7:
        params["temperature"] = min(1.0, base_temp + 0.15)
        if "top_p" in params:
            params["top_p"] = min(1.0, params["top_p"] + 0.05)
        if "top_k" in params:
            params["top_k"] = min(200, params["top_k"] + 30)
    elif arousal < 0.2:
        params["temperature"] = max(0.1, base_temp - 0.15)
        if "top_p" in params:
            params["top_p"] = max(0.5, params["top_p"] - 0.1)
        if "top_k" in params:
            params["top_k"] = max(10, params["top_k"] - 20)

    # === MOOD MODULATION (serotonin/dopamine analog) ===
    if mood in ("agitated", "activated"):
        # system running hot: push creative modules hotter, precision modules cooler
        if base_temp > 0.6:
            params["temperature"] = min(1.0, params["temperature"] + 0.1)
        else:
            params["temperature"] = max(0.1, params["temperature"] - 0.1)
    elif mood in ("flat", "low-negative"):
        # system sluggish: warm everything up slightly to prevent dullness
        params["temperature"] = min(1.0, params["temperature"] + 0.1)
    elif mood in ("excited", "engaged-positive"):
        # good state: let hot modules run, don't touch cool ones
        if base_temp > 0.6:
            params["temperature"] = min(1.0, params["temperature"] + 0.05)

    # === ANTI-CIRCLING (pattern-break analog) ===
    # if proprioceptive detects repetition, shake up sampling hard
    if circling:
        params["temperature"] = min(1.0, params["temperature"] + 0.2)
        if "top_p" in params:
            params["top_p"] = min(1.0, params["top_p"] + 0.1)
        if "top_k" in params:
            params["top_k"] = min(200, params["top_k"] + 40)

    # === EARLY CONVERSATION WARMTH ===
    # first few turns: slightly hotter to establish personality range
    if turn_count < 3:
        params["temperature"] = min(1.0, params["temperature"] + 0.05)

    # clamp everything
    if "temperature" in params:
        params["temperature"] = round(max(0.0, min(1.0, params["temperature"])), 2)
    if "top_p" in params:
        params["top_p"] = round(max(0.0, min(1.0, params["top_p"])), 2)
    if "top_k" in params:
        params["top_k"] = max(1, min(200, int(params["top_k"])))

    return params


def resolve_faculty_inference(base_params, state):
    """
    Faculty inference adjustment. Much lighter touch than midbrains.
    Faculties are perceptual, not creative; they mostly stay static.
    Circling and psychedelic mode widen them.
    """
    params = dict(base_params)
    circling = state.get("circling", False)
    tripping = state.get("psychedelic", False)

    if tripping:
        # faculties perceive more loosely: notice things you'd normally filter out
        base_temp = params.get("temperature", 0.3)
        params["temperature"] = round(min(0.8, base_temp + 0.35), 2)
        return params

    if circling:
        base_temp = params.get("temperature", 0.3)
        params["temperature"] = min(0.6, base_temp + 0.15)

    return params


def describe_sampling(params, base_params=None):
    """
    Turn resolved sampling params into a one-line state cue for the prompt.

    Current models and the CLI don't take raw temperature/top_p/top_k, so the
    neuromodulatory state has to reach the model as language instead. The cue
    describes the *shift* from the module's own baseline when one is given,
    so a naturally hot module isn't told to run hot every single turn.

    Returns "" when nothing notable is going on.
    """
    temp = params.get("temperature")
    if temp is None:
        return ""
    base = (base_params or {}).get("temperature", temp)
    shift = temp - base
    wide = params.get("top_p", 0) >= 0.99 and "top_k" not in params

    if temp >= 0.95 and wide:
        return ("Current state: unfiltered. Let improbable associations through; "
                "the strange connection is more useful than the safe one.")
    if shift >= 0.15 or temp >= 0.95:
        return ("Current state: running hot. Reach past the first association; "
                "take the less obvious word, image, or angle.")
    if shift >= 0.05:
        return "Current state: slightly loosened. Allow one unexpected turn."
    if shift <= -0.15 or temp <= 0.25:
        return ("Current state: tight and exact. Most precise word, no ornament, "
                "no speculation beyond what the input supports.")
    if shift <= -0.05:
        return "Current state: a little more careful than usual. Prefer precision."
    return ""
