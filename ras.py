"""
Reticular Activating System. Arousal and alertness regulation.
No API calls. Controls how many modules fire per turn.

High arousal -> more modules, wider activation, more likely to escalate.
Low arousal -> fewer modules, cheaper turns.

Arousal has momentum: it decays slowly rather than resetting each turn.
"""

from datetime import datetime


def get_arousal_level(memory, input_arousal):
    """
    Compute current arousal from:
    - Input emotional arousal (from amygdala)
    - Prior arousal level (momentum/decay)
    - Input frequency (rapid messages = higher arousal)
    - Novelty (how different from recent inputs)

    Returns (arousal, min_modules, max_modules).
    """
    # start with amygdala's reading
    arousal = input_arousal

    # momentum: blend with prior arousal (exponential decay toward input)
    prior_arousal = memory.get("_arousal", 0.3)
    arousal = 0.6 * arousal + 0.4 * prior_arousal  # 60% new, 40% old

    # recency boost
    narrative = memory.get("narrative", [])
    user_entries = [e for e in narrative if e.get("type") == "user_input"]
    if len(user_entries) >= 2:
        recent_timestamps = []
        for entry in user_entries[-5:]:
            try:
                ts = datetime.fromisoformat(entry["timestamp"])
                recent_timestamps.append(ts)
            except (ValueError, KeyError):
                pass
        if len(recent_timestamps) >= 2:
            gaps = []
            for i in range(1, len(recent_timestamps)):
                gap = (recent_timestamps[i] - recent_timestamps[i - 1]).total_seconds()
                gaps.append(gap)
            avg_gap = sum(gaps) / len(gaps)
            if avg_gap < 30:
                arousal = min(1.0, arousal + 0.2)
            elif avg_gap > 300:
                arousal = max(0.0, arousal - 0.1)

    # novelty check
    if len(user_entries) >= 2:
        last_input = user_entries[-2].get("content", "")
        current_input = user_entries[-1].get("content", "")
        last_words = set(last_input.lower().split())
        curr_words = set(current_input.lower().split())
        if last_words and curr_words:
            overlap = len(last_words & curr_words) / max(len(curr_words), 1)
            if overlap > 0.5:
                arousal = max(0.0, arousal - 0.15)
            elif overlap < 0.1:
                arousal = min(1.0, arousal + 0.1)

    arousal = max(0.0, min(1.0, arousal))

    # persist arousal for next turn's momentum calculation
    memory["_arousal"] = arousal

    # map to module counts
    if arousal < 0.3:
        min_modules, max_modules = 1, 2
    elif arousal < 0.6:
        min_modules, max_modules = 2, 3
    else:
        min_modules, max_modules = 2, 4

    return arousal, min_modules, max_modules
