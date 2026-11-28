"""
Shared narrative memory. The connective tissue that makes
many separate processes believe they are one person.

Sleep/consolidation every 12 turns.
"""

from datetime import datetime

from client import call_model
from models import HAIKU, EFFORT, tier_of
from state import state_path, read_json, write_json_atomic

MEMORY_FILE = state_path("narrative.json")
CONSOLIDATION_INTERVAL = 12
MAX_CONSOLIDATED = 8
MAX_EPISODES = 20

TRUNCATABLE_TYPES = {"midbrain", "left_thought", "right_thought"}


def truncate_for_storage(content, max_chars=300):
    """Truncate verbose internal thoughts before persisting to narrative."""
    if len(content) <= max_chars:
        return content
    # try to cut at a sentence boundary
    truncated = content[:max_chars]
    last_period = truncated.rfind('.')
    last_newline = truncated.rfind('\n')
    cut_point = max(last_period, last_newline)
    if cut_point > max_chars * 0.5:
        return truncated[:cut_point + 1]
    return truncated + "..."


def new_memory():
    return {
        "identity": "POLYCAMERALISM",
        "born": datetime.now().isoformat(),
        "narrative": [],
        "consolidated": [],
        "episodes": [],
        "turn_count": 0,
        "mood_trace": [],
    }


def load_memory():
    memory = read_json(MEMORY_FILE, new_memory)
    for key, value in new_memory().items():
        memory.setdefault(key, value)
    return memory


def save_memory(memory):
    write_json_atomic(MEMORY_FILE, memory)


def append_entry(memory, entry_type, content, metadata=None):
    meta = metadata or {}
    # truncate verbose internal thought types for storage
    stored_content = (
        truncate_for_storage(content, max_chars=300)
        if entry_type in TRUNCATABLE_TYPES
        else content
    )
    entry = {
        "timestamp": datetime.now().isoformat(),
        "type": entry_type,
        "content": stored_content,
        "_meta": meta,
    }
    memory["narrative"].append(entry)
    # only count actual user turns for sleep cycle timing
    if entry_type == "user_input":
        memory["turn_count"] += 1
    # escalated turns are the ones worth remembering past consolidation.
    # the label is phenomenological on purpose: Poly isn't supposed to
    # know which model it ran on.
    if entry_type == "response" and tier_of(meta.get("model", "")) == "opus":
        record_episode(memory, content, episode_type="a moment that took everything I had")
    return memory


def recent_entries(memory, entry_type, n):
    """Last n narrative entries of one type, oldest first."""
    found = [e for e in memory.get("narrative", []) if e.get("type") == entry_type]
    return found[-n:] if n else []


def recent_exchanges_text(memory, n=2, skip_latest_input=True):
    """Plain transcript of the last n user/response exchanges."""
    entries = [e for e in memory.get("narrative", [])
               if e.get("type") in ("user_input", "response")]
    if skip_latest_input and entries and entries[-1]["type"] == "user_input":
        entries = entries[:-1]
    entries = entries[-2 * n:] if n else []
    lines = []
    for e in entries:
        who = "them" if e["type"] == "user_input" else "me"
        lines.append(f"{who}: {truncate_for_storage(e['content'], 400)}")
    return "\n".join(lines)


def get_narrative_text(memory, max_entries=40):
    """Render narrative as first-person stream. Strip hidden metadata."""
    lines = []

    for ep in memory.get("episodes", []):
        lines.append(f"[key moment: {ep['type']}] {ep['content']}")

    for summary in memory.get("consolidated", []):
        lines.append(f"[distant memory] {summary}")

    recent = memory["narrative"][-max_entries:]
    type_labels = {
        "user_input": "The user said",
        "thought": "I was thinking",
        "midbrain": "I sensed",
        "left_thought": "I reasoned",
        "right_thought": "I intuited",
        "response": "I said",
        "mood": "I was feeling",
    }
    for entry in recent:
        ts = entry["timestamp"][:16]
        label = type_labels.get(entry["type"], "I noted")
        lines.append(f"[{ts}] {label}: {entry['content']}")

    return "\n".join(lines) if lines else "(I just woke up. No memories yet.)"


def _summarize(prompt, text):
    return call_model(HAIKU, prompt, text, max_tokens=512, temperature=0.3,
                      effort=EFFORT["consolidation"])


CONSOLIDATION_PROMPT = (
    "You are a memory consolidation process. Compress the following "
    "stream of experiences into 2-3 dense summary sentences that "
    "capture the essential facts, emotional tone, and any important "
    "patterns. Write in first person. These are YOUR memories. "
    "Entries marked [HIGH-SIGNAL] contain user messages or your "
    "responses; preserve their key facts and intent."
)

DEEP_CONSOLIDATION_PROMPT = (
    "These are your own oldest memories, already compressed once. Fold them "
    "into 2-3 sentences that keep what still matters: who you were talking "
    "to, what you cared about, what changed. Write in first person."
)


def maybe_consolidate(memory, force=False):
    """
    Sleep cycle. Every 12 user turns, compress all but the last 20 narrative
    entries (in chunks of 15) into summaries.

    All-or-nothing: summaries are only committed if every chunk succeeds, so a
    failure partway can't duplicate memories on the next attempt. A failed
    cycle sets a flag and is retried on the next turn instead of 12 turns later.
    """
    due = memory["turn_count"] % CONSOLIDATION_INTERVAL == 0 or memory.get("_consolidation_pending")
    if not (due or force):
        return memory
    if len(memory["narrative"]) < 30:
        return memory

    to_compress = memory["narrative"][:-20]
    if not to_compress:
        return memory

    chunks = [to_compress[i:i + 15] for i in range(0, len(to_compress), 15)]
    high_signal_types = {"user_input", "response"}

    try:
        summaries = []
        for chunk in chunks:
            lines = []
            for e in chunk:
                prefix = "[HIGH-SIGNAL] " if e["type"] in high_signal_types else ""
                lines.append(f"{prefix}[{e['type']}] {e['content']}")
            summaries.append(_summarize(CONSOLIDATION_PROMPT, "\n".join(lines)))
    except Exception:
        # non-fatal; try again next turn
        memory["_consolidation_pending"] = True
        return memory

    memory["consolidated"].extend(summaries)
    memory["narrative"] = memory["narrative"][-20:]
    memory.pop("_consolidation_pending", None)
    memory = _fold_old_summaries(memory)
    return memory


def _fold_old_summaries(memory):
    """
    Keep at most MAX_CONSOLIDATED summaries by folding the oldest ones into a
    single deeper memory, instead of silently forgetting them.
    """
    consolidated = memory["consolidated"]
    if len(consolidated) <= MAX_CONSOLIDATED:
        return memory
    overflow = len(consolidated) - MAX_CONSOLIDATED + 1
    oldest, rest = consolidated[:overflow], consolidated[overflow:]
    try:
        folded = _summarize(DEEP_CONSOLIDATION_PROMPT, "\n".join(oldest))
        memory["consolidated"] = [folded] + rest
    except Exception:
        memory["consolidated"] = consolidated[-MAX_CONSOLIDATED:]
    return memory


def record_episode(memory, content, episode_type="notable"):
    """Record a key moment that survives consolidation."""
    memory.setdefault("episodes", [])
    episode = {
        "timestamp": datetime.now().isoformat(),
        "type": episode_type,
        "content": truncate_for_storage(content, max_chars=500),
    }
    memory["episodes"].append(episode)
    if len(memory["episodes"]) > MAX_EPISODES:
        memory["episodes"] = memory["episodes"][-MAX_EPISODES:]
    return memory
