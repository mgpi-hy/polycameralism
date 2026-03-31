"""
Shared narrative memory. The connective tissue that makes
many separate processes believe they are one person.

Sleep/consolidation every 12 turns.
"""

import json
import os
from datetime import datetime

from client import call_model

MEMORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "narrative.json")
CONSOLIDATION_INTERVAL = 12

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


def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return {
            "identity": "POLYCAMERALISM",
            "born": datetime.now().isoformat(),
            "narrative": [],
            "consolidated": [],
            "episodes": [],
            "turn_count": 0,
            "mood_trace": [],
        }
    with open(MEMORY_FILE, "r") as f:
        return json.load(f)


def save_memory(memory):
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=2)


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
    # auto-record episodes for opus usage and specialist invocations
    if meta.get("model", "").startswith("claude-opus") or meta.get("model", "").startswith("opus"):
        record_episode(memory, content, episode_type="opus_turn")
    return memory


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
        ts = entry["timestamp"]
        label = type_labels.get(entry["type"], "I noted")
        lines.append(f"[{ts}] {label}: {entry['content']}")

    return "\n".join(lines) if lines else "(I just woke up. No memories yet.)"


def maybe_consolidate(memory):
    """Sleep cycle. Every 12 turns, compress old narrative in chunks of 15."""
    if memory["turn_count"] % CONSOLIDATION_INTERVAL != 0:
        return memory
    if len(memory["narrative"]) < 30:
        return memory

    to_compress = memory["narrative"][:-20]
    if not to_compress:
        return memory

    # process in chunks of 15
    chunks = [to_compress[i:i + 15] for i in range(0, len(to_compress), 15)]
    high_signal_types = {"user_input", "response"}

    consolidation_prompt = (
        "You are a memory consolidation process. Compress the following "
        "stream of experiences into 2-3 dense summary sentences that "
        "capture the essential facts, emotional tone, and any important "
        "patterns. Write in first person. These are YOUR memories. "
        "Entries marked [HIGH-SIGNAL] contain user messages or your "
        "responses; preserve their key facts and intent."
    )

    try:
        for chunk in chunks:
            lines = []
            for e in chunk:
                prefix = "[HIGH-SIGNAL] " if e["type"] in high_signal_types else ""
                lines.append(f"{prefix}[{e['type']}] {e['content']}")
            entries_text = "\n".join(lines)

            summary = call_model(
                "claude-haiku-4-5-20251001", consolidation_prompt,
                entries_text, max_tokens=512, temperature=0.3
            )
            memory["consolidated"].append(summary)

        memory["narrative"] = memory["narrative"][-20:]

        if len(memory["consolidated"]) > 8:
            memory["consolidated"] = memory["consolidated"][-8:]
    except Exception as e:
        # consolidation failure is non-fatal; just skip it
        pass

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
    if len(memory["episodes"]) > 20:
        memory["episodes"] = memory["episodes"][-20:]
    return memory
