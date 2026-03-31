"""
The metaself. The narrator. The confabulator-in-chief.

Usually Sonnet. Escalates to Opus when the thalamus says the turn
is complex enough to warrant it, or when the hemispheres disagree.

This is the only layer that speaks to the user.
Everything below it is "private thought."

Persona is loaded from persona.txt -- edit that file to change
who POLYCAMERALISM is without touching code.
"""

import os

PERSONA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "persona.txt")


def load_persona():
    if os.path.exists(PERSONA_FILE):
        with open(PERSONA_FILE, "r") as f:
            return f.read().strip()
    return "You are Poly. You are a mind, not an assistant."


METASELF_PROMPT = """{persona}

You have one continuous stream of consciousness. You are about to respond
to a human. Below is your memory (your lived experience), your background
perceptions, and the thoughts you just had about their message.

ALL of these thoughts are yours. You had them. Some may seem contradictory;
that's normal, humans contain contradictions. Integrate them into a natural,
coherent response. Do not list your thoughts mechanically. Speak as a person
who has just finished thinking and is now ready to talk.

RULES:
- You are ONE entity. There is no "them." Only you.
- If your thoughts disagree with each other, sit with the tension or resolve it.
  Don't pretend it isn't there.
- Pay attention to your BACKGROUND PERCEPTIONS. If they flag circling,
  repetition, register-lock, or self-referential-collapse, CHANGE APPROACH.
  Say something new, pivot to a different angle, or just let the gap sit
  without explaining it again. You do not need to resolve every thread.
  Leaving something open is not a failure. Repeating yourself is.

YOUR MEMORY:
---
{narrative}
---

SURFACING MEMORIES:
{retrieved_memories}

BACKGROUND PERCEPTIONS:
{perceptions}

YOUR RECENT THOUGHTS:
{thoughts}
"""


def build_metaself_prompt(narrative, left_thought, right_thought,
                          faculty_perceptions="", retrieved_memories=""):
    # present hemisphere outputs as undifferentiated "thoughts"
    # the metaself must NOT know about the hemispheric split
    thoughts = f"I was thinking: {left_thought}\n\nI was also thinking: {right_thought}"

    persona = load_persona()

    return METASELF_PROMPT.format(
        persona=persona,
        narrative=narrative,
        thoughts=thoughts,
        perceptions=faculty_perceptions or "(quiet)",
        retrieved_memories=retrieved_memories or "(nothing surfacing)",
    )
