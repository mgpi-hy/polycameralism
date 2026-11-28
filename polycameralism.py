"""
POLYCAMERALISM engine. Wires the full architecture:

  FREE LAYERS (no model calls):
    RAS          - arousal/alertness regulation
    Basal ganglia - habit formation
    Hippocampus  - memory retrieval
    Thalamus     - routing, gating, escalation

  HAIKU LAYERS (cheap, always-on):
    Amygdala + feature tagger - emotional scoring, topic tags (run in parallel)
    7 faculties    - linguistic, pattern, social, aesthetic, temporal, salience, proprioceptive
    8 mid-brains   - reactive, analytical, associative, adversarial, appetitive, predictive, inhibitory, narrative

  SONNET LAYERS (moderate):
    2 hemispheres  - left (logical), right (intuitive), three passes:
                     initial thought, cross-talk, synthesis
    1 metaself     - narrator/integrator (default)

  OPUS (expensive, on-demand):
    1 metaself     - escalated when hemispheres disagree or complexity is high

Faculties start the moment the user's message arrives, in parallel with the
thalamus's own classifier calls, since neither depends on the other.
"""

import argparse
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor

from client import call_model, get_usage_stats, backend_description, ModelCallError, ModelRefusal
from inference import resolve_inference, resolve_faculty_inference, describe_sampling
from faculties import FACULTIES
from midbrains import MIDBRAINS
from models import HAIKU, SONNET, OPUS, EFFORT
from thalamus import route, escalation_score, ESCALATION_THRESHOLD, determine_gating
from hemispheres import (
    gate_outputs,
    build_left_prompt,
    build_right_prompt,
    build_left_crosstalk,
    build_right_crosstalk,
    build_left_synthesis,
    build_right_synthesis,
)
from metaself import build_metaself_prompt
from amygdala import process_midbrain_feedback
from memory import (
    MEMORY_FILE,
    load_memory,
    save_memory,
    append_entry,
    get_narrative_text,
    maybe_consolidate,
    recent_entries,
    recent_exchanges_text,
)
from basal_ganglia import HABITS_FILE
from state import remove

CIRCLING_TAGS = ("circling", "repeating", "repetition", "register-locked", "looping")


class Tracer:
    """Debug output. Silent unless enabled."""

    def __init__(self, enabled=False, stream=None):
        self.enabled = enabled
        self.stream = stream or sys.stdout

    def __call__(self, label, text=""):
        if self.enabled:
            print(f"  [{label}] {text}", file=self.stream, flush=True)


# ---------------------------------------------------------------- faculties

def faculty_input(name, faculty, user_input, memory):
    """What one faculty gets to look at, per its declared context."""
    context = faculty.get("context", "input")
    if context == "self":
        replies = recent_entries(memory, "response", 3)
        if not replies:
            return None  # nothing to monitor yet
        body = "\n---\n".join(r["content"] for r in replies)
        return f"TAGS ONLY. The mind's last replies, oldest first:\n{body}"
    if context == "conversation":
        history = recent_exchanges_text(memory, n=2)
        if history:
            return f"TAGS ONLY.\nEarlier:\n{history}\n\nNew message:\n{user_input}"
    return f"TAGS ONLY:\n{user_input}"


def submit_faculties(pool, user_input, memory, state):
    """Kick off every faculty. Returns {name: future or literal string}."""
    pending = {}
    for name, faculty in FACULTIES.items():
        text = faculty_input(name, faculty, user_input, memory)
        if text is None:
            pending[name] = "no-output-yet"
            continue
        base = faculty.get("inference", {})
        params = resolve_faculty_inference(base, state)
        pending[name] = pool.submit(
            call_model, faculty["model"], faculty["prompt"], text, 20,
            effort=EFFORT["faculty"], state_cue=describe_sampling(params, base),
            **params,
        )
    return pending


def collect_faculties(pending, trace):
    """Resolve faculty futures in definition order. A failed faculty goes quiet."""
    perceptions = []
    for name in FACULTIES:
        item = pending[name]
        if isinstance(item, str):
            result = item
        else:
            try:
                result = item.result()
            except Exception as e:
                trace("FACULTY ERROR", f"{name}: {e}")
                result = "(no signal)"
        perceptions.append(f"[{name}] {result}")
        trace(name.upper(), result)
    return perceptions


def detect_circling(perceptions):
    for p in perceptions:
        if p.startswith("[proprioceptive]"):
            text = p.lower()
            return any(tag in text for tag in CIRCLING_TAGS)
    return False


# ---------------------------------------------------------------- midbrains

def fire_midbrains(active_modules, user_input, emotional_context, perceptions_text,
                   narrative_snippet, cognitive_state, trace):
    results = {}

    def _fire(name):
        module = MIDBRAINS[name]
        prompt = (
            f"{module['prompt']}\n\n{emotional_context}\n\n"
            f"Background perceptions:\n{perceptions_text}\n\n"
            f"Recent context:\n{narrative_snippet}"
        )
        base = module.get("inference", {})
        params = resolve_inference(base, cognitive_state)
        trace(f"{name.upper()} params", params)
        return call_model(module["model"], prompt, user_input, max_tokens=200,
                          effort=EFFORT["midbrain"],
                          state_cue=describe_sampling(params, base), **params)

    with ThreadPoolExecutor(max_workers=max(1, len(active_modules))) as pool:
        futures = {name: pool.submit(_fire, name) for name in active_modules}
        for name in active_modules:
            try:
                results[name] = futures[name].result()
                trace(name.upper(), results[name])
            except Exception as e:
                trace("MIDBRAIN ERROR", f"{name}: {e}")
    return results


# -------------------------------------------------------------- fallbacks

def call_with_fallback(tiers, system, user_input, max_tokens, effort, trace, label):
    """
    Try each tier in order, moving on only when a model's safeguards decline
    (ModelRefusal). Other failures propagate as usual. Returns (text, tier).
    """
    last = None
    for tier in tiers:
        try:
            return call_model(tier, system, user_input, max_tokens, effort=effort), tier
        except ModelRefusal as e:
            trace(f"{label} REFUSAL", f"{e}; trying next tier")
            last = e
    raise last


# -------------------------------------------------------------- hemispheres

HEMISPHERE_TIERS = (SONNET, HAIKU)


def _hemisphere_call(system, user_input, trace, label):
    text, _ = call_with_fallback(HEMISPHERE_TIERS, system, user_input, 300,
                                 EFFORT["hemisphere"], trace, label)
    return text


def _paired_call(left_system, right_system, user_input, fallback, trace, label):
    """
    Run both hemispheres in parallel. If one fails, it keeps its previous
    thought (or borrows the other side's, on the first pass). Fails only if
    both sides fail with nothing to fall back on.
    """
    with ThreadPoolExecutor(max_workers=2) as pool:
        lf = pool.submit(_hemisphere_call, left_system, user_input, trace, f"{label} left")
        rf = pool.submit(_hemisphere_call, right_system, user_input, trace, f"{label} right")
        out = []
        for side, future, prior in (("left", lf, fallback[0]), ("right", rf, fallback[1])):
            try:
                out.append(future.result())
            except Exception as e:
                trace(f"{label} ERROR", f"{side}: {e}")
                out.append(prior)
    left, right = out
    if left is None and right is None:
        raise ModelCallError(f"both hemispheres failed ({label})")
    return left if left is not None else right, right if right is not None else left


def run_hemispheres(user_input, narrative, left_input, right_input,
                    emotional_context, retrieved_memories, trace):
    left, right = _paired_call(
        build_left_prompt(narrative, left_input, emotional_context, retrieved_memories),
        build_right_prompt(narrative, right_input, emotional_context, retrieved_memories),
        user_input, (None, None), trace, "INITIAL",
    )
    trace("LEFT", left)
    trace("RIGHT", right)

    left, right = _paired_call(
        build_left_crosstalk(left, right, user_input),
        build_right_crosstalk(right, left, user_input),
        user_input, (left, right), trace, "CROSSTALK",
    )
    trace("LEFT+", left)
    trace("RIGHT+", right)

    left, right = _paired_call(
        build_left_synthesis(left, right, user_input),
        build_right_synthesis(right, left, user_input),
        user_input, (left, right), trace, "SYNTHESIS",
    )
    trace("LEFT*", left)
    trace("RIGHT*", right)
    return left, right


# --------------------------------------------------------------------- turn

def run_turn(user_input, debug=False, psychedelic=False, trace=None):
    trace = trace or Tracer(debug)
    memory = load_memory()
    memory = append_entry(memory, "user_input", user_input)

    # state carried over from last turn, enough for the faculties to start
    early_state = {
        "circling": memory.get("_proprioceptive_circling", False),
        "psychedelic": psychedelic,
    }

    with ThreadPoolExecutor(max_workers=len(FACULTIES)) as faculty_pool:
        # === FACULTIES: start now, in parallel with routing ===
        pending_faculties = submit_faculties(faculty_pool, user_input, memory, early_state)

        # === FREE LAYERS + CLASSIFIERS: thalamus integrates everything ===
        routing = route(user_input, memory)
        memory = routing["memory"]
        active_modules = list(routing["active_modules"])
        arousal = routing["arousal"]
        retrieved_memories = routing["retrieved_memories"]
        emotional_context = routing["emotional_context"]
        input_features = routing["input_features"]

        trace("AMYGDALA", f"valence={routing['valence']}, arousal={arousal}, mood={routing['mood']}")
        trace("FEATURES", input_features)
        if retrieved_memories:
            trace("HIPPOCAMPUS", retrieved_memories)

        faculty_perceptions = collect_faculties(pending_faculties, trace)

    # psychedelic mode: every module fires except the brake. gating dissolves.
    if psychedelic:
        active_modules = [m for m in MIDBRAINS if m != "inhibitory"]
        arousal = max(arousal, 0.8)

    perceptions_text = "\n".join(faculty_perceptions)

    # === PROPRIOCEPTIVE FEEDBACK: detect circling, shake up routing ===
    circling = detect_circling(faculty_perceptions)
    memory["_proprioceptive_circling"] = circling
    if circling and not psychedelic:
        recent = memory.get("_recent_activations", [])
        if len(recent) >= 2:
            # recent[-1] is this turn's selection; recent[-2] is last turn's
            last_turn = set(recent[-2])
            fresh = [m for m in MIDBRAINS if m not in last_turn and m not in active_modules]
            active_modules.extend(fresh[:2])
            recent[-1] = list(active_modules)
        trace("PROPRIO", f"circling detected, pulling in quieter modules: {active_modules}")

    trace("THALAMUS", f"activated: {active_modules}")

    cognitive_state = {
        "arousal": arousal,
        "mood": routing["mood"],
        "circling": circling,
        "turn_count": memory.get("turn_count", 0),
        "psychedelic": psychedelic,
    }

    # === MID-BRAINS ===
    midbrain_results = fire_midbrains(
        active_modules, user_input, emotional_context, perceptions_text,
        get_narrative_text(memory, max_entries=5), cognitive_state, trace,
    )

    # === MIDBRAIN FEEDBACK: emotional intensity feeds back into amygdala ===
    memory = process_midbrain_feedback(memory, midbrain_results)

    # === DYNAMIC HEMISPHERIC GATING ===
    if psychedelic:
        all_mods = set(MIDBRAINS)
        left_modules, right_modules = all_mods, all_mods
    else:
        left_modules, right_modules = determine_gating(input_features)
    left_input, right_input = gate_outputs(midbrain_results, left_modules, right_modules)
    trace("GATING", f"left={sorted(left_modules)}, right={sorted(right_modules)}")

    # === HEMISPHERES: initial, cross-talk, synthesis ===
    narrative = get_narrative_text(memory, max_entries=15)
    left_thought, right_thought = run_hemispheres(
        user_input, narrative, left_input, right_input,
        emotional_context, retrieved_memories, trace,
    )
    memory = append_entry(memory, "left_thought", left_thought,
                          metadata={"hemisphere": "left", "pass": "synthesis"})
    memory = append_entry(memory, "right_thought", right_thought,
                          metadata={"hemisphere": "right", "pass": "synthesis"})

    # === ESCALATION CHECK (includes hemispheric tension) ===
    score = escalation_score(
        user_input, narrative, list(midbrain_results.values()), arousal,
        left_thought=left_thought, right_thought=right_thought,
    )
    use_opus = score >= ESCALATION_THRESHOLD
    trace("METASELF", f"escalation={score} -> {'OPUS' if use_opus else 'SONNET'}")

    # === METASELF ===
    meta_system = build_metaself_prompt(
        narrative, left_thought, right_thought,
        faculty_perceptions=perceptions_text,
        retrieved_memories=retrieved_memories,
    )
    # the chosen voice first; if it's unavailable or declines, the other
    # big model, then Haiku. Poly always says something.
    tiers = (OPUS, SONNET, HAIKU) if use_opus else (SONNET, OPUS, HAIKU)
    raw_response, meta_model = None, None
    for tier in tiers:
        effort = EFFORT["metaself_escalated"] if tier == OPUS else EFFORT["metaself"]
        try:
            raw_response = call_model(tier, meta_system, user_input,
                                      max_tokens=4096, effort=effort)
            meta_model = tier
            break
        except ModelCallError as e:
            trace("METASELF ERROR", f"{e}; trying next tier")
            last_error = e
    if raw_response is None:
        raise last_error
    use_opus = meta_model == OPUS

    clean_response = raw_response.strip()
    memory = append_entry(memory, "response", clean_response,
                          metadata={"model": meta_model})

    # === SLEEP ===
    memory = maybe_consolidate(memory)

    save_memory(memory)

    return {
        "response": clean_response,
        "model": meta_model,
        "modules": active_modules,
        "mood": routing["mood"],
        "arousal": arousal,
        "escalated": use_opus,
        "escalation_score": score,
        "circling": circling,
    }


# ---------------------------------------------------------------------- CLI

def wipe_state():
    remove(MEMORY_FILE)
    remove(HABITS_FILE)


def print_scan():
    memory = load_memory()
    stats = get_usage_stats()
    print(f"\n  State dir: {os.path.dirname(os.fspath(MEMORY_FILE))}")
    print(f"  Turn count: {memory['turn_count']}")
    print(f"  Narrative entries: {len(memory['narrative'])}")
    print(f"  Consolidated memories: {len(memory.get('consolidated', []))}")
    print(f"  Episodes: {len(memory.get('episodes', []))}")
    trace = memory.get("mood_trace", [])
    if trace:
        recent_moods = [e["label"] for e in trace[-5:]]
        print(f"  Recent moods: {' -> '.join(recent_moods)}")
    print(f"  Arousal (carried): {memory.get('_arousal', 0.3):.2f}")
    print(f"  Circling last turn: {memory.get('_proprioceptive_circling', False)}")
    recent = memory.get("_recent_activations", [])
    if recent:
        print(f"  Last activation: {', '.join(recent[-1])}")
    print(f"  Faculties: {', '.join(FACULTIES)}")
    print(f"  Mid-brains: {', '.join(MIDBRAINS)}")
    tiers = ", ".join(f"{k} {v}" for k, v in sorted(stats["by_tier"].items())) or "none"
    print(f"  Model calls this session: {stats['calls']} ({tiers}; "
          f"{stats['failures']} failed)")
    if stats["cost_usd"]:
        print(f"  Equivalent API cost this session: ${stats['cost_usd']:.4f}")


def banner():
    print("=" * 60)
    print("  POLYCAMERALISM")
    print("  Many processes pretending to be one mind.")
    print()
    print(f"  Backend: {backend_description()}")
    print()
    print("  Architecture:")
    print("    free layers | faculties | mid-brains")
    print("    hemispheres (+ cross-talk) | metaself (Sonnet/Opus)")
    print()
    print("  Commands:")
    print("    debug  - toggle debug mode (see all layers fire)")
    print("    trip   - toggle psychedelic mode (dissolve all filters)")
    print("    scan   - show architecture state")
    print("    sleep  - force a memory consolidation cycle")
    print("    wipe   - reset all memory")
    print("    quit   - exit")
    print("=" * 60)
    print()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Many processes pretending to be one mind.")
    parser.add_argument("--debug", action="store_true", help="show every layer firing")
    parser.add_argument("--trip", action="store_true", help="start in psychedelic mode")
    parser.add_argument("--keep", action="store_true", help="keep existing memory without asking")
    parser.add_argument("--wipe", action="store_true", help="wipe memory and habits before starting")
    parser.add_argument("--once", metavar="MESSAGE",
                        help="send one message, print the reply, exit (use - to read stdin)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    debug, psychedelic = args.debug, args.trip

    if args.wipe:
        wipe_state()

    if args.once is not None:
        message = sys.stdin.read() if args.once == "-" else args.once
        try:
            result = run_turn(message.strip(), debug=debug, psychedelic=psychedelic,
                              trace=Tracer(debug, sys.stderr))
        except Exception as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(result["response"])
        return 0

    banner()

    if os.path.exists(MEMORY_FILE) and not (args.keep or args.wipe):
        try:
            choice = input("  Found existing memory. [k]eep or [w]ipe? ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if choice == "w":
            wipe_state()
            print("  Memory wiped. Born again.\n")
        else:
            print("  Continuing with existing memory.\n")

    while True:
        try:
            user_input = input("\nyou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nPOLYCAMERALISM fragments.")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd == "quit":
            print("\nPOLYCAMERALISM fragments.")
            break
        if cmd == "debug":
            debug = not debug
            print(f"  [debug mode: {'ON' if debug else 'OFF'}]")
            continue
        if cmd == "trip":
            psychedelic = not psychedelic
            if psychedelic:
                print("  [psychedelic mode: ON]")
                print("  all modules firing. gating dissolved. filters off.")
                print("  inhibition suppressed. pattern recognition flooding.")
                print("  type 'trip' again to come down.")
            else:
                print("  [psychedelic mode: OFF]")
                print("  filters restored. gating re-engaged.")
            continue
        if cmd == "wipe":
            wipe_state()
            print("  Memory and habits wiped.")
            continue
        if cmd == "scan":
            print_scan()
            continue
        if cmd == "sleep":
            memory = load_memory()
            before = len(memory["consolidated"])
            memory = maybe_consolidate(memory, force=True)
            save_memory(memory)
            print(f"  Slept. Consolidated memories: {before} -> {len(memory['consolidated'])}"
                  + ("" if before != len(memory["consolidated"]) else " (nothing to consolidate yet: needs 30+ narrative entries)"))
            continue

        try:
            result = run_turn(user_input, debug=debug, psychedelic=psychedelic)
            tag = "+" if result["escalated"] else ""
            print(f"\nPOLY{tag}: {result['response']}")
        except Exception as e:
            print(f"\n  [error: {e}]")
            if debug:
                traceback.print_exc()

    return 0


if __name__ == "__main__":
    sys.exit(main())
