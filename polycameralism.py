"""
POLYCAMERALISM engine. Wires the full architecture:

  FREE LAYERS (no API calls):
    Amygdala     - emotional tagging + midbrain feedback
    RAS          - arousal/alertness regulation
    Basal ganglia - habit formation
    Hippocampus  - memory retrieval
    Thalamus     - routing, gating, escalation

  HAIKU LAYERS (cheap, always-on):
    7 faculties    - linguistic, pattern, social, aesthetic, temporal, salience, proprioceptive
    8 mid-brains   - reactive, analytical, associative, adversarial, appetitive, predictive, inhibitory, narrative

  SONNET LAYERS (moderate):
    2 hemispheres  - left (logical), right (intuitive) + cross-talk
    1 metaself     - narrator/integrator (default)

  OPUS (expensive, on-demand):
    1 metaself     - escalated when hemispheres disagree or complexity is high
"""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from client import call_model, _CLI_AVAILABLE, get_usage_stats
from inference import resolve_inference, resolve_faculty_inference
from faculties import FACULTIES
from midbrains import MIDBRAINS
from thalamus import route, should_escalate_to_opus, determine_gating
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
    load_memory,
    save_memory,
    append_entry,
    get_narrative_text,
    maybe_consolidate,
)

SONNET = "claude-sonnet-4-6"
OPUS = "claude-opus-4-6"


def run_turn(user_input, debug=False, psychedelic=False):
    memory = load_memory()
    memory = append_entry(memory, "user_input", user_input)

    # === FREE LAYERS: thalamus integrates amygdala, RAS, basal ganglia, hippocampus ===
    routing = route(user_input, memory)
    memory = routing["memory"]
    active_modules = routing["active_modules"]
    arousal = routing["arousal"]
    retrieved_memories = routing["retrieved_memories"]
    emotional_context = routing["emotional_context"]
    input_features = routing["input_features"]

    # psychedelic mode: all modules fire, gating dissolves
    if psychedelic:
        active_modules = list(MIDBRAINS.keys())
        arousal = max(arousal, 0.8)

    # cognitive state for dynamic inference tuning
    cognitive_state = {
        "arousal": arousal,
        "mood": routing["mood"],
        "circling": memory.get("_proprioceptive_circling", False),
        "turn_count": memory.get("turn_count", 0),
        "psychedelic": psychedelic,
    }

    if debug:
        print(f"\n  [AMYGDALA] valence={routing['valence']}, arousal={arousal}, mood={routing['mood']}")
        print(f"  [THALAMUS] activated: {active_modules}")
        print(f"  [FEATURES] {input_features}")
        if retrieved_memories:
            print(f"  [HIPPOCAMPUS] {retrieved_memories}")

    # === FACULTIES: always-on background perception (parallel) ===
    faculty_perceptions = []
    with ThreadPoolExecutor(max_workers=7) as pool:
        futures = {}
        for name, faculty in FACULTIES.items():
            prompt = faculty["prompt"]
            faculty_input = f"TAGS ONLY:\n{user_input}"
            fparams = resolve_faculty_inference(faculty.get("inference", {}), cognitive_state)
            futures[pool.submit(call_model, faculty["model"], prompt, faculty_input, 20,
                                **fparams)] = name

        for future in as_completed(futures):
            name = futures[future]
            perception = future.result()
            faculty_perceptions.append(f"[{name}] {perception}")
            if debug:
                print(f"  [{name.upper()}] {perception}")

    perceptions_text = "\n".join(faculty_perceptions)

    # === PROPRIOCEPTIVE FEEDBACK: detect circling, adjust routing ===
    proprio_text = ""
    for p in faculty_perceptions:
        if p.startswith("[proprioceptive]"):
            proprio_text = p.lower()
            break
    if any(tag in proprio_text for tag in ("circling", "repeating", "register-locked")):
        memory["_proprioceptive_circling"] = True
        if debug:
            print("  [PROPRIO] circling detected, dampening persistent modules")
        # dampen modules that fired last turn
        recent = memory.get("_recent_activations", [])
        if recent:
            last_active = set(recent[-1])
            all_mods = set(MIDBRAINS.keys())
            inactive = list(all_mods - last_active)
            # force some inactive modules into active set
            for mod in inactive[:2]:
                if mod not in active_modules:
                    active_modules.append(mod)
    else:
        memory["_proprioceptive_circling"] = False

    # refresh cognitive state after proprioceptive check
    cognitive_state["circling"] = memory.get("_proprioceptive_circling", False)

    # === MID-BRAINS: fire selected modules (parallel) ===
    narrative_snippet = get_narrative_text(memory, max_entries=5)
    midbrain_results = {}

    def _fire_midbrain(name):
        module = MIDBRAINS[name]
        prompt = (
            f"{module['prompt']}\n\n{emotional_context}\n\n"
            f"Background perceptions:\n{perceptions_text}\n\n"
            f"Recent context:\n{narrative_snippet}"
        )
        mparams = resolve_inference(module.get("inference", {}), cognitive_state)
        if debug:
            print(f"  [{name.upper()} params] {mparams}")
        return name, call_model(module["model"], prompt, user_input, max_tokens=200,
                                **mparams)

    with ThreadPoolExecutor(max_workers=len(active_modules)) as pool:
        futures = [pool.submit(_fire_midbrain, name) for name in active_modules]
        for future in as_completed(futures):
            name, result = future.result()
            midbrain_results[name] = result
            if debug:
                print(f"  [{name.upper()}] {result}")

    # === MIDBRAIN FEEDBACK: let emotional intensity feed back into amygdala ===
    memory = process_midbrain_feedback(memory, midbrain_results)

    # === DYNAMIC HEMISPHERIC GATING ===
    if psychedelic:
        # gating dissolves: both hemispheres see all midbrain output
        all_mods = set(MIDBRAINS.keys())
        left_modules, right_modules = all_mods, all_mods
    else:
        left_modules, right_modules = determine_gating(input_features)
    left_input, right_input = gate_outputs(midbrain_results, left_modules, right_modules)
    narrative = get_narrative_text(memory, max_entries=15)

    if debug:
        print(f"  [GATING] left={left_modules}, right={right_modules}")

    # === HEMISPHERES: initial pass (parallel) ===
    left_system = build_left_prompt(narrative, left_input, emotional_context, retrieved_memories)
    right_system = build_right_prompt(narrative, right_input, emotional_context, retrieved_memories)

    with ThreadPoolExecutor(max_workers=2) as pool:
        left_future = pool.submit(call_model, SONNET, left_system, user_input, 300)
        right_future = pool.submit(call_model, SONNET, right_system, user_input, 300)
        left_thought = left_future.result()
        right_thought = right_future.result()

    if debug:
        print(f"  [LEFT] {left_thought}")
        print(f"  [RIGHT] {right_thought}")

    # === CROSS-TALK: each hemisphere reacts to the other's initial thought (parallel) ===
    left_cross_system = build_left_crosstalk(left_thought, right_thought, user_input)
    right_cross_system = build_right_crosstalk(right_thought, left_thought, user_input)

    with ThreadPoolExecutor(max_workers=2) as pool:
        left_future = pool.submit(call_model, SONNET, left_cross_system, user_input, 250)
        right_future = pool.submit(call_model, SONNET, right_cross_system, user_input, 250)
        left_thought = left_future.result()
        right_thought = right_future.result()

    if debug:
        print(f"  [LEFT+] {left_thought}")
        print(f"  [RIGHT+] {right_thought}")

    # === SYNTHESIS: third pass, each sees the other's refined thought (parallel) ===
    left_synth_system = build_left_synthesis(left_thought, right_thought, user_input)
    right_synth_system = build_right_synthesis(right_thought, left_thought, user_input)

    with ThreadPoolExecutor(max_workers=2) as pool:
        left_future = pool.submit(call_model, SONNET, left_synth_system, user_input, 200)
        right_future = pool.submit(call_model, SONNET, right_synth_system, user_input, 200)
        left_thought = left_future.result()
        right_thought = right_future.result()

    memory = append_entry(memory, "left_thought", f"(synthesis) {left_thought}",
                          metadata={"hemisphere": "left", "pass": "synthesis"})
    memory = append_entry(memory, "right_thought", f"(synthesis) {right_thought}",
                          metadata={"hemisphere": "right", "pass": "synthesis"})
    if debug:
        print(f"  [LEFT*] {left_thought}")
        print(f"  [RIGHT*] {right_thought}")

    # === ESCALATION CHECK (now includes hemispheric tension) ===
    midbrain_texts = list(midbrain_results.values())
    use_opus = should_escalate_to_opus(
        user_input, narrative, midbrain_texts, arousal,
        left_thought=left_thought, right_thought=right_thought
    )
    meta_model = OPUS if use_opus else SONNET
    if debug:
        print(f"  [METASELF] using {'OPUS (escalated)' if use_opus else 'SONNET'}")

    # === METASELF ===
    meta_system = build_metaself_prompt(
        narrative, left_thought, right_thought,
        faculty_perceptions=perceptions_text,
        retrieved_memories=retrieved_memories,
    )
    raw_response = call_model(meta_model, meta_system, user_input, max_tokens=4096)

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
    }


def main():
    print("=" * 60)
    print("  POLYCAMERALISM")
    print("  Many processes pretending to be one mind.")
    print()
    if _CLI_AVAILABLE:
        print("  Billing: Sonnet/Opus via Max (CLI), Haiku via API (SDK)")
    else:
        print("  Billing: All calls via Anthropic API (SDK)")
        print("  To use Max for Sonnet/Opus: install Claude Code")
    print()
    print("  Architecture:")
    print("    free layers | faculties | mid-brains")
    print("    hemispheres (+ cross-talk) | metaself (Sonnet/Opus)")
    print()
    print("  Commands:")
    print("    debug  - toggle debug mode (see all layers fire)")
    print("    trip   - toggle psychedelic mode (dissolve all filters)")
    print("    scan   - show architecture state")
    print("    wipe   - reset all memory")
    print("    quit   - exit")
    print("=" * 60)
    print()

    debug = False
    psychedelic = False
    mem_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "narrative.json")
    habits_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "habits.json")

    if os.path.exists(mem_file):
        choice = input("  Found existing memory. [k]eep or [w]ipe? ").strip().lower()
        if choice == "w":
            os.remove(mem_file)
            if os.path.exists(habits_file):
                os.remove(habits_file)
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
            if os.path.exists(mem_file):
                os.remove(mem_file)
            if os.path.exists(habits_file):
                os.remove(habits_file)
            print("  Memory and habits wiped.")
            continue
        if cmd == "scan":
            memory = load_memory()
            stats = get_usage_stats()
            print(f"\n  Turn count: {memory['turn_count']}")
            print(f"  Narrative entries: {len(memory['narrative'])}")
            print(f"  Consolidated memories: {len(memory.get('consolidated', []))}")
            print(f"  Episodes: {len(memory.get('episodes', []))}")
            trace = memory.get("mood_trace", [])
            if trace:
                recent_moods = [e["label"] for e in trace[-5:]]
                print(f"  Recent moods: {' -> '.join(recent_moods)}")
            print(f"  Faculties: {', '.join(FACULTIES.keys())}")
            print(f"  Mid-brains: {', '.join(MIDBRAINS.keys())}")
            print(f"  API calls this session: {stats['calls']} ({stats['cli_calls']} CLI / {stats['sdk_calls']} SDK)")
            continue

        try:
            result = run_turn(user_input, debug=debug, psychedelic=psychedelic)
            tag = "+" if result["escalated"] else ""
            print(f"\nPOLY{tag}: {result['response']}")
        except (RuntimeError, Exception) as e:
            print(f"\n  [error: {e}]")
            if debug:
                import traceback
                traceback.print_exc()


if __name__ == "__main__":
    main()
