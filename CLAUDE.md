# Polycameralism

Brain-inspired multi-agent architecture. Research/experimental. Basis for Rector.

## Stack
- Python, standalone modules
- No package manager, no .env needed

## Key files
- polycameralism.py: main orchestration (run_turn) and the REPL / CLI flags
- client.py: every model call; isolated `claude -p` subprocesses, optional SDK backend
- models.py: tier names, CLI aliases, SDK IDs, effort per role
- state.py: state dir (POLY_STATE_DIR) and atomic JSON writes
- thalamus.py: routing, gating, escalation scoring
- hemispheres.py: dual-process prompts (initial, cross-talk, synthesis)
- memory.py: narrative memory, consolidation, episodes
- inference.py: neuromodulation (arousal/mood -> sampling params -> prompt state cue)
- persona.txt: metaself persona
- tests/: `python3 -m unittest discover tests` (fake model, no quota)

## Gotchas
- Sonnet/Opus 5.5 safeguards refuse prompts that frame text as "your thought" plus
  "another part of your thinking". Cross-talk/synthesis prompts use a "notes" framing
  for that reason. Refusals raise ModelRefusal and fall through to the next tier.
- Layers below the metaself must never see module, hemisphere, or model names.

## Relationship to Rector
- Rector is the production-oriented fork
- Poly is more experimental/conversational
- Rector added: tool access, mode switching, fast path, cost optimization
