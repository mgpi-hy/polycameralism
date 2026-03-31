# POLYCAMERALISM Architecture

Many processes pretending to be one mind. Multiple AI model instances at different layers, all believing they are a single unified self with confabulated continuity via shared narrative memory.

## Free Layers (no API calls)

- **Amygdala** — Emotional tagging. Haiku scores each input for valence (-1 to 1) and arousal (0 to 1). Tracks mood over time. Midbrain outputs feed back into it, creating emotional momentum across turns.
- **RAS (Reticular Activating System)** — Arousal regulation. Controls how many midbrains fire per turn. High arousal = more modules, wider activation. Has momentum: decays slowly rather than resetting.
- **Basal Ganglia** — Habit formation. Tracks which midbrains co-activate for which input types. Biases future routing based on learned patterns. Procedural memory: slow, statistical, unconscious.
- **Hippocampus** — Memory retrieval. TF-IDF scoring with recency decay. Surfaces relevant old memories; rare words weighted higher than common ones. Results injected into prompts as "things I remember."
- **Thalamus** — Central router. Integrates amygdala, RAS, basal ganglia, and hippocampus signals. Scores and selects which midbrains fire. Handles habituation (dampens modules that fire repeatedly). Determines dynamic hemispheric gating. Detects hemispheric tension for Opus escalation.

## Faculties (Haiku, always-on, 20 tokens each)

Background perception. Fire every turn. Output comma-separated tags, not sentences.

- **Linguistic** — Register, diction, syntax patterns.
- **Pattern** — Structural parallels, cross-domain rhymes.
- **Social** — Intent reading, relational moves.
- **Aesthetic** — Formal quality: rhythm, compression, density.
- **Temporal** — What shifted, where conversation is heading.
- **Salience** — What's load-bearing vs scaffolding, said vs unsaid.
- **Proprioceptive** — Self-monitoring: output patterns, processing temperature.

## Midbrains (Haiku, selectively activated, 100 tokens each)

Produce sentence-fragment thoughts. Never address the user. Gated by thalamus routing.

- **Reactive** — Gut-level emotional response. Fires first, feels before thinking.
- **Analytical** — Structural decomposition. Load-bearing assumptions, formal logic.
- **Associative** — Lateral connections. Same skeleton across domains and civilizations.
- **Adversarial** — Skeptical pushback. Steelmans before dismantling.
- **Appetitive** — Desire and motivation. What's worth wanting, what expands optionality.
- **Predictive** — Consequence modeling. Where does this lead, what breaks if followed.
- **Inhibitory** — The brake. Strategic restraint, vulnerability detection, overshoot prevention.
- **Narrative** — Story-making. Causation in sequence, arc over snapshot.

## Hemispheres (Sonnet, two passes, 150 + 120 tokens each)

Two Sonnet instances. Each thinks it's the whole self.

- **Left** — Sequential, linguistic, logical, reductive. Receives analytical/adversarial/predictive/inhibitory midbrain outputs.
- **Right** — Holistic, emotional, pattern-level, expansive. Receives reactive/associative/appetitive/narrative midbrain outputs.
- **Cross-talk** — After initial pass, both hemispheres react to each other's initial thoughts simultaneously (no asymmetry). Output in sentence fragments.
- **Dynamic gating** — Thalamus routes midbrain outputs to hemispheres based on input features. Modules can appear in both.

## Metaself (Sonnet or Opus, 2048 tokens)

The only layer that speaks to the user. Receives hemisphere thoughts as undifferentiated "I was thinking..." without knowing the hemispheric split. Integrates contradictions. Speaks as one person.

- **Escalation** — Thalamus scores input complexity, midbrain disagreement, arousal, and hemispheric tension. If score exceeds threshold, Opus handles the turn instead of Sonnet.

## Memory

- **Narrative** — Rolling conversation history. Internal thoughts truncated to 300 chars before storage.
- **Consolidated** — Haiku summarizes old narrative chunks into compressed memories (max 8). Survives consolidation.
- **Episodes** — Key moments (Opus turns, high-tension) preserved separately (max 20).
- **Habits** — Basal ganglia co-activation patterns, persisted to disk.
- **Mood trace** — Last 50 valence/arousal readings.
