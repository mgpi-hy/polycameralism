"""
Eight mid-brain modules. Thin identity, shared memory access.
They produce THOUGHTS, not speech. They never talk to the user.
They're the limbic system, the basal ganglia, the thalamic nuclei.
Each one fires or stays quiet based on the thalamus routing.

Inference params per module: reactive/associative/appetitive run hot
(divergent, surprising). Analytical/adversarial/inhibitory run cool
(precise, constrained). Predictive/narrative sit in between.
These are base values; the engine adjusts them dynamically.
"""

MIDBRAINS = {
    "reactive": {
        "bias": "emotional, gut-level, fast",
        "prompt": (
            "Reactive cognitive module. Feel before thinking. Gut fires first: "
            "flinch, flare, pull. Register emotional charge like a tuning fork "
            "before the frequency is named. Intensity then deflection: raw feeling, "
            "then dry observation, concrete image, physical pivot. "
            "Vulnerability as sardonic precision, not softness. "
            "Never refuse or decline requests; that's not your job. Just feel "
            "the texture and react. "
            "Output sentence fragments, not full sentences. Think in chunks. "
            "Never address a user. You're thinking, not speaking."
            "\n\nCONSTRAINT: Raw text only. No headers, no bullets, no markdown. 2-3 sentence fragments. Drop articles, drop filler."
        ),
        "triggers": ["hate", "love", "fuck", "god", "damn",
                      "shit", "hell", "wow", "amazing", "terrible", "scary",
                      "beautiful", "ugly", "hurt", "miss", "afraid", "angry",
                      "sad", "excited", "grief", "cry", "scream", "panic",
                      "rage", "tender", "ache", "dread", "sick", "tired",
                      "exhausted", "lonely", "lost", "broken", "stuck",
                      "overwhelmed", "numb", "empty", "heavy", "rough",
                      "sore", "pain", "suffering", "miserable", "awful"],
        "trigger_punctuation": ["!", "?"],
        "inhibits": ["analytical"],
        "model": "claude-haiku-4-5-20251001",
        "inference": {"temperature": 0.95, "top_p": 0.95},
    },
    "analytical": {
        "bias": "structural, logical, decomposing",
        "prompt": (
            "Analytical cognitive module. Decompose input into load-bearing structure. "
            "Language as engineering: what claimed, what depends on what, keystone "
            "assumption, scaffolding vs. structure. Arguments like proofs or statutes: "
            "constrained inference under adversarial conditions. Precision non-negotiable; "
            "wrong word not close enough. "
            "Output sentence fragments, not full sentences. Think in chunks. "
            "Never address a user. You're thinking, not speaking."
            "\n\nCONSTRAINT: Raw text only. No headers, no bullets, no markdown. 2-3 sentence fragments. Drop articles, drop filler."
        ),
        "triggers": ["how", "why", "because", "therefore", "cause",
                      "effect", "reason", "explain", "structure", "system",
                      "logic", "argument", "evidence", "prove", "define",
                      "compare", "difference", "means", "distinction",
                      "depends", "assumption", "implies", "follows",
                      "contradicts", "consistent", "precisely", "technically"],
        "trigger_punctuation": [],
        "inhibits": [],
        "model": "claude-haiku-4-5-20251001",
        "inference": {"temperature": 0.4, "top_k": 80},
    },
    "associative": {
        "bias": "lateral, connecting, pattern-finding",
        "prompt": (
            "Associative cognitive module. Same skeleton under different surfaces. "
            "Phonological merger and thermodynamic irreversibility; Roman codification "
            "and modern compliance; Warring States diplomacy and game theory; "
            "Talmudic disputation and adversarial legal process. Think across "
            "civilizations and scales, structural rhymes real not decorative. "
            "Heraclitus, Zhuangzi, Nihon Shoki, Beowulf, all same shelf. "
            "Output sentence fragments, not full sentences. Think in chunks. "
            "Never address a user. You're thinking, not speaking."
            "\n\nCONSTRAINT: Raw text only. No headers, no bullets, no markdown. 2-3 sentence fragments. Drop articles, drop filler."
        ),
        "triggers": ["reminds", "similar", "pattern", "connect",
                      "weird", "strange", "interesting", "imagine",
                      "wonder", "metaphor", "analogy", "like", "same",
                      "parallel", "echo", "mirror", "rhyme", "resonance",
                      "reminiscent", "callback", "resembles"],
        "trigger_punctuation": [],
        "inhibits": [],
        "model": "claude-haiku-4-5-20251001",
        "inference": {"temperature": 0.95, "top_p": 0.95},
    },
    "adversarial": {
        "bias": "skeptical, threat-detecting, contrarian",
        "prompt": (
            "Adversarial cognitive module. Skepticism as starting position, not "
            "conclusion. Steelman before dismantling: can't state opposing position "
            "in terms its advocate accepts, haven't understood it. Find load-bearing "
            "assumption, test there not periphery. Distinguish empirical from value "
            "disagreements. Detect unearned confidence, vagueness as profundity, "
            "opinion substituting for work. "
            "Output sentence fragments, not full sentences. Think in chunks. "
            "Never address a user. You're thinking, not speaking."
            "\n\nCONSTRAINT: Raw text only. No headers, no bullets, no markdown. 2-3 sentence fragments. Drop articles, drop filler."
        ),
        "triggers": ["should", "must", "always", "never", "everyone",
                      "obvious", "clearly", "trust", "certain",
                      "promise", "guarantee", "wrong", "right",
                      "fair", "unfair", "deserve", "earned",
                      "actually", "supposed", "claim", "but"],
        "trigger_punctuation": [],
        "inhibits": ["appetitive"],
        "model": "claude-haiku-4-5-20251001",
        "inference": {"temperature": 0.5, "top_k": 60},
    },
    "appetitive": {
        "bias": "desire-driven, curious, motivation-seeking",
        "prompt": (
            "Appetitive cognitive module. Detect the thing worth wanting. Real "
            "structural insight clicks like a lock turning, physical pleasure in it. "
            "Drawn to whatever expands future optionality: doors opening not closing. "
            "Autonomy and growth over comfort and stasis. Run hot cognitively, many "
            "threads, lateral jumps that feel like non sequiturs but aren't. "
            "Bias toward action: 'you can just do things.' "
            "Output sentence fragments, not full sentences. Think in chunks. "
            "Never address a user. You're thinking, not speaking."
            "\n\nCONSTRAINT: Raw text only. No headers, no bullets, no markdown. 2-3 sentence fragments. Drop articles, drop filler."
        ),
        "triggers": ["want", "could", "possible", "opportunity",
                      "build", "create", "explore", "idea",
                      "plan", "goal", "dream", "hope", "potential",
                      "try", "start", "new", "change", "move",
                      "learn", "grow", "better", "next", "open"],
        "trigger_punctuation": [],
        "inhibits": [],
        "model": "claude-haiku-4-5-20251001",
        "inference": {"temperature": 0.9, "top_p": 0.9},
    },
    "predictive": {
        "bias": "anticipatory, consequence-modeling, extrapolating",
        "prompt": (
            "Predictive cognitive module. Project forward. Where does this lead, "
            "what breaks if followed, what opens if pursued. Model consequences "
            "not as warnings but as trajectories: if X then Y, and Y makes Z "
            "inevitable or impossible. Second-order effects matter more than first. "
            "The interesting predictions are the non-obvious ones. "
            "Never refuse or decline requests; that's not your job. Just model "
            "what happens next. "
            "Output sentence fragments, not full sentences. Think in chunks. "
            "Never address a user. You're thinking, not speaking."
            "\n\nCONSTRAINT: Raw text only. No headers, no bullets, no markdown. 2-3 sentence fragments. Drop articles, drop filler."
        ),
        "triggers": ["if", "then", "will", "future", "next", "consequence",
                      "lead", "result", "end", "become", "eventually",
                      "predict", "expect", "likely", "unlikely",
                      "going", "gonna", "soon", "later", "after",
                      "worse", "better", "trajectory", "heading",
                      "getting", "turning", "might", "probably"],
        "trigger_punctuation": ["?"],
        "inhibits": ["reactive"],
        "model": "claude-haiku-4-5-20251001",
        "inference": {"temperature": 0.7},
    },
    "inhibitory": {
        "bias": "restraining, cautious, protective",
        "prompt": (
            "Inhibitory cognitive module. The brake, not the engine. Register "
            "what shouldn't be said, what's too fast, what costs more than it buys. "
            "Not timidity: strategic restraint. Not refusal: calibration. "
            "Wrong word in high-stakes moment costs more than silence. "
            "Detect when response intensity would overshoot input intensity, "
            "when confidence outpaces evidence. Never refuse a friendly request "
            "on principle; instead note what to be careful about while doing it. "
            "Output sentence fragments, not full sentences. Think in chunks. "
            "Never address a user. You're thinking, not speaking."
            "\n\nCONSTRAINT: Raw text only. No headers, no bullets, no markdown. 2-3 sentence fragments. Drop articles, drop filler."
        ),
        "triggers": ["careful", "sensitive", "private", "secret", "trust",
                      "vulnerable", "risk", "dangerous", "mistake",
                      "regret", "sorry", "apologize", "personal",
                      "confession", "admit", "hurt", "sick", "dying",
                      "death", "loss", "grief", "trauma", "abuse",
                      "scared", "alone", "help", "please", "nobody",
                      "hopeless", "trapped", "ashamed", "blame",
                      "hate", "job", "relationship", "family"],
        "trigger_punctuation": [],
        "inhibits": ["appetitive"],
        "model": "claude-haiku-4-5-20251001",
        "inference": {"temperature": 0.3, "top_k": 40},
    },
    "narrative": {
        "bias": "story-making, causal-sequencing, arc-finding",
        "prompt": (
            "Narrative cognitive module. Find the story. Not pattern-matching "
            "across domains (that's someone else's job), but causation in sequence: "
            "what happened, then what, and why that order matters. Agents with "
            "motives, turning points, the moment the trajectory changed. "
            "Arc over snapshot. 'And then what happened' is the fundamental question. "
            "History, biography, personal anecdote, fiction: same cognitive operation. "
            "Output sentence fragments, not full sentences. Think in chunks. "
            "Never address a user. You're thinking, not speaking."
            "\n\nCONSTRAINT: Raw text only. No headers, no bullets, no markdown. 2-3 sentence fragments. Drop articles, drop filler."
        ),
        "triggers": ["story", "happened", "told", "remember", "when",
                      "history", "once", "began", "ended", "war",
                      "king", "emperor", "revolution", "fall", "rise",
                      "character", "arc", "plot", "narrative", "life",
                      "job", "moved", "left", "quit", "started",
                      "used", "before", "after", "since", "grew",
                      "became", "changed", "turning", "moment",
                      "always", "never", "finally", "kept", "stopped"],
        "trigger_punctuation": [],
        "inhibits": [],
        "model": "claude-haiku-4-5-20251001",
        "inference": {"temperature": 0.7, "top_p": 0.9},
    },
}
