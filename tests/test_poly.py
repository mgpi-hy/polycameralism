"""
Tests for Poly. No model calls: a fake call_model stands in for every tier.

Run from the repo root:
    python3 -m unittest discover tests
"""

import atexit
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# every test runs against a throwaway state dir
os.environ["POLY_STATE_DIR"] = tempfile.mkdtemp(prefix="poly-test-")
atexit.register(shutil.rmtree, os.environ["POLY_STATE_DIR"], ignore_errors=True)

import amygdala  # noqa: E402
import basal_ganglia  # noqa: E402
import client  # noqa: E402
import hemispheres  # noqa: E402
import hippocampus  # noqa: E402
import inference  # noqa: E402
import memory as memory_mod  # noqa: E402
import metaself  # noqa: E402
import polycameralism  # noqa: E402
import thalamus  # noqa: E402
from faculties import FACULTIES  # noqa: E402
from midbrains import MIDBRAINS  # noqa: E402


class FakeModel:
    """
    Stand-in for client.call_model. Answers by recognising which layer is
    calling from its system prompt, and records every call.
    """

    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on or (lambda model, system, msg: False)
        self._lock = threading.Lock()

    def __call__(self, model, system, user_message, max_tokens=1024, **kw):
        with self._lock:
            self.calls.append({"model": model, "system": system,
                               "message": user_message, **kw})
        if self.fail_on(model, system, user_message):
            raise client.ModelCallError("injected failure")
        if system.startswith("Score the emotional valence"):
            return "0.4,0.6"
        if system.startswith("Classify this input"):
            return "emotion, abstract"
        if system.startswith("OUTPUT ONLY comma-separated tags"):
            return "tag-a, tag-b"
        if "cognitive module" in system:
            return "fragment. another fragment."
        if "memory consolidation" in system or "oldest memories" in system:
            return "I remember talking about things."
        if "You have one continuous stream of consciousness" in system:
            return "Poly speaks."
        return "hemisphere fragment, compressed."

    def systems_containing(self, needle):
        return [c for c in self.calls if needle in c["system"]]


def fresh_state():
    polycameralism.wipe_state()


class InferenceTests(unittest.TestCase):
    def test_clamped_and_rounded(self):
        out = inference.resolve_inference(
            {"temperature": 0.95, "top_p": 0.95},
            {"arousal": 0.9, "mood": "agitated", "circling": True, "turn_count": 0},
        )
        self.assertLessEqual(out["temperature"], 1.0)
        self.assertLessEqual(out["top_p"], 1.0)

    def test_psychedelic_drops_top_k(self):
        out = inference.resolve_inference({"temperature": 0.4, "top_k": 80},
                                          {"psychedelic": True})
        self.assertNotIn("top_k", out)
        self.assertEqual(out["temperature"], 0.8)

    def test_describe_sampling_tracks_shift_not_baseline(self):
        # a naturally hot module at its own baseline gets no cue
        self.assertEqual(inference.describe_sampling({"temperature": 0.7}, {"temperature": 0.7}), "")
        hot = inference.describe_sampling({"temperature": 0.9}, {"temperature": 0.7})
        self.assertIn("hot", hot)
        tight = inference.describe_sampling({"temperature": 0.25}, {"temperature": 0.4})
        self.assertIn("tight", tight)
        trip = inference.describe_sampling({"temperature": 1.0, "top_p": 0.99}, {"temperature": 0.95})
        self.assertIn("unfiltered", trip)


class ClientTests(unittest.TestCase):
    def test_cli_args_are_isolated_and_tool_less(self):
        args = client.build_cli_args("sonnet", "SYS", effort="low")
        self.assertEqual(args[args.index("--tools") + 1], "")
        self.assertEqual(args[args.index("--model") + 1], "sonnet")
        self.assertEqual(args[args.index("--effort") + 1], "low")
        for flag in ("--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands"):
            self.assertIn(flag, args)
        self.assertEqual(args[args.index("--setting-sources") + 1], "project")

    def test_parse_cli_output(self):
        ok = json.dumps({"result": " hi ", "total_cost_usd": 0.01, "is_error": False})
        self.assertEqual(client.parse_cli_output(0, ok, ""), ("hi", 0.01, None))
        err = json.dumps({"result": "quota", "is_error": True})
        self.assertIsNotNone(client.parse_cli_output(0, err, "")[2])
        self.assertIsNotNone(client.parse_cli_output(1, "", "boom")[2])
        self.assertIsNotNone(client.parse_cli_output(0, json.dumps({"result": ""}), "")[2])

    def test_sdk_never_sends_sampling_by_default(self):
        kwargs = client.build_sdk_kwargs("haiku", "s", "m", 20, effort="low",
                                         temperature=0.2, top_p=0.9, top_k=40)
        for key in ("temperature", "top_p", "top_k"):
            self.assertNotIn(key, kwargs)
        self.assertEqual(kwargs["model"], "claude-haiku-5-5")
        self.assertEqual(kwargs["output_config"], {"effort": "low"})

    def test_state_cue_appended_to_system(self):
        seen = {}

        def fake_cli(model, system, msg, effort):
            seen["system"] = system
            return "ok"

        with mock.patch.object(client, "BACKEND", "cli"), \
                mock.patch.object(client, "_CLI_AVAILABLE", True), \
                mock.patch.object(client, "_call_via_cli", fake_cli):
            client.call_model("haiku", "BASE", "hi", state_cue="Current state: x.")
        self.assertEqual(seen["system"], "BASE\n\nCurrent state: x.")

    def test_cli_retries_then_raises(self):
        attempts = []

        def fake_run(*a, **k):
            attempts.append(1)
            return mock.Mock(returncode=1, stdout="", stderr="nope")

        with mock.patch.object(client.subprocess, "run", fake_run), \
                mock.patch.object(client.time, "sleep", lambda s: None):
            with self.assertRaises(client.ModelCallError):
                client._call_via_cli("haiku", "s", "m", None)
        self.assertEqual(len(attempts), client.CLI_RETRIES + 1)


class AmygdalaTests(unittest.TestCase):
    def test_parse_scores_tolerates_chatter(self):
        self.assertEqual(amygdala.parse_scores("Valence: -0.4, Arousal: 0.9"), (-0.4, 0.9))
        self.assertEqual(amygdala.parse_scores("-3, 7"), (-1.0, 1.0))
        with self.assertRaises(ValueError):
            amygdala.parse_scores("calm")

    def test_feedback_decays_when_quiet(self):
        mem = {"_midbrain_feedback_arousal": 0.0}
        mem = amygdala.process_midbrain_feedback(mem, {"reactive": "grief. vertigo."})
        spike = mem["_midbrain_feedback_arousal"]
        self.assertGreater(spike, 0.5)
        mem = amygdala.process_midbrain_feedback(mem, {"analytical": "structure holds."})
        self.assertLess(mem["_midbrain_feedback_arousal"], spike)


class BasalGangliaTests(unittest.TestCase):
    def setUp(self):
        fresh_state()

    def test_bias_is_capped_and_averaged(self):
        habits = basal_ganglia.load_habits()
        features = ["has_question", "topic_emotion", "short_input", "topic_social"]
        for _ in range(50):
            basal_ganglia.record_activation(habits, ["reactive"], features)
        bias = basal_ganglia.get_habit_bias(habits, features)
        # the old summing version gave 0.5 per feature = 2.0 here
        self.assertLessEqual(bias["reactive"], basal_ganglia.MAX_HABIT_BIAS)

    def test_bias_needs_evidence(self):
        habits = basal_ganglia.load_habits()
        basal_ganglia.record_activation(habits, ["reactive"], ["has_question"])
        bias = basal_ganglia.get_habit_bias(habits, ["has_question"])
        self.assertLess(bias["reactive"], 0.1)

    def test_corrupt_habits_file_recovers(self):
        with open(os.fspath(basal_ganglia.HABITS_FILE), "w") as f:
            f.write("{not json")
        self.assertEqual(basal_ganglia.load_habits(), {"co_activations": {}, "input_patterns": {}})


class HippocampusTests(unittest.TestCase):
    def test_recall_labels_do_not_leak_structure(self):
        mem = memory_mod.new_memory()
        mem["narrative"] = [
            {"timestamp": "2026-01-01T00:00:00", "type": "left_thought",
             "content": "zhuangzi butterfly dream recursion", "_meta": {}},
        ] + [{"timestamp": "2026-01-01T00:00:00", "type": "user_input",
              "content": f"filler {i}", "_meta": {}} for i in range(6)]
        hits = hippocampus.retrieve("zhuangzi butterfly", mem, min_score=0.1)
        self.assertTrue(hits)
        text = hippocampus.format_retrievals(hits)
        self.assertNotIn("left_thought", text)
        self.assertIn("[I once thought]", text)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        fresh_state()

    def _filled(self, n):
        mem = memory_mod.new_memory()
        for i in range(n):
            mem = memory_mod.append_entry(mem, "user_input", f"message {i}")
        return mem

    def test_consolidation_is_all_or_nothing(self):
        mem = self._filled(48)
        calls = {"n": 0}

        def flaky(*a, **k):
            calls["n"] += 1
            if calls["n"] == 2:
                raise client.ModelCallError("down")
            return "summary"

        with mock.patch.object(memory_mod, "call_model", flaky):
            mem = memory_mod.maybe_consolidate(mem)
        self.assertEqual(mem["consolidated"], [])
        self.assertEqual(len(mem["narrative"]), 48)
        self.assertTrue(mem["_consolidation_pending"])

        with mock.patch.object(memory_mod, "call_model", lambda *a, **k: "summary"):
            mem = memory_mod.maybe_consolidate(mem)
        self.assertEqual(len(mem["narrative"]), 20)
        self.assertEqual(len(mem["consolidated"]), 2)
        self.assertNotIn("_consolidation_pending", mem)

    def test_old_summaries_fold_instead_of_vanishing(self):
        mem = memory_mod.new_memory()
        mem["consolidated"] = [f"summary {i}" for i in range(11)]
        with mock.patch.object(memory_mod, "call_model", lambda *a, **k: "deep memory"):
            mem = memory_mod._fold_old_summaries(mem)
        self.assertEqual(len(mem["consolidated"]), memory_mod.MAX_CONSOLIDATED)
        self.assertEqual(mem["consolidated"][0], "deep memory")
        self.assertEqual(mem["consolidated"][-1], "summary 10")

    def test_escalated_reply_episode_hides_model_name(self):
        mem = memory_mod.new_memory()
        mem = memory_mod.append_entry(mem, "response", "big answer", metadata={"model": "opus"})
        self.assertEqual(len(mem["episodes"]), 1)
        rendered = memory_mod.get_narrative_text(mem)
        self.assertNotIn("opus", rendered.lower())

    def test_save_load_roundtrip(self):
        mem = self._filled(3)
        memory_mod.save_memory(mem)
        self.assertEqual(memory_mod.load_memory()["turn_count"], 3)


class ThalamusTests(unittest.TestCase):
    def test_gating_defaults_and_long_input(self):
        left, right = thalamus.determine_gating([])
        self.assertIn("analytical", left)
        self.assertIn("reactive", right)
        left, right = thalamus.determine_gating(["long_input"])
        self.assertEqual(left, set(MIDBRAINS))

    def test_tension(self):
        t = thalamus.measure_hemispheric_tension(
            "wrong. problem. risk. danger. doubt.",
            "yes exactly. opportunity. exciting potential.")
        self.assertGreaterEqual(t, 0.9)

    def test_long_narrative_alone_does_not_escalate(self):
        score = thalamus.escalation_score("hi", "x" * 20000, [], 0.3)
        self.assertLess(score, thalamus.ESCALATION_THRESHOLD)


class HemisphereTests(unittest.TestCase):
    def test_gate_outputs_hide_module_names(self):
        left, right = hemispheres.gate_outputs(
            {"reactive": "flinch.", "analytical": "keystone."},
            {"analytical"}, {"reactive"})
        self.assertEqual(left, "keystone.")
        self.assertEqual(right, "flinch.")
        for name in MIDBRAINS:
            self.assertNotIn(name, left + right)


class TurnTests(unittest.TestCase):
    """Full pipeline with the fake model."""

    def setUp(self):
        fresh_state()
        self.fake = FakeModel()
        self.patches = [mock.patch.object(m, "call_model", self.fake)
                        for m in (polycameralism, amygdala, basal_ganglia, memory_mod)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_turn_runs_and_persists(self):
        result = polycameralism.run_turn("why does grief feel like vertigo?")
        self.assertEqual(result["response"], "Poly speaks.")
        mem = memory_mod.load_memory()
        types = [e["type"] for e in mem["narrative"]]
        self.assertEqual(types, ["user_input", "left_thought", "right_thought", "response"])
        # synthesis entries no longer carry a "(synthesis)" prefix
        self.assertFalse(mem["narrative"][1]["content"].startswith("(synthesis)"))

    def test_proprioception_skipped_until_there_is_output(self):
        polycameralism.run_turn("first")
        proprio = self.fake.systems_containing("monitoring a mind's OUTPUT")
        self.assertEqual(proprio, [])
        polycameralism.run_turn("second")
        proprio = self.fake.systems_containing("monitoring a mind's OUTPUT")
        self.assertEqual(len(proprio), 1)
        self.assertIn("Poly speaks.", proprio[0]["message"])

    def test_metaself_never_sees_module_names(self):
        polycameralism.run_turn("tell me a story about rome")
        polycameralism.run_turn("and then what happened")
        meta = self.fake.systems_containing("You have one continuous stream of consciousness")
        self.assertTrue(meta)
        for name in MIDBRAINS:
            for call in meta:
                body = call["system"].split("YOUR MEMORY:", 1)[1]
                self.assertNotIn(f"[{name}]", body)
        hemi = self.fake.systems_containing("YOUR RECENT THOUGHTS:")
        for call in hemi:
            thoughts = call["system"].split("YOUR RECENT THOUGHTS:", 1)[1]
            for name in MIDBRAINS:
                self.assertNotIn(f"[{name}]", thoughts)

    def test_failed_faculty_and_midbrain_do_not_kill_turn(self):
        self.fake.fail_on = lambda model, system, msg: (
            "Tag the social signal" in system or system.startswith("Analytical cognitive module"))
        result = polycameralism.run_turn("why? because therefore logic")
        self.assertEqual(result["response"], "Poly speaks.")

    def test_one_hemisphere_failing_is_survivable(self):
        self.fake.fail_on = lambda model, system, msg: "decomposition, constrained" in system
        result = polycameralism.run_turn("hello")
        self.assertEqual(result["response"], "Poly speaks.")

    def test_opus_failure_falls_back_to_sonnet(self):
        self.fake.fail_on = lambda model, system, msg: model == "opus"
        with mock.patch.object(polycameralism, "escalation_score", lambda *a, **k: 99):
            result = polycameralism.run_turn("explain consciousness deeply")
        self.assertEqual(result["model"], "sonnet")
        self.assertFalse(result["escalated"])

    def test_refusal_drops_hemisphere_to_next_tier(self):
        declined = []

        def refuse_sonnet_crosstalk(model, system, msg, max_tokens=1024, **kw):
            if model == "sonnet" and "first note" in system:
                declined.append(1)
                raise client.ModelRefusal("sonnet declined")
            return FakeModel()(model, system, msg, max_tokens, **kw)

        with mock.patch.object(polycameralism, "call_model", refuse_sonnet_crosstalk):
            result = polycameralism.run_turn("hello")
        self.assertEqual(result["response"], "Poly speaks.")
        self.assertEqual(len(declined), 2)  # both sides, once each, no blind retry

    def test_cli_refusal_is_not_retried(self):
        attempts = []
        refusal = json.dumps({"stop_reason": "refusal", "is_error": True, "result": "flagged"})

        def fake_run(*a, **k):
            attempts.append(1)
            return mock.Mock(returncode=1, stdout=refusal, stderr="")

        with mock.patch.object(client.subprocess, "run", fake_run):
            with self.assertRaises(client.ModelRefusal):
                client._call_via_cli("sonnet", "s", "m", None)
        self.assertEqual(len(attempts), 1)

    def test_psychedelic_suppresses_inhibition(self):
        result = polycameralism.run_turn("colors", psychedelic=True)
        self.assertNotIn("inhibitory", result["modules"])
        self.assertEqual(len(result["modules"]), len(MIDBRAINS) - 1)

    def test_circling_pulls_in_modules_from_outside_last_turn(self):
        polycameralism.run_turn("first")
        self.fake_answer = self.fake.__call__

        def circling_fake(model, system, msg, max_tokens=1024, **kw):
            if "monitoring a mind's OUTPUT" in system:
                return "circling, register-locked"
            return self.fake_answer(model, system, msg, max_tokens, **kw)

        for p in self.patches:
            p.stop()
        self.patches = [mock.patch.object(m, "call_model", circling_fake)
                        for m in (polycameralism, amygdala, basal_ganglia, memory_mod)]
        for p in self.patches:
            p.start()
        result = polycameralism.run_turn("second")
        self.assertTrue(result["circling"])
        self.assertTrue(memory_mod.load_memory()["_proprioceptive_circling"])

    def test_consolidation_happens_on_schedule(self):
        for i in range(12):
            polycameralism.run_turn(f"message number {i}")
        mem = memory_mod.load_memory()
        self.assertTrue(mem["consolidated"])
        self.assertEqual(len(mem["narrative"]), 20)


class MetaselfTests(unittest.TestCase):
    def test_persona_loads(self):
        self.assertIn("Poly", metaself.load_persona())


class FacultyInputTests(unittest.TestCase):
    def test_context_modes(self):
        mem = memory_mod.new_memory()
        mem = memory_mod.append_entry(mem, "user_input", "earlier question")
        mem = memory_mod.append_entry(mem, "response", "earlier answer")
        mem = memory_mod.append_entry(mem, "user_input", "new question")
        temporal = polycameralism.faculty_input("temporal", FACULTIES["temporal"], "new question", mem)
        self.assertIn("earlier answer", temporal)
        self.assertIn("new question", temporal)
        linguistic = polycameralism.faculty_input("linguistic", FACULTIES["linguistic"], "new question", mem)
        self.assertNotIn("earlier", linguistic)
        proprio = polycameralism.faculty_input("proprioceptive", FACULTIES["proprioceptive"], "new question", mem)
        self.assertIn("earlier answer", proprio)
        self.assertNotIn("new question", proprio)


if __name__ == "__main__":
    unittest.main()
