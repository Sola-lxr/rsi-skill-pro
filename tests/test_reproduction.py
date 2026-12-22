"""End-to-end CPU verification with the logs shipped in this repository."""
import gzip
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from experiments.evaluation.compare import make_pool
from rsi_skill_pro import ROOT, rollout
from rsi_skill_pro.agent.audit import ident
from rsi_skill_pro.agent.run import SkillMDP


class RecordedSelector:
    """Capture the real selector prompt, then return the response from the log."""

    def __init__(self, record):
        self.record = record
        self.i = record["req"] - 1

    def gen(self, prompts, kind, cap):
        if kind != "select" or prompts != [self.record["prompt"]]:
            raise AssertionError(f"Prompt mismatch for request {self.record['req']}")
        self.i += 1
        self.last = {"text": self.record["choice"]}
        return [self.last]


class ReproductionTests(unittest.TestCase):
    def test_reports_from_another_directory(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "recomputed"
            subprocess.run(
                [sys.executable, "-B", "-S", str(ROOT / "verify.py"), "--out", str(output)],
                cwd=tmp, check=True, capture_output=True, text=True, encoding="utf-8",
            )
            for name in ("summary.json", "clip.json", "cases.csv", "routing.csv"):
                with self.subTest(report=name):
                    ref = ROOT / "results" / name
                    actual = output / name
                    if name.endswith(".json"):
                        self.assertEqual(json.loads(actual.read_bytes()), json.loads(ref.read_bytes()))
                    else:
                        self.assertEqual(actual.read_text(encoding="utf-8-sig"), ref.read_text(encoding="utf-8-sig"))

    @classmethod
    def setUpClass(cls):
        with gzip.open(ROOT / "data/trajectories.json.gz", "rt", encoding="utf-8") as f:
            data = json.load(f)
        cls.steps = data["steps"]
        cls.pools = {key: make_pool(arm["skills"]) for key, arm in data["arms"].items()}

    def test_replay_all_recorded_selections(self):
        old_state = random.getstate()
        self.addCleanup(random.setstate, old_state)
        requests = set()
        for step in self.steps:
            if "route" not in step:
                continue
            event = step["route"]
            state = event["prompt"].split("[ENVIRONMENT STATE]\n    ", 1)[1]
            state = state.rsplit("\n\n    [AVAILABLE skills]", 1)[0]
            _, info = rollout.route(RecordedSelector(event), self.pools[step["arm"]], state, 0.0)
            self.assertEqual(info["req"], event["req"])
            self.assertEqual(info["decision"], event["decision"])
            self.assertEqual(info["picked"], step["skill"])
            requests.add(event["req"])
        self.assertEqual(len(requests), 1526)

    def test_replay_all_recorded_termination_checks(self):
        controller = SkillMDP.__new__(SkillMDP)
        skills = {arm: {ident(s): s for s in pool.skills} for arm, pool in self.pools.items()}
        requests = set()
        previous = {}
        for step in self.steps:
            key = step["id"], step["arm"]
            event = step.get("controller")
            if event is not None:
                active = skills[step["arm"]][previous[key]]
                state = event["prompt"].split("[CURRENT STATE]\n", 1)[1]
                state = state.rsplit("\n\n[ACTIVE OPTION]", 1)[0]

                def recorded_response(prompt):
                    self.assertEqual(prompt, event["prompt"])
                    requests.add(event["req"])
                    return event["raw"]

                controller.llm_policy = recorded_response
                stop = controller._should_terminate(state, active)
                self.assertEqual(stop, step["stop"] == "controller")
                self.assertEqual(controller._parse_status_response(event["raw"]), event["status"])
            previous[key] = step["skill"]
        self.assertEqual(len(requests), 6585)
