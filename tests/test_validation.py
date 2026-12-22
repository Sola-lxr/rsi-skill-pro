"""Small examples for attribution, probability extraction and run integrity."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from experiments.evaluation.compare import H, save, validate_lock
from rsi_skill_pro.agent.data_structures import Skill
from rsi_skill_pro.agent.probability import extract
from rsi_skill_pro.agent.skills.skill_pool import labels
from rsi_skill_pro.analysis.clipping import decision, score
from rsi_skill_pro.paired import schedule
from rsi_skill_pro.provenance import source_hashes


def observation(skill, advantage, ratio):
    return dict(skill_id=skill, advantage=advantage, old_logprob=-2.0,
                new_logprob=-2.0 + math.log(ratio))


class ScoringTests(unittest.TestCase):
    def test_scope_and_clip_upper_bound(self):
        item = dict(parent="A", values=[observation("A", 1, 1.5), observation("B", 1, 1.5)])
        for mode, expected in (("full120", 1.20), ("adaptive", 1.24), ("full128", 1.28)):
            with self.subTest(mode=mode):
                self.assertAlmostEqual(score(item, mode)[0], expected)
        item["values"][1] = observation("B", -1, 1.5)
        self.assertFalse(decision([item], "full120")[1])
        self.assertTrue(decision([item], "matched120")[1])

    def test_zero_score_rejected(self):
        item = dict(parent="A", values=[observation("A", 0, 1)])
        self.assertIsNone(decision([item], "full120")[2])

    def test_negative_advantage_lower_clip(self):
        item = dict(parent="A", values=[observation("A", -1, 0.2)])
        self.assertAlmostEqual(score(item, "full120")[0], -0.8)

    def test_missing_target_probability_rejected(self):
        result = SimpleNamespace(prompt_token_ids=[8, 9],
                                 prompt_logprobs=[None, {7: SimpleNamespace(logprob=-0.3)}])
        with self.assertRaisesRegex(ValueError, "Missing target token"):
            extract(result, [8, 9], 1)
        result.prompt_logprobs[1][9] = SimpleNamespace(logprob=-1.2)
        self.assertEqual(extract(result, [8, 9], 1), [-1.2])

    def test_same_name_distinct_policies(self):
        a = Skill(name="plan", policy=["start"])
        b = Skill(name="plan", policy=["stop"])
        self.assertNotEqual(*labels([a, b]))
        self.assertEqual(labels([b, a]), labels([a, b])[::-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            labels([a, a])


class IntegrityTests(unittest.TestCase):
    def test_train_test_overlap_rejected(self):
        design = dict(task="test", model="local", protocol="fixed", primary="C-B",
                      policies={"B": H("old"), "C": H("new")})
        rows = [dict(split=split, case_id=H("same"), seed="1") for split in ("train", "test")]
        with self.assertRaisesRegex(ValueError, "leakage"):
            schedule(design, rows)

    def test_changed_source_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            hashes = source_hashes("evaluation")
            plan = {"hashes": hashes}
            save(root / "preflight.json", {"planned": H(plan)})
            validate_lock(root, {"plan": plan, "lock": H(plan)})
            hashes["rsi_skill_pro/rollout.py"] = "0" * 64
            (root / "preflight.json").unlink()
            save(root / "preflight.json", {"planned": H(plan)})
            with self.assertRaisesRegex(ValueError, "sources changed"):
                validate_lock(root, {"plan": plan, "lock": H(plan)})
