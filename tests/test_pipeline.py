"""Tests that need no GPU, no downloads and no API key.

Run: python -m unittest discover tests
"""

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import labels
import utils

pipeline = importlib.import_module("01_data_pipeline")
grpo     = importlib.import_module("03_grpo_train")


class Labels(unittest.TestCase):
    def pick(self, final, question, conclusion):
        return labels.pick_answer(final, question, conclusion)

    def test_year_is_not_an_answer(self):
        self.assertEqual(self.pick("The decrease from 2016 to 2017 was $800 million.",
                                   "what was the decrease?", "It is definitely $800 million."), "800")

    def test_long_number_without_commas(self):
        self.assertEqual(self.pick("The total is 5765.2 million.", "what is the total?",
                                   "So the total is 5765.2 million."), "5765.2")

    def test_input_number_is_not_the_answer(self):
        self.assertEqual(self.pick("Revenue rose from $120.5 to $150.2 million, up 24.6%.",
                                   "what was the percent change?", "From $120.5 to $150.2 is 24.6%."), "24.6")

    def test_negative_and_commas(self):
        self.assertEqual(self.pick("The change was -$1,234.5 million.", "what was the change?",
                                   "That gives -1,234.5 million."), "-1234.5")

    def test_ambiguous_or_unsupported_is_dropped(self):
        self.assertIsNone(self.pick("It moved from 10 to 20.", "what is it?", "From 10 to 20."))
        self.assertIsNone(self.pick("The answer is 7.", "what is it?", "So the answer is 9."))

    def test_ratio_label_for_percent_question_is_dropped(self):
        self.assertFalse(labels.label_is_supported("1.54", "what was the percent change?",
                                                   "1.54 times 100 is 154%."))


class Scoring(unittest.TestCase):
    def outcome(self, answer, truth):
        return utils.score_completion(f"<think>x</think><answer>{answer}</answer>", truth)["error_type"]

    def test_outcomes(self):
        self.assertEqual(self.outcome("42.5%", "42.5"), "correct")
        self.assertEqual(self.outcome("\n$1,234\n", "1234"), "correct")
        self.assertEqual(self.outcome("-5.2", "5.2"), "sign")
        self.assertEqual(self.outcome("0.052", "5.2"), "scale")
        self.assertEqual(self.outcome("9", "5.2"), "wrong_value")
        self.assertEqual(utils.score_completion("no tags", "5.2")["error_type"], "no_answer")

    def test_year_before_the_answer(self):
        self.assertEqual(utils.extract_number("In 2017 it was 5.2"), 5.2)
        self.assertEqual(utils.extract_number("2015"), 2015)
        self.assertEqual(utils.extract_number("$3.5M"), 3.5e6)

    def test_final_number_is_read_not_the_first(self):
        right = [
            (r"$$\frac{9,271}{20,435} \times 100 \approx 45.37\%$$ **Answer**: 45.37%", "45.37"),
            ("The average 401(k) contribution is **$1,370,666.67**.", "1370666.67"),
            ("**26.4%** of commitments as of December 31, 2013, were for the year 2015.", "26.36"),
            ("Rent decreased by **$6 million** (or **0.94%**) from 2011 to 2012.", "-0.941"),
            ("Investing cash flow decreased by **6.37%** from 2006 to 2007.", "6.37"),
            ("The ratio is **0.922** (or **92.2%** when expressed as a percentage).", "0.922"),
            ("The ratio is **1.36:1**.", "1.36"),
            ("About **29.25%** of the total ($899,147 ÷ $3,077,509 × 100).", "29.22"),
            ("It was $3.2 million", "3200000"), ("It was $3.2 million", "3.2"),
        ]
        for answer, truth in right:
            self.assertEqual(self.outcome(answer, truth), "correct", answer)
        for answer, truth in [("From 5 to 10, a rise of **100%**.", "5"), ("Sales rose 6%.", "-6"),
                              ("**Answer:** 68%", "0.68"), ("between 4 and 9", "4")]:
            self.assertNotEqual(self.outcome(answer, truth), "correct", answer)

    def test_empty_think_does_not_count(self):
        self.assertFalse(utils.score_completion("<think>\n<answer>1</answer>", "1")["has_think"])
        self.assertFalse(utils.score_completion("<think>\n\n</think><answer>1</answer>", "1")["has_think"])

    def test_context_is_never_cut(self):
        text = utils.build_messages({"context": "x" * 9000, "question": "q"})[1]["content"]
        self.assertIn("x" * 9000, text)


class Rewards(unittest.TestCase):
    def test_reward_cases(self):
        self.assertTrue(grpo.run_reward_tests())


class Checkpoints(unittest.TestCase):
    def test_latest_is_by_number(self):
        with tempfile.TemporaryDirectory() as d:
            for n in (150, 900, 1098):
                (Path(d) / f"checkpoint-{n}").mkdir()
            self.assertEqual(utils.latest_checkpoint("missing", d).name, "checkpoint-1098")


@unittest.skipUnless((ROOT / "data/processed/sft_test_v2.jsonl").exists(), "run 01_data_pipeline.py first")
class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {}
        for name in ("sft_train_v2", "sft_val_v2", "sft_test_v2", "rl_raw_v2"):
            with open(ROOT / f"data/processed/{name}.jsonl", encoding="utf-8") as f:
                cls.rows[name] = [json.loads(line) for line in f]

    def test_no_document_in_two_splits(self):
        for held_out in ("sft_val_v2", "sft_test_v2"):
            for other in set(self.rows) - {held_out}:
                for key in (lambda r: r["doc"], lambda r: pipeline._norm(r["context"]) or r["question"]):
                    shared = {key(r) for r in self.rows[held_out]} & {key(r) for r in self.rows[other]}
                    self.assertFalse(shared, (held_out, other))

    def test_answer_tag_equals_label(self):
        for rows in self.rows.values():
            for r in rows:
                self.assertEqual(utils.extract_answer_from_tags(r["reasoning_trace"]), r["answer"])


if __name__ == "__main__":
    unittest.main()
