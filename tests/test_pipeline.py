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

import label_rules
import labels
import utils

pipeline = importlib.import_module("01_data_pipeline")
relabel  = importlib.import_module("01b_labels_v3")
own      = importlib.import_module("05_own_answers")
compare  = importlib.import_module("06_compare")
generate = importlib.import_module("04_generate")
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


class LabelRules(unittest.TestCase):
    def check(self, label, question, reasoning):
        return label_rules.check(label, question, reasoning)

    def test_several_answers_are_dropped(self):
        for q in ("What was the change from 2011 to 2012, and what is this change as a ratio?",
                  "what were total r&e expenses in millions for 2017 , 2016 and in 2015?",
                  "What was the absolute and percentage change in net revenue from 2015 to 2016?"):
            self.assertTrue(label_rules.asks_for_several(q), q)
        for q in ("As of December 31, 2016, what percentage of debt was current?",
                  "what is the total for 2015 and 2016 combined?",
                  "what was the percentage change in cash and cash equivalents from 2007 to 2008?"):
            self.assertFalse(label_rules.asks_for_several(q), q)

    def test_sign_follows_the_question(self):
        fell = "Rent went down from 10 to 9. So rent decreased by 10.0%."
        self.assertEqual(self.check("10.0", "what was the percentage change in rent?", fell).answer, "-10.0")
        self.assertEqual(self.check("-10.0", "what was the percentage change in rent?", fell).answer, "-10.0")
        self.assertEqual(self.check("-10.0", "what was the percentage decrease in rent?", fell).answer, "10.0")
        rose = "Rent increased by 5.5%. The answer is 5.5%."
        self.assertEqual(self.check("5.5", "what is the growth rate in rent?", rose).answer, "5.5")
        minus = "The result is 10.5 - 5.5 = 5.0. The change is 5.0 million."
        self.assertEqual(self.check("5.0", "what was the change in rent?", minus).answer, "5.0")

    def test_a_share_of_a_fall_keeps_its_sign(self):
        self.assertEqual(self.check("40.5", "what portion of the change in revenue was due to price?",
                                    "Revenue decreased, and price was 40.5% of the decrease.").answer, "40.5")

    def test_wrong_picks_are_dropped(self):
        for label, q, reasoning in [
            ("500", "what is the lowest return?", "The lowest is the S&P 500 with a 14% return."),
            ("13", "what is the ratio of a to b?", "So the ratio is 13 to 14."),
            ("4.3", "what if the 4.3 million shares were not excluded?", "Adding 4.3 million gives 149.2 million."),
            ("86.3", "what was the ratio of losses to benefits?", "86.3 divided by 27.3 is 3.16."),
            ("100.00", "what was the total return in 2010?", "The return in 2010 is marked at 100.00."),
            ("3.3", "what is the annual cost?", "That is $1.269 billion a year from this $3.3 billion."),
        ]:
            self.assertIsNone(self.check(label, q, reasoning).answer, q)

    def test_changed_test_set_is_refused(self):
        ex = {"id": "test-00000", "answer": "5", "reasoning_trace": "<think>x</think>\n<answer>5</answer>"}
        review = {"test-00000": {"was": "5", "answer": "-5", "clear": True}}
        self.assertIn("<answer>-5</answer>", relabel.review_test([ex], review)[0][0]["reasoning_trace"])
        with self.assertRaises(ValueError):
            relabel.review_test([{**ex, "answer": "7"}], review)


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
            ("The ratio is **13:14**.", "0.9286"), ("112:61", "1.836"),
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


class OwnAnswers(unittest.TestCase):
    def row(self, i, attempt, answer="5", **more):
        text = f"<think>try {attempt}</think><answer>{answer}</answer>"
        return {"model": "base", "id": i, "attempt": attempt, "completion": text, "finished": True,
                "clear": True, "prompt_tokens": 900, "new_tokens": 500, **utils.score_completion(text, "5"), **more}

    def test_only_right_finished_answers_are_used(self):
        rows = [self.row("easy", 0), self.row("easy", 1),
                self.row("hard", 0, "7"), *(self.row("hard", a) for a in range(1, 6)),
                self.row("never", 0, "7"), self.row("cut", 0, finished=False), self.row("long", 0, new_tokens=3500)]
        picked = own.pick(rows)
        self.assertEqual(sorted(r["id"] for r in picked), ["easy", "hard", "hard"])
        self.assertTrue(all(r["correct"] for r in picked))
        self.assertEqual(generate.needs_more(rows), {"hard", "never"})

    def test_compare_and_choose(self):
        rows = []
        for m, wrong in (("base", 3), ("epoch1", 1), ("epoch2", 1)):
            rows += [self.row(str(i), 0, "7" if i < wrong else "5", model=m) for i in range(10)]
        self.assertEqual(compare.best_adapter(rows), "epoch1")
        got = compare.compare(rows, True)["strict"]["epoch1"]
        self.assertEqual((got["right"], got["only_base"], got["only_this"], got["p"]), (9, 0, 2, 0.5))
        with self.assertRaises(ValueError):
            compare.compare(rows[:-1], True)
        self.assertAlmostEqual(compare.paired_p(26, 13), 0.053, places=3)


class Rewards(unittest.TestCase):
    def test_near_misses_get_no_accuracy_reward(self):
        import yaml
        cfg = yaml.safe_load((ROOT / "config/grpo_v3.yaml").read_text())
        reward = grpo.make_reward(cfg["reward"])
        texts = [f"<think>x</think><answer>{a}</answer>" for a in ("17.2", "17.5", "-17.14")] + ["<think>cut off"]
        self.assertEqual([round(r, 2) for r in reward(texts, ["17.14"] * 4)], [1.0, 0.2, 0.2, 0.0])

    def test_follow_up_is_skipped_only_after_a_clear_win(self):
        def rows(only_base, only_new):
            out = []
            for n in range(100):
                for model, wrong in (("base", n < only_new), ("grpo", 50 <= n < 50 + only_base)):
                    out.append({"model": model, "id": n, "clear": True, "finished": True, "new_tokens": 1,
                                "error_type": "wrong" if wrong else "correct"})
            return out
        self.assertTrue(compare.clear_win(rows(2, 15), "grpo"))
        self.assertFalse(compare.clear_win(rows(8, 12), "grpo"))
        self.assertFalse(compare.clear_win(rows(15, 2), "grpo"))

    def test_only_questions_with_mixed_results_are_used(self):
        rows = [("always", [1, 1]), ("never", [0, 0, 0]), ("mixed", [1, 0, 1]), ("long", [1, 0])]
        probe = [{"id": i, "correct": bool(c), "prompt_tokens": 9000 if i == "long" else 900}
                 for i, results in rows for c in results]
        self.assertEqual(grpo.learnable(probe, 2560), ["mixed"])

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

    @unittest.skipUnless((ROOT / "data/processed/sft_test_v3.jsonl").exists(), "run 01b_labels_v3.py first")
    def test_v3_has_the_same_questions(self):
        for name, rows in self.rows.items():
            with open(ROOT / f"data/processed/{name[:-1]}3.jsonl", encoding="utf-8") as f:
                new = [json.loads(line) for line in f]
            old = {r["id"]: r for r in rows}
            for r in new:
                self.assertEqual((r["question"], r["context"]), (old[r["id"]]["question"], old[r["id"]]["context"]))
                self.assertEqual(utils.extract_answer_from_tags(r["reasoning_trace"]), r["answer"])
            if "test" in name:
                self.assertEqual([r["id"] for r in new], [r["id"] for r in rows])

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
