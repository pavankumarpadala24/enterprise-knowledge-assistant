import json
from pathlib import Path
from unittest import TestCase

from scoring import summarize, valid_citations

QUESTION = dict(expected_source="policy", answer_pattern=r"\b24 days\b")
ANSWER = dict(outcome="answered", answer="24 days [1]", grounded=True,
              citations=[dict(index=1, source="policy")])
SKIP = dict(outcome="abstained", answer="No evidence", grounded=True, citations=[])


class ScoringTests(TestCase):
    def test_fallback_cannot_improve_groundedness(self):
        stats = summarize([(QUESTION, SKIP), (QUESTION, ANSWER)])
        self.assertEqual(stats["grounded_yield"], .5)
        self.assertEqual(stats["grounded_among_answers"], 1)
        self.assertEqual(stats["reference_pattern_match"], .5)

    def test_no_answer_has_no_groundedness_score(self):
        stats = summarize([(dict(expect_abstention=True), SKIP)])
        self.assertIsNone(stats["grounded_among_answers"])
        self.assertEqual(stats["abstention_on_unanswerable"], 1)

    def test_wrong_or_missing_reference(self):
        for answer in ["24 days", "24 days [1] [2]", "[0]"]:
            self.assertFalse(valid_citations(dict(ANSWER, answer=answer)))
        stats = summarize([(QUESTION, dict(ANSWER, citations=[dict(index=1, source="other")]))])
        self.assertEqual(stats["expected_source_among_labeled_answers"], 0)

    def test_false_strings_and_non_answers(self):
        rows = [(QUESTION, dict(ANSWER, grounded="false"))]
        rows.extend((QUESTION, dict(SKIP, outcome=k)) for k in ("blocked", "smalltalk"))
        self.assertEqual(summarize(rows)["grounded_yield"], 0)

    def test_policy_cases(self):
        cases = json.loads(Path("data/eval/policy.json").read_text())
        self.assertEqual(len({q["question"] for q in cases}), len(cases))
        policy = Path("data/documents/leave_policy.txt").read_text()
        for q in cases:
            if not q.get("expect_abstention"):
                self.assertIn(q["expected_keyword"], policy)
                self.assertRegex(policy, q["answer_pattern"])
