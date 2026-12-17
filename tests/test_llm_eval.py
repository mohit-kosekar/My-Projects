"""Exercise the answer scorer without contacting a provider."""

import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "projects" / "career-services-rag"
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    import llm_eval as harness


class AnswerEvaluation(unittest.TestCase):
    def test_fixture_flags_two_errors(self):
        raw = subprocess.check_output(
            [sys.executable, "llm_eval.py", "--responses", "example_responses.json"],
            cwd=ROOT,
        )
        result = json.loads(raw)
        self.assertEqual(result["source"], "file")
        self.assertEqual(result["summary"]["phrase"], {"passed": 5, "total": 6})
        self.assertEqual(result["summary"]["refusal"], {"passed": 5, "total": 6})
        failures = [r["id"] for r in result["review"] if not r["passed"]]
        self.assertEqual(failures, ["resume-decline", "cancel-answer"])

    def test_context_and_declines(self):
        prompts = []

        def fake(prompt):
            prompts.append(json.loads(prompt))
            return "I do not know. It costs $10."

        report = harness.score(harness.collect(fake))
        self.assertEqual(len(prompts), 12)
        self.assertEqual(len({p["question"] for p in prompts}), 12)
        for first, second in zip(prompts[::2], prompts[1::2]):
            self.assertEqual(first["policy"], second["policy"])
        self.assertEqual(report["summary"]["refusal"]["passed"], 0)

    def test_invalid_inputs(self):
        for invalid in [{}, harness.collect(lambda _: ""), harness.collect(lambda _: 1)]:
            with self.assertRaises(ValueError):
                harness.score(invalid)
