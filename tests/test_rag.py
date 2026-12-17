"""Retrieval regression checks and offline Azure OpenAI contract tests."""

import json
import os
import runpy
import sys
import unittest
from types import ModuleType
from unittest.mock import patch

from run import PROJECTS

FOLDER = PROJECTS["career-services-rag"].parent
ENV = {
    "AZURE_OPENAI_RESOURCE": "demo",
    "AZURE_OPENAI_DEPLOYMENT": "example",
    "AZURE_OPENAI_API_KEY": "test-only",
}


def script(name):
    main = ModuleType("main")
    main.__dict__.update(runpy.run_path(str(FOLDER / "main.py")))
    with patch.dict(sys.modules, {"main": main}):
        return runpy.run_path(str(FOLDER / name))


class RetrievalTests(unittest.TestCase):
    def test_paired_evaluation(self):
        report = script("evaluate.py")["evaluate"]()
        self.assertEqual(report, json.loads((FOLDER / "evaluation.json").read_text()))
        base, strict = report["min_terms_1"], report["min_terms_2"]
        self.assertEqual(len({row["question"] for row in base["cases"]}), 48)
        self.assertEqual(base["questions"], strict["questions"])
        self.assertLess(strict["false_answers"], base["false_answers"])
        self.assertLess(strict["correct_sources"], base["correct_sources"])

    @patch("http.client.HTTPSConnection")
    def test_decline_before_lookup(self, connection):
        with patch.dict(os.environ, {}, clear=True):
            generate = script("generate.py")["generate"]
            self.assertIsNone(generate("Do I need ID for a flight?", provider="azure")["source"])
            connection.assert_not_called()

    @patch.dict(os.environ, ENV)
    @patch("http.client.HTTPSConnection")
    def test_azure_request_and_evidence(self, connection):
        client = connection.return_value
        reply = client.getresponse.return_value
        reply.status = 200
        reply.read.return_value = json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": "Upload a PDF."}}]
        }).encode()
        question = "How do I request a CV review?"
        result = script("generate.py")["generate"](question, provider="azure")
        connection.assert_called_once_with("demo.openai.azure.com", timeout=60)
        args, kwargs = client.request.call_args
        self.assertEqual(args, ("POST", "/openai/v1/chat/completions"))
        self.assertEqual(kwargs["headers"]["api-key"], ENV["AZURE_OPENAI_API_KEY"])
        payload = json.loads(kwargs["body"])
        self.assertEqual(payload["model"], "example")
        self.assertEqual(json.loads(payload["messages"][1]["content"]),
                         {"question": question, "policy": result["evidence"]})
        self.assertEqual(result["source"], "resume")
        self.assertEqual(result["answer"], "Upload a PDF.")
        client.close.assert_called_once()

    @patch.dict(os.environ, ENV)
    @patch("http.client.HTTPSConnection")
    def test_error_and_host_validation(self, connection):
        generate = script("generate.py")["generate"]
        client = connection.return_value
        client.getresponse.return_value.status = 429
        with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
            generate("CV review", provider="azure")
        client.close.assert_called_once()
        os.environ["AZURE_OPENAI_RESOURCE"] = "demo.example.org"
        with self.assertRaises(ValueError):
            generate("CV review", provider="azure")
        self.assertEqual(connection.call_count, 1)
